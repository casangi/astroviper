"""Tests of the fast DFT imager (``astroviper._kernels.fast.dft_image``).

The module is called directly (its entries, ``bind`` and its private
functions), so these tests run in any session; the reference is the
extension module's entry, never the shim (which a routing plugin may
rebind). The cases are the shared corpus and decline corpus
(``dft_image_cases.py``), with its predicate, and the oracle of every bitwise
test is the twin (``dft_image_twin.py``), itself the reference bit for bit in
its mode ``"R"`` (``test_dft_image_twin.py``). Small inputs only.

Engine IR's rows run with ``engine="I"`` (``_image``, and the GPU imager's
whole-call route ``image_part(rows=(0, n_l), write_normalization=True,
engine="I")``), so that they hold whatever the routing rule gives a call;
the rows of the public entries expect the routing rule's path (engine XA
where the grid folds, F >= 3, and the call has at least its entry's sample
floor of kept samples per plane with one; ``test_dft_image_fast_xa.py``
tests engine XA) and its engine's twin.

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
  checks); n_m = 0 declines without running the reference (in a subprocess,
  where a SIGFPE, the reference's on n_m = 0 before main's #479, would not
  end the session);
  a keyword ``isa`` or a private option of a public call is refused as the
  reference refuses it; the trace line of a call that ``resolve`` gives for
  ``dft_image=fast`` names the path and the small-angle mode.
* ``bind``, the constants, ``_pack`` (the reference's stored samples),
  ``_image_part`` (any partition of the rows into parts starting on a
  reference tile is the whole call, every one for three cases of at most 20
  rows), misaligned and pickled inputs and outputs, two concurrent calls,
  keyword and positional calls, the default thread count, a call without a
  valid sample, the GIL, the vector ``cos_sin_of_turns`` (the reference's
  bits), and the sources: no truncated series, no environment read, the
  module's own namespace and only the fast dft's three read-only files.
* Accuracy (C-I4 of dft-image-fast DESIGN 2.2, ``oracles_image.ir_bound``):
  engine IR and the reference meet the bound on the accuracy cases (small
  angle as A3, |u l| of 6 turns, mixed small angle and full phase, a wide
  field, 2.2e7-turn phases, a 6,000-sample chain, pixels near the horizon, a
  prior image) at the four image dtypes, and the uv sampling; engine IR's
  output with one value scaled by 1 + 1e-9, the twin with its small-angle
  series cut to first order, and the twin with n - 1 off by one ulp of n at
  |w (n - 1)| of 1e3 turns fail it.
* Full-phase terms are ``dft_predict``'s: one sample of value 1 imaged at a
  pixel q is n_q times the visibility the reference predicts from a model
  n_q at q, conjugated, bit for bit.
* The interface of the GPU imager (``decide``, ``_pack``, ``_image_part``,
  the re-exports), a subprocess importing the module and making a call
  without importing CuPy, and one without the extension: the package's
  import raises ``ModuleNotFoundError`` naming it, which
  ``pytest.importorskip`` skips.

The bitwise cases run both instruction sets in this process (``ISAS``); the
fast calls that name no ``isa`` run the session's ``--kernels-isa``
(``conftest.OPTIONS``).
"""

import dataclasses
import json
import pickle
import re
import sys
import threading
import zlib
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from astroviper._kernels import resolve
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp import (
    _direct_fourier_transform_ext as reference,
)
from tests.unit.kernels import dft_image_cases as cases
from tests.unit.kernels import dft_image_twin as twin
from tests.unit.kernels import oracles, oracles_image
from tests.unit.kernels.conftest import OPTIONS

ext = pytest.importorskip(
    "astroviper._kernels.fast.dft_image._dft_image_fast_ext",
    reason="fast DFT imager module not built",
    exc_type=ModuleNotFoundError,
)
from astroviper._kernels.fast import dft_image as fast  # noqa: E402

REPO = Path(__file__).parents[3]
MODULE = REPO / "src/astroviper/_kernels/fast/dft_image"
#: The instruction sets of the bitwise cases: "generic" only where "best"
#: selects other routines.
ISAS = ["best", "generic"] if fast.ISA == "avx2" else ["best"]
#: The isa of the fast calls that name none (--kernels-isa).
ISA = OPTIONS["isa"]
ERRORS = {"RuntimeError": RuntimeError, "TypeError": TypeError}
#: The declines that are run: every one since main's #479 (n_m = 0 killed the
#: reference before it).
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


def _fast_path(call, isa=ISA):
    """The path of engine IR on the whole call, which writes the call's
    outputs: the extension's ``image_part(rows=(0, n_l),
    write_normalization=True, engine="I")``, the GPU imager's CPU route,
    which is the entry's call with engine IR whatever the grid's fold."""
    n_l = call.values["image"].shape[3]
    with np.errstate(all="ignore"):
        return ext.image_part(
            call.entry, call.args, call.kwargs, 0, n_l, True, "I", isa
        )


def _entry_path(call, isa=ISA):
    """The path of the extension's entry (the routing rule), which writes the
    call's outputs."""
    entry = getattr(ext, call.entry)
    with np.errstate(all="ignore"):
        return entry(*call.args, isa=isa, **call.kwargs)


@cache
def _twin_x(name):
    """``(image, normalization)`` of ``xa_twin`` on the corpus case ``name``."""
    call = cases.case(name)
    with np.errstate(all="ignore"):
        twin.xa_twin(call.entry, *call.args, **call.kwargs)
    return _outputs(call)


def _routed(name):
    """``(path, image, normalization)``: the corpus case ``name``'s path by
    the routing rule and the twin outputs of that path's engine
    (``ir_twin("P")`` or ``xa_twin``)."""
    path = cases.expected_path(cases.case(name))
    outputs = _twin_x(name) if path == "X" else _twin_p(name)[:2]
    return (path, *outputs)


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
    assert set(fast.RATES) == {"I", "X"}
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
    path, info = fast.decide(call.entry, *call.args, engine="I", **call.kwargs)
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
    """``_image`` on the call, with engine IR unless ``options`` name the
    engine."""
    options.setdefault("engine", "I")
    with np.errstate(all="ignore"):
        return fast._image(call.entry, *call.args, **options, **call.kwargs)


def _check_routed(name, call, path, label):
    """The call's outputs are those of the engine its path names, on the
    corpus case ``name`` (``_routed``)."""
    expected_path, image, normalization = _routed(name)
    assert path == expected_path, label
    assert _same_bits(call.values["image"], image), label
    assert _same_bits(call.values["normalization"], normalization), label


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
    """With ``engine="auto"`` the routing rule's engine, its twin's bits."""
    for name in sorted(cases.CORPUS):
        call = cases.case(name).replace(processing_function_threads=threads)
        path = _image(call, isa=isa, **options)
        label = (name, threads, options, isa)
        if options["engine"] == "auto":
            _check_routed(name, call, path, label)
            continue
        assert path == "I", name
        _check_engine_ir(name, call, label)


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
    # 3 = 0 in re only; XY's re and YX's im +-0 on every sample, not their other part
    "chains_re_equal_im_differs": [[0, 1, 2, 3]],
    "chains_re_equal_im_differs_float64": [[0, 1, 2, 3]],
    "chains_one_part_zero": [[0, 1, 2, 3]],
    "chains_one_part_zero_complex64": [[0, 1, 2, 3]],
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


def _many_polarizations(entry, n_pol):
    """A w == 0 call of n_pol polarizations whose last equals the first, 5
    equals 2, 3 is stored as +-0 (a zero visibility, or a zero weight for the
    uv sampling) and, for dft_image, 4 equals 1 in its real parts only."""
    dtype = "complex64" if entry == cases.IMAGE else "float32"
    call = cases.synth(entry=entry, dtype=dtype, n_pol=n_pol, w="zero", prior="random")
    weight = call.values["weight"]
    weight[..., n_pol - 1], weight[..., 5] = weight[..., 0], weight[..., 2]
    if entry == cases.UV:
        weight[..., 3] = 0.0
        return call
    vis = call.values["vis_data"]
    vis[..., n_pol - 1], vis[..., 5] = vis[..., 0], vis[..., 2]
    vis[..., 3] = 0.0
    vis.imag[..., 3][::2] = -0.0
    weight[..., 4] = weight[..., 1]
    vis.real[..., 4] = vis.real[..., 1]
    return call


#: The chains of _many_polarizations: n_pol 7 and 8 take the one-pass
#: relations of find_chains (n_pol <= 8), 9 its pairwise comparisons.
MANY_POLARIZATIONS = {
    (cases.IMAGE, 7): [0, 1, 2, None, 3, 2, 0],
    (cases.IMAGE, 8): [0, 1, 2, None, 3, 2, 4, 0],
    (cases.IMAGE, 9): [0, 1, 2, None, 3, 2, 4, 5, 0],
    (cases.UV, 7): [0, 1, 2, None, 3, 2, 0],
    (cases.UV, 8): [0, 1, 2, None, 3, 2, 4, 0],
    (cases.UV, 9): [0, 1, 2, None, 3, 2, 4, 5, 0],
}


@pytest.mark.parametrize("key", sorted(MANY_POLARIZATIONS))
def test_many_polarizations_share_chains_with_the_references_bits(key):
    """Up to 9 polarizations, some equal, one +-0 and one equal to another in
    its real parts alone: the chains named, and engine IR's bits with and
    without shared chains are the reference's (w == 0)."""
    entry, n_pol = key
    call = _many_polarizations(entry, n_pol)
    plane_start, *_, values = fast._pack(
        call.entry, *call.args, write_normalization=False, **call.kwargs
    )
    assert _chains(plane_start, values) == [MANY_POLARIZATIONS[key]]
    expected = _run(_many_polarizations(entry, n_pol), getattr(reference, entry))[1:]
    for isa in ISAS:
        for share_chains in (True, False):
            run = _many_polarizations(entry, n_pol)
            assert _image(run, isa=isa, share_chains=share_chains) == "I"
            for got, want in zip(_outputs(run), expected, strict=True):
                assert _same_bits(got, want), (key, isa, share_chains)


def _planes_with_flagged_samples(entry):
    """Two image planes whose times interleave (time_map 0, 1, 0, 1, 0), w
    == 0: half of time 2's samples and all of time 4's (plane 0's) are not
    kept, so they come after plane 0's last kept sample and after plane 1's
    first; a kept sample of time 0 has two polarizations that are not valid."""
    dtype = "complex64" if entry == cases.IMAGE else "float32"
    call = cases.synth(
        entry=entry, dtype=dtype, n_time=5, m_time=2, w="zero", prior="random"
    )
    weight = call.values["weight"]
    weight[2, 4:], weight[4] = np.nan, 0.0
    weight[0, 0, :, 1:3] = 0.0
    return call


@pytest.mark.parametrize("entry", [cases.IMAGE, cases.UV])
def test_samples_not_kept_after_a_full_plane_keep_the_references_bits(entry):
    """Pass 2 writes a sample into its plane's next slot only while the plane
    has one (a kept sample's invalid polarizations as +0): samples that are
    not kept, after their plane's last kept sample, write nothing into the
    next plane's slots."""
    expected = _run(_planes_with_flagged_samples(entry), getattr(reference, entry))[1:]
    for isa in ISAS:
        call = _planes_with_flagged_samples(entry)
        assert _image(call, isa=isa) == "I"
        for got, want in zip(_outputs(call), expected, strict=True):
            assert _same_bits(got, want), (entry, isa)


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
        ("tables", "both"),
        ("tables", None),
        ("units", 65),
        ("units", -1),
        ("units", True),
        ("units", 2.0),
        ("engine", "XA"),
        ("engine", "x"),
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
    [(4, 6), (4, 68), (5, 65), (5, -1), (7, 65), (7, -1), (8, "fast"), (3, "XA")],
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


def test_the_public_entries_write_the_routed_engines_bits():
    for name in ("complex64_mixed", "uv_float64_mixed", "shape_64x64"):
        for isa in ISAS:
            call = cases.case(name)
            result, image, normalization = _run(call, fast.bind(call.entry, isa=isa))
            _, twin_image, twin_normalization = _routed(name)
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
    routed = cases.expected_path(call)
    assert (path, info["engine"], info["reason"]) == (routed, routed, None)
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
        "I",
        info | {"engine": "I"},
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


def _range_and_values(entry, values_first):
    """The decline base of ``entry`` (at frequency c) failing both domain
    checks on different samples: an infinite weight on the first sample and
    (|u| + |v|) + |w| = 2^50 on the last row, or the other way round."""
    first, last = (0, 0), (2, 3)
    values, row = (first, last) if values_first else (last, first)
    make = cases._with(
        uvw=cases._at(row, (2.0**49, 2.0**48, 2.0**48)),
        frequency_coord=np.full(2, cases.C),
        weight=cases._at((*values, 0, 0), np.inf),
    )
    return make(cases.decline_base(entry))


@pytest.mark.parametrize(
    "entry, values_first",
    [(cases.IMAGE, True), (cases.IMAGE, False), (cases.UV, True)],
)
def test_a_call_failing_the_range_and_the_values_is_a_range_decline(
    entry, values_first
):
    """The predicate's order (args, overlap, empty, range, values): a call
    whose samples fail both the range and the values check, in either order
    of the samples, is declined for ``"range"`` (the scan keeps checking the
    range after a values failure), writes nothing, and the entry gives the
    reference's result."""
    call = _range_and_values(entry, values_first)
    assert call.reason() == cases.RANGE
    before = _outputs(call)
    with np.errstate(all="ignore"):
        for engine in ("auto", "I"):
            path, info = ext.decide(call.entry, call.args, call.kwargs, engine)
            assert (path, info["reason"]) == ("declined", cases.RANGE), engine
    for array, initial in zip(_outputs(call), before, strict=True):
        assert _same_bits(array, initial)
    expected = _outcome(call, getattr(reference, entry))
    got = _outcome(_range_and_values(entry, values_first), fast.bind(entry, isa=ISA))
    assert got[0] == expected[0] == "runs"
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
    """n_m = 0: the fast entries decline the call and divide by nothing. The
    reference runs it since main's #479 (the fix of #473) and died of SIGFPE
    on it before; the subprocess keeps such a crash out of the session."""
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
    """A call that ``resolve`` gives for ``dft_image=fast`` with a trace
    writes its path and the small-angle mode (the kernels parameter's route,
    as a call site resolves it)."""
    call = cases.case(name) if name in cases.CORPUS else cases.decline(name)[0]
    kernels = {"selection": "dft_image=fast", "trace": str(tmp_path)}
    with np.errstate(all="ignore"):
        resolve(kernels, "dft_image", call.entry)(*call.args, **call.kwargs)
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
    if engine == "auto":  # the routing rule's engine
        expected_path, twin_image, twin_normalization = _routed(name)
    else:
        expected_path, (twin_image, twin_normalization, _) = "I", _twin_p(name)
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
            assert path == expected_path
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
        rows = dict(rows=(8, 18), engine="I")
        assert fast._image_part(call.entry, *call.args, **rows, **call.kwargs) == "I"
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
def _single(array):
    return array.astype(np.complex64 if array.dtype.kind == "c" else np.float32)


#: How the caller can hold the samples: single precision, one channel or
#: polarization of a larger array, another order of the axes, or unaligned.
STORAGES = {
    "single": lambda x: x,
    "single_strided": lambda x: np.repeat(x, 3, axis=-1)[..., ::3],
    "single_fortran": np.asfortranarray,
    "single_misaligned": _misaligned,
}


@pytest.mark.parametrize("storage", STORAGES)
@pytest.mark.parametrize("name", ["complex64_mixed", "uv_float32_true", "planes_2x3"])
def test_the_storage_of_the_samples_changes_no_bit(name, storage):
    """Samples of single precision, or with strides, are read in place in double
    precision: the call takes the path and writes the bits of the call with
    contiguous double-precision copies of them."""
    call = cases.case(name)
    samples = {
        k: _single(call.values[k]) for k in ("vis_data", "weight") if k in call.values
    }
    doubles = {k: v.astype(call.values[k].dtype) for k, v in samples.items()}
    stored = {k: STORAGES[storage](v) for k, v in samples.items()}
    expected = call.replace(**doubles)
    path = expected.run(getattr(fast, call.entry))
    outputs = {k: cases.case(name).values[k] for k in cases.WRITTEN}
    given = call.replace(**stored, **outputs)
    assert given.run(getattr(fast, call.entry)) == path != fast.DECLINED
    for k in cases.WRITTEN:
        assert _same_bits(given.values[k], expected.values[k]), k


@pytest.mark.parametrize("name", ["complex64_mixed", "uv_float32_true", "planes_2x3"])
def test_misaligned_inputs_and_outputs_are_read_and_written_in_place(name):
    routed, twin_image, twin_normalization = _routed(name)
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
        assert fast.decide(fresh.entry, *fresh.args, **fresh.kwargs)[0] == routed
        assert _entry_path(fresh, isa) == routed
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
        _entry_path(call)  # tens of milliseconds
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


def _check_twin(name, call, label):
    """The call's outputs are ``ir_twin("P")``'s on the corpus case ``name``."""
    twin_image, twin_normalization, _ = _twin_p(name)
    image, normalization = _outputs(call)
    assert _same_bits(image, twin_image), label
    assert _same_bits(normalization, twin_normalization), label


def _check_entry(name, call, path, label):
    """A call of the entry: the routing rule's path and its engine's bits."""
    _check_routed(name, call, path, label)


def test_two_concurrent_calls_on_two_images():
    """Two Python threads call the entry at once (the GIL released), each on
    its own image with 2 threads of its own: each gets its own bits."""
    names = ["shape_64x64", "shape_33x17"]

    def image(barrier, paths, i, call, isa):
        barrier.wait()
        paths[i] = _entry_path(call, isa)

    for round_ in range(3):
        calls = [cases.case(n).replace(processing_function_threads=2) for n in names]
        barrier = threading.Barrier(len(calls))
        paths = [None] * len(calls)
        threads = [
            threading.Thread(
                target=image,
                args=(barrier, paths, i, call, ISAS[(i + round_) % len(ISAS)]),
            )
            for i, call in enumerate(calls)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        for name, call, path in zip(names, calls, paths, strict=True):
            _check_entry(name, call, path, (name, round_))


def _repickled(array):
    """``array`` through pickle protocol 5, its buffer received at an odd
    address (as Dask's deserialised frames): writable and misaligned."""
    buffers = []
    data = pickle.dumps(array, protocol=5, buffer_callback=buffers.append)
    views = []
    for buffer in buffers:
        raw = buffer.raw()
        store = bytearray(raw.nbytes + 1)
        store[1:] = raw
        views.append(memoryview(store)[1:])
    return pickle.loads(data, buffers=views)


@pytest.mark.parametrize("name", ["complex64_mixed", "uv_float32_true", "planes_2x3"])
def test_pickled_arrays_are_written_in_place(name):
    for isa in ISAS:
        call = cases.case(name)
        values = {
            k: _repickled(v) if isinstance(v, np.ndarray) else v
            for k, v in call.values.items()
        }
        for k, v in values.items():
            if isinstance(v, np.ndarray):
                assert v.flags.writeable and not v.flags.aligned, k
                assert v.tobytes() == call.values[k].tobytes(), k
        call = call.replace(**values)
        image, normalization = values["image"], values["normalization"]
        path = _entry_path(call, isa)
        assert call.values["image"] is image
        assert call.values["normalization"] is normalization
        _check_entry(name, call, path, (name, isa))


@pytest.mark.parametrize("name", ["complex64_mixed", "uv_float64_mixed", "planes_2x3"])
def test_keyword_and_positional_calls_give_the_same_bits(name):
    """By position but the thread count (the corpus' form), every argument by
    name, the first three by position, and every argument by position."""
    count = len(cases.PARAMETERS[cases.case(name).entry])
    for positional in (None, 0, 3, count):
        for isa in ISAS:
            call = dataclasses.replace(cases.case(name), positional=positional)
            if positional is not None:
                assert len(call.args) == positional
            _check_entry(name, call, _entry_path(call, isa), (name, positional, isa))
        call = dataclasses.replace(cases.case(name), positional=positional)
        _run(call, fast.bind(call.entry))
        _check_entry(
            name, call, cases.expected_path(call), (name, positional, "public")
        )


def test_the_default_thread_count_is_the_references():
    """The default of ``processing_function_threads`` is the reference's 1:
    in the reference's signatures, in the corpus's mirror of the arguments,
    and in the binding, whose default no bit can show (no bit depends on the
    thread count), so it is read from the source (``int threads = 1;`` before
    the argument is read); and a call without it and one with 1 give the
    same bits and the same decision."""
    for entry in cases.ENTRIES:
        signature = getattr(reference, entry).__doc__.splitlines()[0]
        assert re.search(r"processing_function_threads: [^=,()]+ = 1\)", signature)
    binding = _code(MODULE / "python/bindings.cpp")
    defaults = re.findall(r"\bint threads = (\w+);\s*if \(bound\[10 \+ o\]\)", binding)
    assert defaults == ["1"]
    name = "threads_default"
    call = cases.case(name)
    assert "processing_function_threads" not in call.values
    named = cases.named(call.entry, call.args, call.kwargs)
    assert (
        named["processing_function_threads"]
        == 1
        == cases.DEFAULTS["processing_function_threads"]
    )
    explicit = cases.case(name).replace(processing_function_threads=1)
    decided = fast.decide(call.entry, *call.args, **call.kwargs)
    assert decided == fast.decide(explicit.entry, *explicit.args, **explicit.kwargs)
    for run in (call, explicit):
        _check_entry(name, run, _entry_path(run), run.kwargs)
    call = cases.case(name)
    _run(call, fast.bind(call.entry))
    _check_entry(name, call, cases.expected_path(call), "public")


@pytest.mark.parametrize("entry", cases.ENTRIES)
def test_a_call_without_a_valid_sample_takes_engine_ir_and_writes_nothing(entry):
    """Every weight NaN or zero: the call is taken (``"I"``, its 12 x 10 grid
    does not fold) and, as in the reference, nothing is written, image or
    normalization."""
    options = dict(entry=entry, dtype="float64", w="mixed", prior="random")
    options |= dict(edits=("no_valid_sample",), seed=31)
    ref_call = cases.synth(**options)
    before = _outputs(ref_call)
    _run(ref_call, getattr(reference, entry))
    assert all(
        _same_bits(a, b) for a, b in zip(_outputs(ref_call), before, strict=True)
    )
    for isa in ISAS:
        call = cases.synth(**options)
        path, info = fast.decide(entry, *call.args, **call.kwargs)
        assert (path, info["samples"], info["planes_with_samples"]) == ("I", 0, 0)
        assert cases.expected_path(call) == "I"
        assert _entry_path(call, isa) == "I"
        assert all(
            _same_bits(a, b) for a, b in zip(_outputs(call), before, strict=True)
        )


#: Cases of at most 20 rows (5 reference row tiles) whose every partition into
#: parts of whole row tiles is run (PP 3.3, A P21).
EVERY_PARTITION = ["shape_20x70", "shape_17x200", "uv_planes"]


@pytest.mark.parametrize("name", EVERY_PARTITION)
def test_every_partition_into_4_row_parts_is_the_whole_call(name):
    """``_image_part(engine="I")`` on every subset of the cuts between the
    reference's row tiles (the parts in order, or in reverse order every
    other time; the part at row 0 writes the normalization; the instruction
    set alternating): the whole call's bits, ``ir_twin("P")``'s."""
    twin_image, _, _ = _twin_p(name)
    n_l = twin_image.shape[3]
    starts = list(range(4, n_l, 4))
    assert n_l <= 20 and len(starts) >= 2
    for subset in range(2 ** len(starts)):
        cuts = [s for i, s in enumerate(starts) if subset >> i & 1]
        bounds = [0, *cuts, n_l]
        parts = list(zip(bounds[:-1], bounds[1:], strict=True))
        call = cases.case(name)
        for i, (r0, r1) in enumerate(parts if subset % 2 == 0 else parts[::-1]):
            with np.errstate(all="ignore"):
                path = fast._image_part(
                    call.entry,
                    *call.args,
                    rows=(r0, r1),
                    write_normalization=r0 == 0,
                    engine="I",
                    isa=ISAS[i % len(ISAS)],
                    **call.kwargs,
                )
            assert path == "I", parts
        _check_twin(name, call, parts)


# ------------------------------------------------------- accuracy (C-I4)
needs_oracle = pytest.mark.skipif(
    not oracles.AVAILABLE, reason="long double is double precision here"
)

#: FD 9.1 item 5's accuracy cases (``synth()`` options), each run at the four
#: image dtypes: every term on the reference's small-angle tiles (a 32 x 32
#: grid of 1e-6 rad cells as A3's, and of 2e-9 rad cells with |u l| up to 6
#: turns), small-angle and full-phase tiles mixed, a wide field, full phases
#: of up to 2.2e7 turns, a chain of 6,000 samples on 8 x 8 pixels (390 kB of
#: inputs, 3.8e5 oracle terms), pixels near the horizon (r^2 = 0.999) and a
#: prior image.
ACCURACY = {
    "small_angle_a3": dict(
        n_l=32, n_m=32, n_time=20, n_baseline=30, cell=1.0e-6, turns=3.0, w="true"
    ),
    "small_angle_6_turns": dict(
        n_l=32, n_m=32, n_time=20, n_baseline=30, cell=2.0e-9, turns=6.0, w="true"
    ),
    "mixed_small_full": dict(
        n_l=32, n_m=32, n_time=20, n_baseline=30, cell=2.0e-5, turns=20.0, w="mixed"
    ),
    "full_phase_wide": dict(
        n_l=32, n_m=32, n_time=20, n_baseline=30, cell=3.0e-3, turns=300.0, w="true"
    ),
    "full_phase_2e7_turns": dict(
        n_l=24, n_m=24, n_time=10, n_baseline=30, cell=1.0e-4, turns=1.1e7, w="large"
    ),
    "chain_6000": dict(
        n_l=8,
        n_m=8,
        n_time=100,
        n_baseline=60,
        n_pol=2,
        cell=1.0e-6,
        turns=1.5,
        w="true",
    ),
    "near_horizon": dict(cases.CORPUS["near_horizon"], n_time=20, n_baseline=30),
    "prior_image": dict(
        n_l=32,
        n_m=32,
        n_time=10,
        n_baseline=30,
        cell=2.0e-5,
        turns=20.0,
        w="mixed",
        prior="random",
    ),
}
IMAGE_DTYPES = ("complex128", "complex64", "float64", "float32")
#: The accuracy cases also run through the uv sampling (float64 and float32).
UV_ACCURACY = ["small_angle_a3", "full_phase_wide", "chain_6000"]


def _accuracy_case(name, dtype, entry=cases.IMAGE):
    seed = zlib.crc32(f"accuracy {name}".encode())
    return cases.synth(entry=entry, dtype=dtype, **ACCURACY[name], seed=seed)


def _bound_check(call):
    """``excess(image)``: max |I - I_oracle| / C-I4's bound over the elements
    and parts of a result of ``call`` (> 1: it fails C-I4); the oracle and
    the prior are the call's as it stands now."""
    prior = call.values["image"].copy()
    with np.errstate(all="ignore"):
        oracle = oracles_image.image(call.entry, *call.args, **call.kwargs)
    pol_map = call.values["pol_map"]
    want = oracles_image.expected(oracle, prior, pol_map)
    bound = oracles_image.ir_bound(oracle, prior, pol_map, prior.dtype)

    def excess(image):
        parts = (image.real, image.imag) if image.dtype.kind == "c" else (image,)
        worst = 0.0
        for got, exact, limit in zip(parts, want, bound, strict=False):
            error = np.abs(got.astype(oracles.LONG) - exact).astype(np.float64)
            assert np.all(error[limit == 0] == 0)  # untouched: the prior
            written = limit > 0
            if written.any():
                worst = max(worst, float(np.max(error[written] / limit[written])))
        return worst

    return excess


def _accuracy(name, dtype, entry):
    """``(excess of engine IR, excess of the reference)``; engine IR is also
    ``ir_twin("P")`` bit for bit."""
    call = _accuracy_case(name, dtype, entry)
    assert call.reason() is None
    excess = _bound_check(call)
    assert _fast_path(call) == "I"
    twin_call = _accuracy_case(name, dtype, entry)
    with np.errstate(all="ignore"):
        twin.ir_twin(entry, *twin_call.args, small_angle="P", **twin_call.kwargs)
    assert all(
        _same_bits(a, b)
        for a, b in zip(_outputs(call), _outputs(twin_call), strict=True)
    )
    ref_call = _accuracy_case(name, dtype, entry)
    _run(ref_call, getattr(reference, entry))
    return excess(call.values["image"]), excess(ref_call.values["image"])


@needs_oracle
@pytest.mark.parametrize("dtype", IMAGE_DTYPES)
@pytest.mark.parametrize("name", sorted(ACCURACY))
def test_engine_ir_and_the_reference_meet_the_accuracy_bound(name, dtype):
    fast_excess, ref_excess = _accuracy(name, dtype, cases.IMAGE)
    assert fast_excess <= 1.0, f"engine IR: {fast_excess:.3g} of the bound"
    assert ref_excess <= 1.0, f"reference: {ref_excess:.3g} of the bound"


@needs_oracle
@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("name", UV_ACCURACY)
def test_the_uv_sampling_meets_the_accuracy_bound(name, dtype):
    fast_excess, ref_excess = _accuracy(name, dtype, cases.UV)
    assert fast_excess <= 1.0, f"engine IR: {fast_excess:.3g} of the bound"
    assert ref_excess <= 1.0, f"reference: {ref_excess:.3g} of the bound"


@needs_oracle
@pytest.mark.parametrize("dtype", ["complex128", "float64"])
def test_the_bound_catches_a_scaled_value_and_a_series_cut_to_first_order(
    dtype, monkeypatch
):
    """On double-precision outputs (a float32 output's own rounding, 6e-8 of
    the sums, would hide both): engine IR's output with its largest value
    scaled by 1 + 1e-9, and the reference's arithmetic with its small-angle
    series cut after its first term (cos x = 1, sin x = x) on a case whose
    every term is on a small-angle tile, fail C-I4."""
    name = "small_angle_a3"
    call = _accuracy_case(name, dtype)
    excess = _bound_check(call)
    assert _fast_path(call) == "I"
    image = call.values["image"].copy()
    assert excess(image) <= 1.0
    perturbed = image.copy()
    flat = perturbed.reshape(-1)
    flat[np.argmax(np.abs(flat))] *= 1.0 + 1.0e-9
    assert excess(perturbed) > 1.0

    def first_order(x):
        return np.ones_like(x), x

    monkeypatch.setattr(twin, "cos_sin_of_small_angle", first_order)
    cut = _accuracy_case(name, dtype)
    mask = twin.ir_twin(cut.entry, *cut.args, small_angle="R", **cut.kwargs)
    assert mask.all()
    assert excess(cut.values["image"]) > 1.0


def _large_w_case(dtype):
    """16 x 16 pixels of 1e-3 rad (|u l|, |v m| <= 8 turns), 40 samples with
    |w| from 0.5 to 1 times 1e3 / max |n - 1| wavelengths: |w (n - 1)| up to
    1e3 turns, every term on the reference's full-phase branch."""
    call = cases.synth(dtype=dtype, n_l=16, n_m=16, cell=1.0e-3, w="zero", seed=37)
    _, n_minus_one = cases.direction_n(call.values["l"], call.values["m"])
    uvw = call.values["uvw"]
    rng = np.random.default_rng(37)
    rows = uvw.shape[0] * uvw.shape[1]
    w = rng.choice([-1.0, 1.0], rows) * rng.uniform(0.5, 1.0, rows)
    w *= 1.0e3 / np.abs(n_minus_one).max()
    scale = call.values["frequency_coord"][0] / cases.C
    uvw[..., 2] = (w / scale).reshape(uvw.shape[:2])
    return call


@needs_oracle
@pytest.mark.parametrize("dtype", ["complex128", "float64"])
def test_the_bound_catches_n_minus_one_off_by_one_ulp_of_n(dtype, monkeypatch):
    """At |w (n - 1)| of 1e3 turns engine IR is the reference (full phase)
    and meets C-I4; the twin with n - 1 shifted by one ulp of n (2^-53, the
    error of forming n - 1 as fl(n) - 1) fails it. A shift of one ulp of
    n - 1 itself stays within C-I4 by construction: it moves a phase by at
    most 2 eps |w (n - 1)| turns, 4 pi T eps of the sum, below the bound's
    6 pi T eps (so FD 9.1 item 6's "1 ulp" is n's)."""
    call = _large_w_case(dtype)
    excess = _bound_check(call)
    terms, mixed = twin.w_paths(call.entry, *call.args, **call.kwargs)
    assert terms[0] == terms[1] == mixed == 0 and terms[2] > 0
    path, info = fast.decide(call.entry, *call.args, engine="I", **call.kwargs)
    assert (path, info["small_angle_tiles"]) == ("I", 0)
    ref_call = _large_w_case(dtype)
    _run(ref_call, getattr(reference, ref_call.entry))
    assert _fast_path(call) == "I"
    assert _same_bits(call.values["image"], ref_call.values["image"])
    assert excess(call.values["image"]) <= 1.0
    direction_n = cases.direction_n

    def shifted(by):
        def shifted_direction_n(l, m):
            n, n_minus_one = direction_n(l, m)
            return n, n_minus_one + by(n, n_minus_one)

        run = _large_w_case(dtype)
        with monkeypatch.context() as patch:
            patch.setattr(cases, "direction_n", shifted_direction_n)
            twin.ir_twin(run.entry, *run.args, small_angle="P", **run.kwargs)
        return run.values["image"]

    assert excess(shifted(lambda n, n_minus_one: np.spacing(n))) > 1.0
    assert excess(shifted(lambda n, n_minus_one: np.spacing(n_minus_one))) <= 1.0


# ------------------------------------------------- full phase = predict
def _equal_as_values(a, b):
    """Bitwise equal parts, zeros compared as values (+0 == -0)."""
    return all(
        np.array_equal(x, y)
        and _same_bits(np.where(x == 0, 0, x), np.where(y == 0, 0, y))
        for x, y in zip(
            (a.real, a.imag) if a.dtype.kind == "c" else (a,),
            (b.real, b.imag) if b.dtype.kind == "c" else (b,),
            strict=True,
        )
    )


def test_full_phase_terms_are_dft_predicts():
    """FD 9.1 item 7. One sample of value 1 (weight 1) with w != 0 on the
    reference's full-phase tiles, imaged at every pixel q, is the reference
    extension's ``dft_predict`` of the model n_q at q (so M / n = 1),
    conjugated: the image's parts are fl(n_q Re V) and fl(n_q (-Im V)) in the
    image's precision, bit for bit (zeros compared as values), for the four
    image dtypes and the uv sampling (fl(n_q Re V))."""
    n_l, n_m, cell = 7, 6, 1.0e-2
    l = (np.arange(n_l) - n_l // 2) * -cell
    m = (np.arange(n_m) - n_m // 2) * cell
    n, _ = cases.direction_n(l, m)
    frequency = np.array([cases.C])  # fl(f / c) = 1: uvw in wavelengths
    maps = {k: np.zeros(1, np.int64) for k in ("frequency_map", "time_map", "pol_map")}
    rng = np.random.default_rng(41)
    for k in range(6):
        uvw = np.zeros((1, 1, 3))
        uvw[0, 0, :2] = rng.uniform(-300.0, 300.0, 2)
        uvw[0, 0, 2] = rng.choice([-1.0, 1.0]) * rng.uniform(1.0e3, 1.0e4)
        predicted = np.empty((n_l, n_m), np.complex128)
        for i in range(n_l):
            for j in range(n_m):
                model = np.zeros((1, 1, 1, n_l, n_m))
                model[0, 0, 0, i, j] = n[i, j]
                vis = np.zeros((1, 1, 1, 1), np.complex128)
                reference.dft_predict(model, vis, uvw, frequency, *maps.values(), l, m)
                predicted[i, j] = vis[0, 0, 0, 0]
        for entry in cases.ENTRIES:
            for dtype in cases.IMAGE_DTYPES[entry]:
                values = dict(
                    image=np.zeros((1, 1, 1, n_l, n_m), dtype),
                    normalization=np.zeros((1, 1, 1)),
                    vis_data=np.ones((1, 1, 1, 1), np.complex128),
                    uvw=uvw,
                    frequency_coord=frequency,
                    **maps,
                    weight=np.ones((1, 1, 1, 1)),
                    l=l,
                    m=m,
                )
                names = cases.PARAMETERS[entry]
                call = cases.Call(entry, {p: values[p] for p in names if p in values})
                terms, _ = twin.w_paths(entry, *call.args, **call.kwargs)
                assert list(terms) == [0, 0, n_l * n_m]
                for isa in ISAS:
                    call.values["image"][...] = 0
                    assert _fast_path(call, isa) == "I"
                    image = call.values["image"][0, 0, 0]
                    expected = np.empty(image.shape, image.dtype)
                    if image.dtype.kind == "c":
                        expected.real = n * predicted.real
                        expected.imag = n * -predicted.imag
                    else:
                        expected[...] = n * predicted.real
                    assert _equal_as_values(image, expected), (k, entry, dtype, isa)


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


def test_engine_xa_takes_its_w_term_from_the_one_tree():
    """Engine XA (``src/dft_image_xa.inc``) has no tree, series or reduction
    of its own: it defines none of the trees' functions and names none of
    their constants; its only floating literals are +0 and the core's domain
    of 1/8 turn; its phases go through ``cos_sin_lanes`` (the row and column
    tables, after path S's exact ``reduced_turns``), and its w term is
    fl(w (n - 1)) of a sample and a quad's n - 1, by the core only behind
    the domain test and the ``core`` option, else by ``cos_sin_lanes``."""
    xa = _code(MODULE / "src/dft_image_xa.inc")
    assert "kSin" not in xa and "kCos" not in xa and "kTwoPi" not in xa
    defined = re.findall(r"inline (?:void|Vec|bool) (\w+)\(", xa)
    assert not {"cos_sin_of_x", "cos_sin_lanes", "core_lanes"} & set(defined)
    literals = set(re.findall(r"(?<![\w.])\d+\.\d*(?:e[+-]?\d+)?", xa))
    assert literals <= {"0.0", "0.125"}
    assert "constexpr double kCoreTurns = 0.125;" in xa
    assert re.findall(r"(?<!void )core_lanes\(([^,]*),", xa) == ["turns"]
    assert len(re.findall(r"(?<!void )cos_sin_lanes\(", xa)) == 3
    flat = " ".join(xa.split())
    assert "const Vec turns = splat(t.w[index[k]]) * nu;" in flat
    assert (
        "if (!Full && within_core(turns)) { core_lanes(turns, cos_e, sin_e); }"
        " else { cos_sin_lanes(turns, cos_e, sin_e); }"
    ) in flat
    assert "abs_lanes(turns) <= splat(kCoreTurns)" in flat
    assert flat.count("reduced_turns_lanes(") == 3  # its definition, rows, columns


def _body(code, signature):
    """The body of the function whose definition begins with ``signature``
    in ``code`` (comments stripped), from its opening brace to its closing
    one."""
    begin = code.index("{", code.index(signature))
    depth = 0
    for at in range(begin, len(code)):
        depth += {"{": 1, "}": -1}.get(code[at], 0)
        if depth == 0:
            return code[begin : at + 1]
    raise AssertionError(f"no body for {signature!r}")


def _in_try(body, needle):
    """For each occurrence of ``needle`` in ``body`` (a function's body,
    comments stripped), whether it lies inside a ``try`` block."""
    marks, blocks = [], []
    for match in re.finditer(r"[{}]|" + re.escape(needle), body):
        if match.group() == "{":
            blocks.append(bool(re.search(r"\btry\s*$", body[: match.start()])))
        elif match.group() == "}":
            blocks.pop()
        else:
            marks.append(any(blocks))
    return marks


def test_no_write_of_a_taken_call_runs_where_an_exception_declines():
    """FD 2.1: a failure declines with both outputs untouched, so every
    allocation and the team's start come before the first write, and none
    of the code from the first write on runs inside the ``try`` blocks whose
    ``catch`` clauses return "declined" (an exception there propagates, the
    binding's error, rather than declining a call already written, which the
    wrapper would then run again by the reference). In ``run_call``, engine
    XA's call (``run_xa``) and engine IR's write of the normalization, its
    loop and its writes; in ``run_xa``, the normalization written back,
    every loop of the team and the writes, are outside every ``try`` (review
    r1, C2: ``run_xa`` ran inside ``run_call``'s)."""
    code = _code(MODULE / "src/dft_image.cpp")
    after_first_write = {
        "Path run_call(": (
            "return run_xa(",
            "std::memcpy(call.normalization,",
            "team->run(",
            "write(call, g,",
        ),
        "Path run_xa(": (
            "std::memcpy(call.normalization,",
            "team->run(",
            "xa_write_typed<",
        ),
    }
    for signature, needles in after_first_write.items():
        assert code.count(signature) == 1, signature
        body = _body(code, signature)
        assert "try {" in body and "return Path::declined;" in body
        for needle in needles:
            marks = _in_try(body, needle)
            assert marks and not any(marks), (signature, needle, marks)


#: Every form of a read or write of the environment: the mapping of ``os``,
#: with or without its module name (as after a from-import) and its bytes
#: form, and the get, secure get, set, unset and put functions of C and of
#: ``os`` (the canned lines of the test below; the names are split, so that
#: this file holds none of them).
ENVIRONMENT = re.compile(r"\ben" + r"vironb?\b|\b\w*(?:get|set|put)en" + r"v\b")
#: The test files and helpers that the lane added, next to this file.
LANE_TESTS = (
    "test_dft_image_fast.py",
    "test_dft_image_fast_xa.py",
    "test_dft_image_fast_dask.py",
    "test_dft_image_twin.py",
    "dft_image_cases.py",
    "dft_image_twin.py",
    "oracles_image.py",
)


def test_the_new_files_read_no_environment():
    """No file that the lane added (the module, ``pyaccept.hpp``, the tests
    and their corpus, twin and oracle) names the environment in any form of
    :data:`ENVIRONMENT`, which matches each form and not the word
    environment."""
    env, get = "en" + "viron", "get" + "env"
    for line in (
        f"os.{env}['X']",
        f"from os import {env}",
        f"{env}.get('X')",
        f"{env}b[b'X']",
        f"os.{get}('X')",
        f'std::{get}("X")',
        f'secure_{get}("X")',
        "set" + 'env("X", "1", 1);',
        "unset" + 'env("X");',
        "os.put" + "env('X', '1')",
    ):
        assert ENVIRONMENT.search(line), line
    assert not ENVIRONMENT.search("no environment read, the environment's variables")
    files = [*_sources(), MODULE / "__init__.py"]
    files += [REPO / "src/astroviper/_kernels/fast/common/pyaccept.hpp"]
    files += [Path(__file__).with_name(name) for name in LANE_TESTS]
    assert Path(__file__) in files
    for path in files:
        assert not ENVIRONMENT.search(path.read_text()), path.name


def test_the_module_keeps_to_its_namespace_and_the_fast_dfts_read_only_files():
    """A P27: the module's code is in its own namespace, never the fast
    dft's; it includes neither ``dft_call.hpp`` (its inline functions would
    put weak symbols in the AVX2 objects) nor ``dft_b_kernels.inc`` (L3's
    unmerged vector tree), and of ``fast/dft`` only its three read-only
    files, by relative includes (no include directory)."""
    from_fast_dft = set()
    for path in _sources():
        code = _code(path)
        assert not re.search(r"\bnamespace\s+dft_fast\b", code), path.name
        assert "dft_call" not in code and "dft_b_kernels" not in code, path.name
        if path.suffix != ".txt":
            included = re.findall(r'#include\s+"([^"]+)"', code)
            from_fast_dft |= {name for name in included if "dft/" in name}
    assert from_fast_dft == {
        "../../dft/include/dft_fast.hpp",
        "../../dft/include/dft_s_kernels.hpp",
        "../../dft/src/dft_s_kernels.inc",
    }
    for name in ("include/dft_image_fast.hpp", "src/dft_image.cpp"):
        assert "namespace dft_image_fast {" in _code(MODULE / name), name
    assert "INCLUDE_DIRS" not in (MODULE / "CMakeLists.txt").read_text()


# ----------------------------------------------- the GPU imager's interface
def test_the_package_re_exports_what_the_gpu_imager_uses():
    """A P19: the package holds ``decide``, ``DECLINED``, ``SMALL_ANGLE``,
    ``_pack``, ``_image_part``, ``ISA`` and ``RATES``, and imports the
    extension at import (a missing one is the package's
    ``ModuleNotFoundError``, the next test)."""
    for name in ("decide", "DECLINED", "SMALL_ANGLE", "_pack", "_image_part"):
        assert callable(getattr(fast, name)) or isinstance(getattr(fast, name), str)
    assert (fast.DECLINED, fast.SMALL_ANGLE, fast.ISA) == (
        ext.DECLINED,
        ext.SMALL_ANGLE,
        ext.ISA,
    )
    assert set(fast.RATES) == {"I", "X"}
    assert fast._ext is ext
    assert sys.modules[f"{fast.__name__}._dft_image_fast_ext"] is ext


#: Run in a fresh interpreter, whose finder blocks the extension as a build
#: without it (fast kernels OFF, or a failed compile probe) lacks it.
NOT_BUILT = r"""
import importlib.abc
import json
import sys

import pytest

PACKAGE = "astroviper._kernels.fast.dft_image"
NAME = PACKAGE + "._dft_image_fast_ext"


class NotBuilt(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == NAME:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None


sys.meta_path.insert(0, NotBuilt())
try:
    import astroviper._kernels.fast.dft_image
    raised = None
except ImportError as error:
    raised = [type(error).__name__, error.name]
skipped = {}
for module in (NAME, PACKAGE):
    try:
        pytest.importorskip(module, reason="not built", exc_type=ModuleNotFoundError)
        skipped[module] = False
    except pytest.skip.Exception:
        skipped[module] = True
    except ImportError as error:
        skipped[module] = type(error).__name__
print("RESULT", json.dumps({"raised": raised, "skipped": skipped}))
"""


def test_without_the_extension_the_package_raises_module_not_found(run_python):
    """A build without the extension (a finder blocks it in a fresh
    interpreter): importing the package raises ``ModuleNotFoundError`` naming
    the extension, as hogbom=fast's package does, so that
    ``pytest.importorskip`` of the extension or of the package skips (this
    file's own import, and dft_image=gpu's tests of a build without it). The
    form ``from <package> import <module>`` raised a plain ``ImportError``
    there, which ``importorskip`` re-raises: those tests errored instead."""
    out = run_python("-c", NOT_BUILT)
    result = json.loads(out.rpartition("RESULT ")[2])
    name = "astroviper._kernels.fast.dft_image._dft_image_fast_ext"
    assert result == {
        "raised": ["ModuleNotFoundError", name],
        "skipped": {name: True, "astroviper._kernels.fast.dft_image": True},
    }


def test_rates_are_the_measured_terms_per_second_of_each_entry_and_path():
    """A P31, in the GPU imager's layout: ``RATES = {"I": {entry: (path 0,
    path 1, path 2)}}``, engine IR's terms (kept samples x pixels) per second
    and thread by the reference's w evaluation (w = 0, small-angle tiles,
    full phase), for both entries; each a finite float > 0, path 0 (the
    separable product without a w term) the fastest."""
    assert set(fast.RATES) == {"I", "X"}
    rates = fast.RATES["I"]
    assert type(rates) is dict and set(rates) == set(fast.ENTRIES)
    for entry, by_path in rates.items():
        assert type(by_path) is tuple and len(by_path) == 3, entry
        for rate in by_path:
            assert type(rate) is float and np.isfinite(rate) and rate > 0, entry
        assert by_path[0] == max(by_path), entry


def test_engine_xas_rates_are_per_part_and_above_engine_irs():
    """Engine XA's row (L9 S2.3): ``RATES["X"] = {entry: (Z part, N part)}``,
    terms per second and thread of its w = 0 samples and of its w != 0
    samples, for both entries; each a finite float > 0, the Z part (the real
    GEMM) the faster, and each above engine IR's on the same terms (path 0;
    and the slowest of paths 1 and 2, as a true-w call mixes them)."""
    rates = fast.RATES["X"]
    assert type(rates) is dict and set(rates) == set(fast.ENTRIES)
    for entry, (z_part, n_part) in rates.items():
        for rate in (z_part, n_part):
            assert type(rate) is float and np.isfinite(rate) and rate > 0, entry
        assert z_part > n_part, entry
        ir = fast.RATES["I"][entry]
        assert z_part > ir[0] and n_part > min(ir[1:]), entry


@pytest.mark.parametrize("name", ["planes_2x3", "uv_planes"])
def test_the_interface_the_gpu_imager_uses(name):
    """NOTES_l10's "Interface this step assumes from L9 S1", pinned:
    ``decide(engine="I")`` takes the call with ``info["samples"]`` (an int) and
    ``info["reason"]`` None; ``_pack`` gives ``plane_start`` (n_planes + 1,
    int64, from 0 to the samples), ``u``, ``v``, ``w`` (float64, one per
    sample) and ``values`` (float64, (samples, n_pol, 2), or 1 for the uv
    sampling); neither writes; ``_image_part`` takes parts starting on a
    reference row tile (else ValueError, nothing written), the GPU's share
    ``(r_s, n_l)`` without the normalization writes only those rows, and with
    the CPU's rest ``(0, r_s)`` and the normalization it is the whole call."""
    call = cases.case(name)
    before = _outputs(call)
    path, info = fast.decide(call.entry, *call.args, engine="I", **call.kwargs)
    assert (path, info["reason"]) == ("I", None) and type(info["samples"]) is int
    plane_start, u, v, w, values = fast._pack(
        call.entry, *call.args, write_normalization=False, **call.kwargs
    )
    m_time, m_chan, _, n_l, _ = call.values["image"].shape
    n_pol = len(call.values["pol_map"])
    samples = info["samples"]
    assert plane_start.dtype == np.int64 and plane_start.shape == (m_time * m_chan + 1,)
    assert plane_start[0] == 0 and plane_start[-1] == samples > 0
    for array in (u, v, w):
        assert array.dtype == np.float64 and array.shape == (samples,)
    components = 2 if call.entry == cases.IMAGE else 1
    assert values.dtype == np.float64 and values.shape == (samples, n_pol, components)
    assert all(_same_bits(a, b) for a, b in zip(_outputs(call), before, strict=True))
    options = dict(engine="I", isa=ISAS[-1], **call.kwargs)
    with pytest.raises(ValueError, match="rows="):
        fast._image_part(call.entry, *call.args, rows=(2, n_l), **options)
    r_s = 4 * (n_l // 8)
    assert 0 < r_s < n_l
    share = dict(rows=(r_s, n_l), write_normalization=False)
    assert fast._image_part(call.entry, *call.args, **share, **options) == "I"
    image, normalization = _outputs(call)
    assert _same_bits(normalization, before[1])
    assert _same_bits(image[..., :r_s, :], before[0][..., :r_s, :])
    rest = dict(rows=(0, r_s), write_normalization=True)
    assert fast._image_part(call.entry, *call.args, **rest, **options) == "I"
    _check_twin(name, call, name)


def test_the_gpu_imager_sees_a_declined_call_as_declined():
    call, d = cases.decline("weight_inf")
    before = _outputs(call)
    n_l = call.values["image"].shape[3]
    with np.errstate(all="ignore"):
        path, info = fast.decide(call.entry, *call.args, engine="I", **call.kwargs)
        assert (path, info["reason"], info["samples"]) == (
            fast.DECLINED,
            d.reason,
            None,
        )
        assert fast._pack(call.entry, *call.args, **call.kwargs) is None
        rows = dict(rows=(0, n_l), write_normalization=True, engine="I")
        assert fast._image_part(call.entry, *call.args, **rows, **call.kwargs) == (
            fast.DECLINED
        )
    assert all(_same_bits(a, b) for a, b in zip(_outputs(call), before, strict=True))


#: Calls the GPU's CPU route takes: corpus calls of both entries (one by
#: keyword) and folding cases at engine XA's sample floor (the routing
#: rule's engine XA, so engine IR's bits differ from the public call's).
ROUTED = ["planes_2x3", "uv_planes", "keywords", "even_64x64_zero", "uv_f32_mixed"]


def _routed_call(name):
    """A fresh call of :data:`ROUTED`'s or :data:`cases.DECLINES`' ``name``."""
    if name in cases.DECLINES:
        return cases.decline(name)[0]
    if name in cases.CORPUS:
        return cases.case(name)
    spec = cases.FOLD_CASES[name]
    floor = cases.XA_MIN_SAMPLES[spec.get("entry", cases.IMAGE)]
    return cases.synth(**spec | dict(n_time=1, n_baseline=floor), seed=97)


def _bytes(value):
    return np.asarray(value).dtype, np.asarray(value).tobytes()


def _through_the_route(name, isa, form):
    """Two fresh calls of ``name``: one run by ``cases.engine_i`` in its
    ``form`` at ``isa`` (``events``: the path it reported, then the
    arguments of each ``on_decline``), the other by ``_image(engine="I",
    isa=isa)``. Returns ``(call, path, events, before, other, other_path)``:
    ``before`` the bytes of the first's outputs before the run,
    ``other_path`` ``TypeError`` if ``_image`` raised it."""
    call, other = _routed_call(name), _routed_call(name)
    before = [_bytes(call.values[k]) for k in cases.WRITTEN]
    events = []
    route = cases.engine_i(
        fast,
        call.entry,
        isa,
        on_decline=lambda *a, **k: events.append((a, k)),
        report=events.append,
        form=form,
    )

    def image(*args, **kwargs):
        return fast._image(other.entry, *args, engine="I", isa=isa, **kwargs)

    with np.errstate(all="ignore"):
        path = call.run(route)
        try:
            other_path = other.run(image)
        except TypeError:
            other_path = TypeError
    return call, path, events, before, other, other_path


@pytest.mark.parametrize("form", ["part", "image"])
@pytest.mark.parametrize("name", ROUTED + sorted(cases.DECLINES))
def test_engine_i_is_the_gpus_cpu_route(name, form):
    """``cases.engine_i``, the tests' one form of the GPU's CPU route
    (review r1, H4), in its ``_image_part`` form and its ``_image`` form, at
    each ISA: on a call it takes, path "I", reported once, nothing declined,
    the bytes of ``_image(engine="I")`` (engine IR whatever the grid's fold;
    the folding calls at the floor are engine XA's by the routing rule); on
    every decline of the corpus (n_m = 0 too: the module declines it before
    anything runs), "declined" reported, then ``on_decline`` with the call's
    own arguments, nothing written, where ``_image(engine="I")`` declines
    too or, for a private keyword of its own, raises ``TypeError``."""
    declined = name in cases.DECLINES
    if not declined:
        assert cases.expected_path(_routed_call(name)) == (
            "X" if name in cases.FOLD_CASES else "I"
        )
    for isa in ISAS:
        call, path, events, before, other, other_path = _through_the_route(
            name, isa, form
        )
        if not declined:
            assert (path, events, other_path) == ("I", ["I"], "I"), isa
            for key in cases.WRITTEN:
                assert _same_bits(call.values[key], other.values[key]), (isa, key)
            continue
        private = {"engine", "isa"} & set(other.kwargs)
        assert other_path == (TypeError if private else fast.DECLINED), isa
        assert path == fast.DECLINED and len(events) == 2, (isa, events)
        assert events[0] == fast.DECLINED
        args, kwargs = events[1]
        assert len(args) == len(call.args) and kwargs.keys() == call.kwargs.keys()
        assert all(a is b for a, b in zip(args, call.args, strict=True))
        assert all(kwargs[k] is call.kwargs[k] for k in kwargs)
        assert [_bytes(call.values[k]) for k in cases.WRITTEN] == before, isa


#: A fresh interpreter's script: every import of a ``cupy*`` package whose
#: importing frame is AstroVIPER code is recorded and refused (a meta-path
#: finder for first imports, wrappers of ``__import__`` and ``import_module``
#: for cached ones, as ``test_no_cupy_import.py`` watches them: a third-party
#: package, such as zarr, may import CuPy itself), then the package is
#: imported and the case ``argv[1]`` run through ``bind`` and ``decide``; a
#: positive control imports CuPy from a frame of the module's directory.
NO_CUPY = r"""
import builtins, importlib, importlib.abc, importlib.util, json, sys

PACKAGE = importlib.util.find_spec("astroviper").submodule_search_locations[0] + "/"
MACHINERY = ("<frozen importlib", importlib.__file__)
attempts = []


def is_cupy(name, level=0):
    return level == 0 and name.partition(".")[0].startswith("cupy")


def check(name, frame):
    while frame and frame.f_code.co_filename.startswith(MACHINERY):
        frame = frame.f_back
    if frame and frame.f_code.co_filename.startswith(PACKAGE):
        attempts.append(f"{name} from {frame.f_code.co_filename}:{frame.f_lineno}")
        raise ModuleNotFoundError(f"{name} imported by AstroVIPER", name=name)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if is_cupy(name):
            check(name, sys._getframe(1))
        return None


plain_import, plain_import_module = builtins.__import__, importlib.import_module


def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if is_cupy(name, level):
        check(name, sys._getframe(1))
    return plain_import(name, globals, locals, fromlist, level)


def guarded_import_module(name, package=None):
    if is_cupy(name):
        check(name, sys._getframe(1))
    return plain_import_module(name, package)


sys.meta_path.insert(0, Finder())
builtins.__import__ = guarded_import
importlib.import_module = guarded_import_module

from astroviper._kernels.fast import dft_image as fast
from tests.unit.kernels import dft_image_cases as cases

loaded = f"{fast.__name__}._dft_image_fast_ext" in sys.modules
call = cases.case(sys.argv[1])
fast.bind(call.entry)(*call.args, **call.kwargs)
path = fast.decide(call.entry, *call.args, **call.kwargs)[0]
found = list(attempts)
control = compile("import cupy", PACKAGE + "_kernels/fast/dft_image/_control.py", "exec")
try:
    exec(control, {})
    caught = False
except ModuleNotFoundError:
    caught = True
result = {"loaded": loaded, "path": path, "attempts": found, "caught": caught}
print("RESULT", json.dumps(result))
"""


def test_the_module_and_a_call_import_no_cupy(run_python):
    """A fresh interpreter (the case name its only argument): importing the
    package imports the extension, and neither the import nor a call makes
    AstroVIPER code import CuPy (the control's import is caught)."""
    out = run_python("-c", NO_CUPY, "complex64_mixed")
    result = json.loads(out.rpartition("RESULT ")[2])
    assert result == {"loaded": True, "path": "I", "attempts": [], "caught": True}
