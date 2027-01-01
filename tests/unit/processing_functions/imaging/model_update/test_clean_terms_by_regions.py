"""The clean of Taylor terms region by region (``model_update_by_regions.py``), for residuals made
by hand from known components, each with the functions of its region."""

import weakref

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.model_update import subtract_response
from astroviper.processing_functions.imaging.model_update.clean_orthonormal_terms import (
    clean_orthonormal_terms,
)
from astroviper.processing_functions.imaging.model_update.deconvolve import (
    validate_deconvolve_params,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_base import (
    DeconvolverTaylorTerms,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.model_update.model_update_by_regions import (
    clean_terms_by_regions,
    model_update_by_regions,
    subtract_components_by_regions,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    MODEL_UPDATE_CONTINUE,
    MODEL_UPDATE_MAX_ITER_PER_CYCLE,
    MODEL_UPDATE_THRESHOLD_PER_CYCLE,
)

SHAPE = (40, 48)
SQUARES = [(i, i + 20, j, j + 16) for i in (0, 20) for j in (0, 16, 32)]
# The last square has the region of the one before it, as one without a source would.
REGION_OF_SQUARE = np.array([0, 1, 2, 3, 4, 4])
# At the place of this region there is only one term.
OF_ONE_TERM = 3
N_WINDOW = (60, 50)
# Pixels, and the orthonormal terms of Stokes I and Q. The first two are at both sides of a
# border, and each is in the window of the other one.
SOURCES = {
    (9, 15): ([0.7, 0.4, -0.2], [0.0, 0.0, 0.0]),
    (11, 18): ([-0.1, 0.5, 0.1], [0.02, -0.01, 0.03]),
    (25, 3): ([0.3, 0.0, 0.0], [0.06, 0.0, 0.0]),
    (38, 47): ([0.2, -0.1, 0.05], [0.0, 0.0, 0.0]),
}
PARAMS = validate_deconvolve_params({}, input_checked=True)
# As in a model update they are above the largest side lobe of the brightest source.
LEVELS = (0.13, 0.01)


def functions_of(region, n_terms):
    """``Q_k [order, l, m]`` float32 and the factor of a region. A main lobe that is narrower in
    each of five channels, and a side lobe at another place for each region. The channels have
    other weights in each region."""
    n_terms = 1 if region == OF_ONE_TERM else n_terms
    x = np.linspace(-0.4, 0.3, 5)
    l, m = np.indices(N_WINDOW) - np.array(N_WINDOW)[:, None, None] // 2  # noqa: E741
    lobes = np.exp(-(l**2 + m**2) * (1 + x[:, None, None]) ** 2 / 2.0)
    lobes += 0.15 * np.exp(-((l - 7 - region) ** 2 + (m + 4) ** 2) / 2.0)
    lobes += 0.15 * np.exp(-((l + 7 + region) ** 2 + (m - 4) ** 2) / 2.0)
    weight = 1.0 + 0.5 * np.cos(region + 9 * x)
    weight /= weight.sum()
    x -= weight @ x
    x /= np.sqrt(weight @ x**2)
    powers = x[:, None] ** np.arange(2 * n_terms - 1)
    functions = np.einsum("jk,j,jlm->klm", powers, weight, lobes)
    row, column = np.array(N_WINDOW) // 2
    functions /= functions[0, row, column]
    orders = np.add.outer(np.arange(n_terms), np.arange(n_terms))
    factor = np.linalg.cholesky(functions[:, row, column][orders])
    return functions.astype(np.float32), factor


def response(pixel, terms):
    """The residual ``[term, l, m]`` of a source with orthonormal terms, made pixel by pixel."""
    square = [
        i <= pixel[0] < i_end and j <= pixel[1] < j_end
        for i, i_end, j, j_end in SQUARES
    ].index(True)
    functions, factor = functions_of(REGION_OF_SQUARE[square], len(terms))
    n_terms = len(factor)
    moments = np.linalg.solve(factor.T, np.asarray(terms)[:n_terms])
    out = np.zeros((len(terms), *SHAPE))
    rows, columns = np.indices(SHAPE)
    i = rows - pixel[0] + N_WINDOW[0] // 2
    j = columns - pixel[1] + N_WINDOW[1] // 2
    is_inside = (i >= 0) & (i < N_WINDOW[0]) & (j >= 0) & (j < N_WINDOW[1])
    for t in range(n_terms):
        for q in range(n_terms):
            out[t][is_inside] += (
                functions[t + q, i[is_inside], j[is_inside]].astype(float) * moments[q]
            )
    out[:n_terms] = np.linalg.solve(factor, out[:n_terms].reshape(n_terms, -1)).reshape(
        n_terms, *SHAPE
    )
    return out


def image(n_terms, dtype=np.float64):
    """The residual of I and Q with the sources, [term, polarization, l, m]."""
    residual = np.zeros((n_terms, 2, *SHAPE))
    for pixel, of_planes in SOURCES.items():
        for plane, terms in enumerate(of_planes):
            residual[:, plane] += response(pixel, terms[:n_terms])
    return residual.astype(dtype)


def regions(n_terms, reads=None):
    """``regions_xds`` and ``read_region``, which appends the regions to ``reads``."""
    regions_xds = xr.Dataset(
        {
            "SQUARE_PIXELS": (("square", "l_m_limit"), SQUARES),
            "REGION_OF_SQUARE": (("frequency", "square"), REGION_OF_SQUARE[None]),
        }
    )

    def read_region(region):
        if reads is not None:
            reads.append(region)
        return functions_of(region, n_terms)

    return regions_xds, read_region


def clean(
    residual,
    n_terms,
    threshold=LEVELS,
    max_iter=(10000, 10000),
    mask=None,
    deconvolver="mtmfs",
    reads=None,
    **options,
):
    """Clean ``residual`` in place, with the regions that are read appended to ``reads``."""
    if mask is None:
        mask = np.ones((residual.shape[1], *SHAPE), dtype=bool)
    return clean_terms_by_regions(
        deconvolver,
        *regions(n_terms, reads),
        residual,
        mask,
        np.array(max_iter),
        np.array(threshold),
        {**PARAMS, "gain": 0.5, **options.pop("params", {})},
        **options,
    )


@pytest.mark.parametrize("dtype, rounding", [(np.float64, 1e-7), (np.float32, 1e-6)])
@pytest.mark.parametrize("n_terms, n_direct", [(3, 1.0), (2, 1.0), (3, 0.0)])
def test_each_source_has_the_functions_of_its_region(
    n_terms, n_direct, dtype, rounding, monkeypatch
):
    """The components are the sources, also at the border of two regions, and the residual is
    what the responses to them leave of it. With 0 these come from FFTs."""
    monkeypatch.setattr(subtract_response, "_N_DIRECT_PER_PIXEL", n_direct)
    residual, reads = image(n_terms, dtype), []
    before = residual.copy()
    results, components = clean(residual, n_terms, reads=reads)
    expected = before.astype(float)
    for plane, of_plane in enumerate(components):
        found = {}
        for pixels, terms in of_plane:
            for pixel, values in zip(pixels.tolist(), terms, strict=True):
                pixel = divmod(pixel, SHAPE[1])
                found[pixel] = found.get(pixel, 0.0) + values
                expected[:, plane] -= response(pixel, values)
        sources = {
            pixel: terms[plane][:n_terms]
            for pixel, terms in SOURCES.items()
            if np.any(terms[plane])
        }
        assert found.keys() == sources.keys()
        level = LEVELS[plane]
        for pixel, terms in sources.items():
            assert np.linalg.norm(found[pixel] - terms) < 1.2 * level
        assert np.linalg.norm(residual[:, plane], axis=0).max() <= level
        assert results[plane]["stop_code"] == MODEL_UPDATE_THRESHOLD_PER_CYCLE
        assert results[plane]["n_diverged_windows"] == 0
        n_iter = results[plane]["iterations_performed"]
        assert n_iter == results[plane]["n_point_components"] > len(sources)
    np.testing.assert_allclose(residual, expected, rtol=0, atol=rounding)
    # Nothing is read for the third region, which has no source.
    assert set(reads) == {0, 1, 3, 4}


def test_given_components_are_subtracted():
    """Those of the first plane, at both sides of a border, in the region with one term and in
    the last square, each with the functions of its region. The second plane has none. The
    functions of one region are gone when those of the next one are read."""
    rng = np.random.default_rng(2)
    residual, reads = rng.normal(size=(3, 2, *SHAPE)), []
    regions_xds, read_region = regions(3, reads)
    earlier = []

    def read_one_region(region):
        assert all(functions() is None for functions in earlier)
        functions, factor = read_region(region)
        earlier.append(weakref.ref(functions))
        return functions, factor

    places, terms = [(9, 15), (9, 16), (25, 3), (38, 47)], rng.normal(size=(4, 3))
    expected = residual.copy()
    for place, of_place in zip(places, terms, strict=True):
        expected[:, 0] -= response(place, of_place)
    pixels, kept = np.ravel_multi_index(np.transpose(places), SHAPE), terms.copy()
    subtract_components_by_regions(
        regions_xds,
        read_one_region,
        residual,
        [(pixels, terms), (pixels[:0], terms[:0])],
    )
    np.testing.assert_allclose(residual, expected, rtol=0, atol=1e-6)
    assert reads == [0, 1, 3, 4]
    kept[2, 1:] = 0.0
    np.testing.assert_array_equal(terms, kept)


def test_all_planes_have_one_order_and_one_read():
    """The next region has the largest residual of all planes, each as a part of its level.
    A plane without a residual above its level there does not take part."""
    residual, reads = image(3), []
    # The sizes of the sources in I are 0.83, 0.52, 0.3 and 0.23. Those in Q are 0.037 and
    # 0.06: with a level that is 20 times lower the second one is the first of all.
    _, components = clean(residual, 3, (0.2, 0.01), reads=reads)
    assert reads == [3, 0, 1, 4]
    turns = [[pixels.tolist() for pixels, _ in of_plane] for of_plane in components]
    a, b, c, d = ([np.ravel_multi_index(pixel, SHAPE)] for pixel in SOURCES)
    assert turns == [[c, a, b, d], [c, b]]


@pytest.mark.parametrize("n_threads, n_planes_at_once", [(1, 4), (4, 1), (4, None)])
def test_the_number_of_planes_at_once_does_not_change_a_bit(
    n_threads, n_planes_at_once
):
    runs = []
    for options in (
        {},
        {
            "processing_function_threads": n_threads,
            "n_planes_at_once": n_planes_at_once,
        },
    ):
        residual, reads = image(3, np.float32), []
        # Extended components, too.
        params = {"scales": [0.0, 3.0]}
        found = clean(residual, 3, (0.01, 0.001), reads=reads, params=params, **options)
        runs.append((residual, reads, *found))
    np.testing.assert_equal(*runs)


@pytest.mark.parametrize("is_small, n_prepared", [(False, 2), (True, 4)])
def test_the_planes_share_what_is_prepared_for_a_window(
    is_small, n_prepared, monkeypatch
):
    """The functions of a region are prepared once for the planes of a turn, or for each size
    of their windows. No bit differs from a clean that gets the functions themselves."""
    registered, shapes = DECONVOLVERS["mtmfs"], []

    class Counts(registered):
        @staticmethod
        def prepare_psf(psf, *arguments, **options):
            shapes.append(psf.shape)
            return registered.prepare_psf(psf, *arguments, **options)

    class DoesNotPrepare(registered):
        prepare_psf = staticmethod(DeconvolverTaylorTerms.prepare_psf)

    mask = np.ones((2, *SHAPE), dtype=bool)
    if is_small:  # the two sources of Q and few pixels around them
        mask[1] = False
        mask[1, 8:30, :22] = True
    runs = []
    for deconvolver in (Counts, DoesNotPrepare):
        monkeypatch.setitem(DECONVOLVERS, "mtmfs", deconvolver)
        residual, reads = image(3, np.float32), []
        params = {"scales": [0.0, 3.0]}
        found = clean(residual, 3, (0.2, 0.01), mask=mask, reads=reads, params=params)
        runs.append((residual, *found))
    np.testing.assert_equal(*runs)
    # Four turns of I. Only the two shared with Q prepare their functions.
    assert reads == [3, 0, 1, 4]
    assert len(shapes) == n_prepared


@pytest.mark.parametrize("deconvolver", ["hogbom", "asp"])
def test_one_term_is_an_image(deconvolver):
    """The same bits as the model update of a mosaic with these point spread functions."""
    of_terms = image(1, np.float32)[:, :1]
    of_image, model = of_terms.copy(), np.zeros((1, 1, 1, *SHAPE), np.float32)
    psfs = np.stack([functions_of(region, 1)[0][0] for region in range(5)])
    region_psf_xds = xr.Dataset(
        {
            "POINT_SPREAD_FUNCTION": (
                ("time", "frequency", "region", "l_window", "m_window"),
                psfs[None, None],
            ),
            "SQUARE_PIXELS": (("square", "l_m_limit"), SQUARES),
            "REGION_OF_SQUARE": (("frequency", "square"), REGION_OF_SQUARE[None]),
        }
    )
    mask = np.zeros((1, *SHAPE), dtype=bool)
    mask[0, 4:39, 2:] = True
    (results,), (components,) = clean(
        of_terms, 1, [0.01], [1000], mask, deconvolver=deconvolver
    )
    expected = model_update_by_regions(
        deconvolver,
        region_psf_xds,
        of_image[None],
        model,
        mask[None, None],
        np.full((1, 1, 1), 1000),
        np.full((1, 1, 1), 0.01),
        {**PARAMS, "gain": 0.5},
    )
    assert np.array_equal(of_terms, of_image)
    flux = np.zeros(SHAPE)
    for pixels, terms in components:
        flux.reshape(-1)[pixels] += terms[:, 0]
    np.testing.assert_allclose(flux, model[0, 0, 0], rtol=1e-6)
    assert np.count_nonzero(flux) >= 4
    for name in ("iterations_performed", "stop_code", "n_diverged_windows"):
        assert results[name] == expected[name].item(), name
    # Hogbom gives no such counts. All of its components are points.
    n_components = results["n_point_components"] + results["n_scale_components"]
    assert n_components >= results["iterations_performed"] * (deconvolver == "hogbom")


def test_a_window_is_as_good_as_a_larger_one(monkeypatch):
    """Also if the side lobe of a source is at the other end of the mask, and for extended
    components."""
    registered, sizes = DECONVOLVERS["mtmfs"], []

    class WithLargeWindows(registered):
        @staticmethod
        def window_size(n_pixel, deconvolve_params):
            sizes.append(registered.window_size(n_pixel, deconvolve_params))
            return np.array([120, 125])

    mask = np.zeros((2, *SHAPE), dtype=bool)
    # The first source and one of its side lobes are at the ends of the first box.
    mask[:, 8:18, 9:17] = mask[:, 23:28, 1:6] = True
    found = []
    for deconvolver in (registered, WithLargeWindows):
        monkeypatch.setitem(DECONVOLVERS, "mtmfs", deconvolver)
        residual = image(2)
        for pixel in np.ndindex(5, 5):
            residual[:, 1] += response(np.add(pixel, (10, 10)), [0.02, 0.01])
        results, components = clean(
            residual, 2, (0.03, 0.02), mask=mask, params={"scales": [0.0, 2.0]}
        )
        found.append((residual, results, components))
    (residual, results, components), others = found
    assert np.max(sizes) < 70
    assert results == others[1]
    assert results[1]["n_scale_components"] > 0
    np.testing.assert_allclose(residual, others[0], rtol=0, atol=1e-6)
    for of_plane, of_other in zip(components, others[2], strict=True):
        for (pixels, terms), (other_pixels, other_terms) in zip(
            of_plane, of_other, strict=True
        ):
            assert np.array_equal(pixels, other_pixels)
            np.testing.assert_allclose(terms, other_terms, rtol=0, atol=1e-6)


def test_a_window_has_the_residual_around_its_mask(monkeypatch):
    """Emission across the border of a square, with a mask that ends at the border, and
    extended components, which see what is outside of the mask. All regions have the same
    functions, so a clean of the whole image finds the same components in the square."""
    monkeypatch.setitem(globals(), "REGION_OF_SQUARE", np.zeros(6, dtype=int))
    residual = np.zeros((2, 2, *SHAPE))
    for step in np.ndindex(7, 7):
        residual[:, 0] += response(np.add(step, (7, 12)), [0.05, 0.02])
    mask = np.zeros((2, *SHAPE), dtype=bool)
    mask[0, 5:16, 10:16] = True
    whole, params = residual[:, 0].copy(), {"scales": [0.0, 3.0]}
    results, components = clean(residual, 2, (0.05, 1.0), mask=mask, params=params)
    functions, factor = functions_of(0, 2)
    psf = np.stack([subtract_response.cut_psf(of_one, SHAPE) for of_one in functions])
    expected, *found = clean_orthonormal_terms(
        "mtmfs",
        whole,
        psf.astype(float),
        factor,
        mask[0],
        10000,
        0.05,
        {**PARAMS, "gain": 0.5, **params},
    )
    assert expected["n_scale_components"] > 0
    assert results[0]["n_scale_components"] == expected["n_scale_components"]
    ((pixels, flux),) = components[0]
    is_inside = found[0] % 48 < 16
    np.testing.assert_array_equal(pixels, found[0][is_inside])
    np.testing.assert_allclose(flux, found[1][is_inside], rtol=0, atol=1e-6)


def test_the_iterations_of_a_plane_are_for_all_regions():
    """One iteration of a plane with several regions, and none of the other one."""
    results, components = clean(image(3), 3, max_iter=(1, 0))
    assert [of_plane["iterations_performed"] for of_plane in results] == [1, 0]
    assert [of_plane["stop_code"] for of_plane in results] == [
        MODEL_UPDATE_MAX_ITER_PER_CYCLE,
        MODEL_UPDATE_CONTINUE,
    ]
    ((pixels, _),), of_other = components
    assert pixels.tolist() == [np.ravel_multi_index((9, 15), SHAPE)]
    assert of_other == []


def test_nothing_is_read_for_a_plane_that_needs_no_clean():
    """A residual below the level, and one that is not a number, which ends the update of its
    plane."""
    residual, reads = image(3), []
    residual[2, 1, 30, 30] = np.nan
    before = residual.copy()
    results, components = clean(residual, 3, (2.0, 0.001), reads=reads)
    np.testing.assert_array_equal(residual, before)
    assert reads == [] and components == [[], []]
    no_counts = dict.fromkeys(
        (
            "iterations_performed",
            "n_diverged_windows",
            "n_point_components",
            "n_scale_components",
        ),
        0,
    )
    codes = (MODEL_UPDATE_THRESHOLD_PER_CYCLE, MODEL_UPDATE_CONTINUE)
    assert results == [{**no_counts, "stop_code": code} for code in codes]
