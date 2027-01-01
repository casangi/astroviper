"""A model update of all Taylor terms, for a residual made by hand from known components."""

import numpy as np
import pytest
import toolviper.utils.logger as logger
import xarray as xr
from scipy.signal import fftconvolve

from astroviper.processing_functions.imaging.model_update import deconvolve
from astroviper.processing_functions.imaging.model_update.update_taylor_sky import (
    update_taylor_sky,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    taylor_factor,
)
from astroviper.processing_functions.imaging.residual_update.predict_taylor_sky import (
    make_sky_xds,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import Key
from astroviper.processing_functions.imaging.utils.taylor_planes import plane_zero_cube
from tests.unit.processing_functions.imaging.normalization.test_taylor_normalization import (
    REFERENCE_FREQUENCY,
    _normalization,
    _sums,
)

I, Q, U, V = range(4)
SHAPE = (48, 40)
CELL = 8e-5
# Pixel and, for each Taylor term, the sizes of the components of Stokes I and Q.
SOURCES = (
    ((14, 11), ([1.0, -0.2, 0.05], [0.0, 0.06, -0.03])),
    ((33, 28), ([0.7, 0.3, -0.1], [0.02, -0.01, 0.01])),
    ((15, 27), ([0.2, 0.05, 0.0], [0.0, 0.0, 0.0])),
)


X = np.linspace(-0.35, 0.3, 6)


def functions(n_order):
    """Point spread functions ``[order, l, m]`` of a source at the centre: a lobe that is
    narrower in each of six channels, and a sidelobe."""
    l, m = np.indices(SHAPE) - np.array(SHAPE)[:, None, None] // 2  # noqa: E741
    lobe = np.exp(-(l**2 + m**2) * (1 + X[:, None, None]) ** 2 / 2.0)
    lobe += 0.1 * np.exp(-((l - 7) ** 2 + (m + 4) ** 2) / 2.0)
    return np.einsum("jk,jlm->klm", X[:, None] ** np.arange(n_order), lobe) / 6


def functions_of_a_cross():
    """Point spread functions with 0.9 of the peak at its four neighbours. That is right for
    a source, but a residual with another sign in each pixel only grows."""
    row, column = np.array(SHAPE) // 2
    cross = np.zeros(SHAPE)
    cross[row - 1 : row + 2, column] = cross[row, column - 1 : column + 2] = 0.9
    cross[row, column] = 1.0
    return np.mean(X[:, None] ** np.arange(5), axis=0)[:, None, None] * cross


def convolve(psf, model):
    """The moments ``sum_q psf[t + q] * model[q]`` of components ``[term, l, m]``. The
    functions are 0 beyond their ends."""
    n, (row, column) = len(model), np.array(SHAPE) // 2
    full = [[fftconvolve(model[q], psf[t + q]) for q in range(n)] for t in range(n)]
    return np.sum(full, axis=1)[:, row : row + SHAPE[0], column : column + SHAPE[1]]


def image(n_terms=3, psf=None, sources=SOURCES, dtype=np.float64, cell=CELL):
    """A residual in orthonormal terms, the normalization, and the matrix between these terms
    and the moments of the point spread functions."""
    normalization = _normalization(_sums(), REFERENCE_FREQUENCY, n_terms)
    # The residual has the same point spread functions everywhere.
    fit_weight = normalization.TAYLOR_FIT_WEIGHT
    at_center = fit_weight.sel(l_raster=0, m_raster=0, method="nearest", drop=True)
    normalization["TAYLOR_FIT_WEIGHT"] = at_center.broadcast_like(fit_weight)
    psf = functions(2 * n_terms - 1) if psf is None else psf
    center = psf[:, SHAPE[0] // 2, SHAPE[1] // 2]
    factor = np.linalg.cholesky(
        center[np.add.outer(np.arange(n_terms), np.arange(n_terms))]
    )
    residual = np.zeros((n_terms, 4, *SHAPE))
    for polarization in (I, Q):
        model = np.zeros((n_terms, *SHAPE))
        for pixel, components in sources:
            model[(slice(None), *pixel)] = components[polarization][:n_terms]
        moments = convolve(psf, model)
        residual[:, polarization] = np.einsum(
            "tq,qlm->tlm", np.linalg.inv(factor), moments
        )
    l, m = (-(np.arange(size) - size // 2) * cell for size in SHAPE)  # noqa: E741
    group = {
        "sky": "SKY_RESIDUAL_ORTHONORMAL",
        "point_spread_function": "POINT_SPREAD_FUNCTION",
        "max_sidelobe_point_spread_function": "SIDELOBE",
        "beam_fit_params_point_spread_function": "BEAM",
        "primary_beam": "PRIMARY_BEAM",
    }
    planes = ("polarization", "l", "m")
    img_xds = xr.Dataset(
        {
            group["sky"]: (
                ("time", "taylor_term", *planes),
                residual[None].astype(dtype),
            ),
            group["point_spread_function"]: (
                ("time", "psf_taylor_order", *planes),
                np.repeat(psf[None, :, None], 4, axis=2).astype(dtype),
            ),
            "SIDELOBE": (("time", "polarization"), np.full((1, 4), 0.1)),
            "BEAM": (
                ("time", "polarization", "beam_params_label"),
                np.broadcast_to([2.4 * cell, 2.4 * cell, 0.0], (1, 4, 3)),
            ),
            "PRIMARY_BEAM": (
                ("time", "frequency", *planes),
                np.broadcast_to(
                    np.linspace(0.0, 1.0, SHAPE[0])[:, None], (1, 1, 4, *SHAPE)
                ),
            ),
        },
        coords={
            "time": [0.0],
            "frequency": [REFERENCE_FREQUENCY],
            "taylor_term": np.arange(n_terms),
            "polarization": list("IQUV"),
            "l": l,
            "m": -m,
        },
        attrs={
            "data_groups": {"residual": group},
            "coordinate_system_info": {},
        },
    )
    return img_xds, normalization, factor


def in_regions(psf, factor):
    """The arguments of a model update for six regions that all have the functions of the
    image."""
    n_l, n_m = SHAPE[0] // 3, SHAPE[1] // 2
    squares = [
        (i, i + n_l, j, j + n_m) for i, j in np.ndindex(SHAPE) if i % n_l + j % n_m == 0
    ]
    regions_xds = xr.Dataset(
        {
            "SQUARE_PIXELS": (("square", "l_m_limit"), squares),
            "REGION_OF_SQUARE": (("frequency", "square"), [range(len(squares))]),
        }
    )
    return {"regions_xds": regions_xds, "read_region": lambda region: (psf, factor)}


def limits(threshold, refinement_threshold=None, max_iter=100000, **params):
    """The parameters of a model update, the same limits for all Stokes parameters."""
    planes = np.ones((1, 1, 4))
    return {
        "max_iter": max_iter,
        "primary_beam_limit": 0.05,
        "max_iter_per_cycle_updated": (max_iter * planes).astype(int),
        "threshold_per_cycle": threshold * planes,
        "refinement_threshold_per_cycle": None
        if refinement_threshold is None
        else refinement_threshold * planes,
        **params,
    }


def largest(terms, polarization, where=Ellipsis):
    """The largest size of all terms ``[term, polarization, l, m]`` in one plane."""
    return np.sqrt((terms[:, polarization] ** 2).sum(axis=0))[where].max()


@pytest.mark.parametrize("dtype, rounding", [(np.float64, 1e-12), (np.float32, 1e-6)])
@pytest.mark.parametrize(
    "deconvolver, n_terms, with_regions",
    [
        ("mtmfs", 3, False),
        ("mtmfs", 3, True),
        ("mtmfs", 1, False),
        ("hogbom", 1, False),
        ("hogbom", 1, True),
    ],
)
def test_components_of_a_model_update(
    deconvolver, n_terms, with_regions, dtype, rounding
):
    """What the clean takes out of the residual is the response to what it adds to the model.
    With one set of point spread functions it finds the components, wherever they are, in the
    whole image and in regions."""
    img_xds, normalization, factor = image(n_terms, dtype=dtype)
    before = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0].copy()
    level, regions = 1e-5, {}
    if with_regions:
        # At the edge of a window the lobe of a source beside it is cut. That needs components
        # that only a higher level avoids.
        level, regions = 0.004, in_regions(functions(2 * n_terms - 1), factor)
    sky_xds, imaging_dict, timing = update_taylor_sky(
        img_xds, None, normalization, deconvolver, limits(level), **regions
    )
    after = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0]
    assert after.dtype == dtype
    pixels = [pixel for pixel, _ in SOURCES]
    where = list(zip(sky_xds.L_INDEX.values, sky_xds.M_INDEX.values, strict=True))
    assert where == sorted(pixels)

    step = sky_xds.ORTHONORMAL_STEP.values
    for polarization in range(4):
        model = np.zeros((n_terms, *SHAPE))
        for pixel, terms in zip(where, step[:, :, polarization], strict=True):
            model[(slice(None), *pixel)] = np.linalg.solve(factor.T, terms)
        response = np.linalg.solve(
            factor, convolve(functions(2 * n_terms - 1), model).reshape(n_terms, -1)
        )
        np.testing.assert_allclose(
            after[:, polarization] + response.reshape(n_terms, *SHAPE),
            before[:, polarization],
            atol=rounding,
        )
    components = {pixel: np.array(terms)[:, :n_terms] for pixel, terms in SOURCES}
    expected = np.einsum("poq,qt->pto", [components[pixel] for pixel in where], factor)
    np.testing.assert_allclose(step[:, :, [I, Q]], expected, atol=3 * level)
    assert not step[:, :, [U, V]].any()
    assert sky_xds.PREVIOUS_SKY.shape == step.shape
    assert not sky_xds.PREVIOUS_SKY.values.any()

    # The sky has the terms that belong to the weights and the beam at each place.
    axes = img_xds.l.values[sky_xds.L_INDEX], img_xds.m.values[sky_xds.M_INDEX]
    at_pixels, _ = taylor_factor(normalization, *axes)
    primary_beam = np.linspace(0.0, 1.0, SHAPE[0])[sky_xds.L_INDEX.values]
    np.testing.assert_allclose(
        np.einsum("p,pqt,pqo->pto", primary_beam, at_pixels, sky_xds.SKY.values),
        step,
        atol=1e-12,
    )

    assert set(timing) == {"T_deconvolve", "T_model_update_cycle"}
    record = imaging_dict[Key(0, Q, 0)]
    assert record["stokes"] == "Q"
    assert record["n_component_pixels"] == [np.count_nonzero(expected[:, :, Q].any(1))]
    assert record["start_peakres"] == [pytest.approx(largest(before, Q), rel=1e-6)]
    assert record["peakres"] == [pytest.approx(largest(after, Q), rel=1e-6)]
    np.testing.assert_allclose(
        record["peakres_taylor_terms"][0], abs(after[:, Q]).max(axis=(1, 2)), rtol=1e-6
    )
    flux = sky_xds.SKY.values[:, :, Q]
    np.testing.assert_allclose(record["model_flux"][0], flux.sum(axis=0))
    np.testing.assert_allclose(
        record["model_flux_positive"][0], np.maximum(flux, 0).sum(axis=0)
    )
    np.testing.assert_allclose(
        record["model_flux_negative"][0], np.minimum(flux, 0).sum(axis=0)
    )
    assert not np.any(record["start_model_flux"][0])
    assert record["n_point_components"] == record["iter_done"]
    assert ("n_diverged_windows" in record) == with_regions
    assert imaging_dict[Key(0, V, 0)]["n_component_pixels"] == [0]


def test_two_levels_and_the_model_of_before():
    """New places down to 0.5 of the peak, known ones down to 0.05. The faintest source gets
    its component in the second model update, which knows the places of the first."""
    img_xds, normalization, _ = image()
    terms = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0]
    peak = largest(terms, I)
    first_xds, imaging_dict, _ = update_taylor_sky(
        img_xds, None, normalization, "mtmfs", limits(0.5 * peak, 0.05 * peak)
    )
    bright, faint = [pixel for pixel, _ in SOURCES[:2]], SOURCES[2][0]
    known = np.zeros(SHAPE, dtype=bool)
    known[tuple(np.transpose(bright))] = True
    np.testing.assert_array_equal(first_xds.L_INDEX, [pixel[0] for pixel in bright])
    assert largest(terms, I, known) <= 0.05 * peak < largest(terms, I, faint)
    record = imaging_dict[Key(0, I, 0)]
    assert record["threshold_per_cycle"] == [0.5 * peak]
    assert record["refinement_threshold_per_cycle"] == [0.05 * peak]
    assert record["model_update_stop_code"] == [2]

    kept = first_xds.copy(deep=True)
    peak = largest(terms, I)
    second_xds, imaging_dict, _ = update_taylor_sky(
        img_xds, first_xds, normalization, "mtmfs", limits(0.5 * peak, 0.05 * peak)
    )
    assert first_xds.identical(kept)
    pixels = np.transpose([second_xds.L_INDEX, second_xds.M_INDEX]).tolist()
    assert pixels == sorted(list(pixel) for pixel in (*bright, faint))
    assert largest(terms, I, known) <= 0.05 * peak
    # The model of before is still there, in the pixels of the new one.
    is_old = [tuple(pixel) in bright for pixel in pixels]
    previous = second_xds.PREVIOUS_SKY.values
    np.testing.assert_array_equal(previous[is_old], first_xds.SKY.values)
    assert not previous[np.logical_not(is_old)].any()
    axes = img_xds.l.values[second_xds.L_INDEX], img_xds.m.values[second_xds.M_INDEX]
    factor, _ = taylor_factor(normalization, *axes)
    added = np.linalg.solve(
        np.swapaxes(factor, 1, 2), second_xds.ORTHONORMAL_STEP.values
    )
    added /= np.linspace(0.0, 1.0, SHAPE[0])[second_xds.L_INDEX.values, None, None]
    np.testing.assert_allclose(second_xds.SKY.values, previous + added, atol=1e-14)
    record = imaging_dict[Key(0, I, 0)]
    np.testing.assert_allclose(
        record["start_model_flux"][0], first_xds.SKY.values[:, :, I].sum(axis=0)
    )
    assert record["n_component_pixels"] == [3]


@pytest.mark.parametrize("with_regions", [False, True])
def test_components_beside_a_source_go_to_its_pixel(with_regions):
    """The sky model has three quarters of a source at two pixels beside it, in other regions.
    In I all of the flux goes to the right pixel, which then is a known source, and the
    residual changes by the response to it. No search follows. Q has no iterations left, and
    nothing changes. Nor does anything with one level."""
    source, beside = (15, 19), {(16, 20): 0.4, (15, 20): 0.35}
    of_source = np.array([[1.0, -0.2, 0.05], [0.0, 0.06, -0.03]])
    sources = [(source, of_source)]
    sources += [(pixel, -part * of_source) for pixel, part in beside.items()]
    img_xds, normalization, factor = image(sources=sources)
    before = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0].copy()
    # The components in the terms of the sky at their pixels.
    l_index, m_index = np.transpose(list(beside))
    at_pixels, _ = taylor_factor(
        normalization, img_xds.l.values[l_index], img_xds.m.values[m_index]
    )
    sky = np.zeros((2, 3, 4))
    for number, part in enumerate(beside.values()):
        terms = part * of_source @ factor
        sky[number][:, [I, Q]] = np.linalg.solve(at_pixels[number].T, terms.T)
    sky /= np.linspace(0.0, 1.0, SHAPE[0])[l_index, None, None]
    order = np.argsort(l_index)
    old_xds = make_sky_xds(img_xds, l_index[order], m_index[order], sky[order])
    regions = in_regions(functions(5), factor) if with_regions else {}
    params = limits(9.0, 1e-4)
    params["max_iter_per_cycle_updated"][0, 0, Q] = 0
    sky_xds, imaging_dict, _ = update_taylor_sky(
        img_xds, old_xds, normalization, "mtmfs", params, **regions
    )
    where = list(zip(sky_xds.L_INDEX.values, sky_xds.M_INDEX.values, strict=True))
    assert where == sorted([source, *beside])
    is_source = np.array([pixel == source for pixel in where])
    assert not sky_xds.SKY.values[~is_source, :, I].any()
    np.testing.assert_array_equal(
        sky_xds.SKY.values[~is_source][:, :, Q], old_xds.SKY.values[:, :, Q]
    )
    assert not sky_xds.SKY.values[is_source, :, Q].any()
    step = sky_xds.ORTHONORMAL_STEP.values
    np.testing.assert_allclose(
        step[is_source, :, I], of_source[None, I] @ factor, atol=3e-4
    )
    model = np.zeros((3, *SHAPE))
    for pixel, terms in zip(where, step[:, :, I], strict=True):
        model[(slice(None), *pixel)] = np.linalg.solve(factor.T, terms)
    response = np.linalg.solve(factor, convolve(functions(5), model).reshape(3, -1))
    after = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0]
    np.testing.assert_allclose(
        after[:, I] + response.reshape(3, *SHAPE), before[:, I], atol=1e-12
    )
    np.testing.assert_array_equal(after[:, Q], before[:, Q])
    # Those that moved are no iterations.
    for pol, n_pixel, n_moved in ((I, 1, 3), (Q, 2, 0)):
        record = imaging_dict[Key(0, pol, 0)]
        assert record["n_component_pixels"] == [n_pixel]
        assert record["n_point_components"] == [record["iter_done"][0] + n_moved]

    img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0] = before
    same_xds, _, _ = update_taylor_sky(
        img_xds, old_xds, normalization, "mtmfs", limits(9.0), **regions
    )
    np.testing.assert_array_equal(same_xds.SKY, old_xds.SKY)


def test_an_empty_pixel_leaves_the_sky_model():
    """A component that a model update has moved leaves one. The other pixel has flux in Q."""
    img_xds, normalization, _ = image()
    sky = np.zeros((2, 3, 4))
    sky[1, 2, Q] = 0.1
    old_xds = make_sky_xds(img_xds, np.array([5, 14]), np.array([7, 11]), sky)
    sky_xds, _, _ = update_taylor_sky(
        img_xds, old_xds, normalization, "mtmfs", limits(9.0)
    )
    np.testing.assert_array_equal(sky_xds.SKY, sky[1:])
    assert (sky_xds.L_INDEX.item(), sky_xds.M_INDEX.item()) == (14, 11)


def test_extended_emission_has_one_level():
    """A source three times as wide as the beam. The lower level would put the flux of all its
    pixels into those that have a component."""
    l, m = np.indices(SHAPE)
    size = np.exp(-((l - 27.3) ** 2 / 24.0 + (m - 18.4) ** 2 / 18.0))
    sources = tuple(
        (tuple(pixel), (size[tuple(pixel)] * np.array([1.0, -0.2, 0.05]), np.zeros(3)))
        for pixel in np.argwhere(size > 1e-3)
    )
    found = []
    for refinement in (None, 0.05):
        img_xds, normalization, _ = image(sources=sources)
        peak = largest(img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0], I)
        levels = 0.5 * peak, refinement and refinement * peak
        sky_xds, record, _ = update_taylor_sky(
            img_xds, None, normalization, "mtmfs", limits(*levels)
        )
        assert record[Key(0, I, 0)]["n_component_pixels"][0] > 10
        found.append(sky_xds)
    xr.testing.assert_allclose(*found, rtol=1e-9)


def test_a_faint_source_beside_two_strong_ones():
    """The sidelobes, up to a quarter of the peak, move the peak of the faintest of three
    sources. One search down to half of the largest residual finds it while the strong ones
    are still there, and its component is beside its place."""
    rng = np.random.default_rng(0)
    angle, radius = rng.uniform(0.0, 2 * np.pi, 30), rng.uniform(0.3, 1.0, 30)
    u, v = 0.075 * radius * np.cos(angle), 0.13 * radius * np.sin(angle)
    l, m = np.indices(SHAPE) - np.array(SHAPE)[:, None, None] // 2  # noqa: E741
    phase = 2 * np.pi * (np.multiply.outer(u, l) + np.multiply.outer(v, m))
    channels = [np.cos((1 + x) * phase).mean(axis=0) for x in X]
    psf = np.einsum("jk,jlm->klm", X[:, None] ** np.arange(5), channels) / 6
    pixels = (35, 16), (40, 32), (14, 19)
    sources = tuple(
        (pixel, (flux * np.array([1.0, -0.2, 0.05]), np.zeros(3)))
        for pixel, flux in zip(pixels, (1.0, 0.8, 0.62), strict=True)
    )
    img_xds, normalization, _ = image(psf=psf, sources=sources)
    beam = np.array([9.6 * CELL, 6.5 * CELL, np.pi / 2])
    img_xds["BEAM"] = img_xds.BEAM.copy(data=np.tile(beam, (1, 4, 1)))
    residual = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0]
    peak = largest(residual, I)
    sky_xds, _, _ = update_taylor_sky(
        img_xds, None, normalization, "mtmfs", limits(0.5 * peak, 0.1 * peak)
    )
    found = zip(sky_xds.L_INDEX.values, sky_xds.M_INDEX.values, strict=True)
    assert sorted(found) == sorted(pixels)
    assert largest(residual, I) < 0.1 * peak


@pytest.mark.parametrize("polarization, n_iter", [(I, 14), (Q, 0)])
def test_the_known_sources_are_those_of_the_stokes_parameter(polarization, n_iter):
    """A source of I between the two levels, at a pixel with a component of I or of Q."""
    img_xds, normalization, _ = image(sources=SOURCES[2:])
    known = np.zeros((1, 3, 4))
    known[0, 0, polarization] = 1.0
    known_xds = make_sky_xds(img_xds, *np.array([SOURCES[2][0]]).T, known)
    _, imaging_dict, _ = update_taylor_sky(
        img_xds, known_xds, normalization, "mtmfs", limits(0.5, 0.05)
    )
    assert imaging_dict[Key(0, I, 0)]["iter_done"] == [n_iter]


@pytest.mark.parametrize("offset, n_iter", [(0.36, 14), (0.44, 0)])
def test_the_flux_of_a_known_source_tells_its_place(offset, n_iter):
    """A source beside the centre of the pixel of its component leaves a slope there, in
    proportion to its flux in the terms of the residual. The lower level is for sources up to
    0.4 pixels from the centre only."""
    pixel = l_index, m_index = SOURCES[2][0]
    img_xds, normalization, _ = image(sources=SOURCES[2:])
    residual = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0, :, I]
    known = np.zeros((1, 3, 4))
    known[0, :, I] = [2.0, 0.7, -0.4]
    known_xds = make_sky_xds(img_xds, *np.array([pixel]).T, known)
    factor, _ = taylor_factor(
        normalization, img_xds.l.values[[l_index]], img_xds.m.values[[m_index]]
    )
    primary_beam = l_index / (SHAPE[0] - 1)
    flux = residual[(slice(None), *pixel)] + primary_beam * known[0, :, I] @ factor[0]
    # The beam is a Gaussian of 2.4 pixels.
    curvature = 8 * np.log(2) / 2.4**2
    slope = offset * curvature * np.exp(-curvature / 2) * flux
    residual[:, l_index + 1, m_index] += slope
    residual[:, l_index - 1, m_index] -= slope
    _, imaging_dict, _ = update_taylor_sky(
        img_xds, known_xds, normalization, "mtmfs", limits(0.5, 0.05)
    )
    assert imaging_dict[Key(0, I, 0)]["iter_done"] == [n_iter]


def test_the_known_sources_leave_iterations_for_the_search():
    """They get half of those that are left, and need 14."""
    img_xds, normalization, _ = image(sources=SOURCES[1:])
    known = np.zeros((1, 3, 4))
    known[0, 0, I] = 1.0
    known_xds = make_sky_xds(img_xds, *np.array([SOURCES[2][0]]).T, known)
    sky_xds, imaging_dict, _ = update_taylor_sky(
        img_xds, known_xds, normalization, "mtmfs", limits(0.5, 0.05, max_iter=11)
    )
    assert imaging_dict[Key(0, I, 0)]["iter_done"] == [11]
    assert imaging_dict[Key(0, I, 0)]["model_update_stop_code"] == [1]
    pixels = zip(sky_xds.L_INDEX.values, sky_xds.M_INDEX.values, strict=True)
    assert set(pixels) == {pixel for pixel, _ in SOURCES[1:]}


def test_iterations_of_both_levels():
    """``max_iter_per_cycle_updated`` counts both levels, and 0 leaves a plane as it is."""
    img_xds, normalization, _ = image()
    before = img_xds.SKY_RESIDUAL_ORTHONORMAL.values.copy()
    params = limits(0.5, 0.05, record_iteration_history=True)
    params["max_iter_per_cycle_updated"][0, 0] = [11, 0, 100, 100]
    sky_xds, imaging_dict, _ = update_taylor_sky(
        img_xds, None, normalization, "mtmfs", params
    )
    record = imaging_dict[Key(0, I, 0)]
    assert record["iter_done"] == [11]
    assert record["model_update_stop_code"] == [1]
    for name in ("iteration_peak_residual", "iteration_model_flux"):
        assert len(record[name][0]) == 11
    record = imaging_dict[Key(0, Q, 0)]
    assert record["iter_done"] == [0]
    assert record["model_update_stop_code"] == [0]
    after = img_xds.SKY_RESIDUAL_ORTHONORMAL.values
    np.testing.assert_array_equal(after[:, :, Q:], before[:, :, Q:])
    assert not sky_xds.SKY.values[:, :, Q:].any()


def test_one_term_takes_the_steps_of_an_image_cube(monkeypatch):
    """Two known sources and two new ones. Q has a value that is not a number, U too few
    iterations, and V nothing above the level of the search."""
    flux = {(33, 28): 0.7, (15, 27): 0.2, (14, 11): 1.0, (38, 9): 0.6}
    known = np.transpose(list(flux)[:2])
    sources = [(pixel, ([size], [size])) for pixel, size in flux.items()]
    img_xds, normalization, _ = image(1, sources=sources)
    residual = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0, 0]
    residual[U], residual[V] = residual[I], 0.4 * residual[I]
    residual[Q, 30, 5] = np.nan
    known_xds = make_sky_xds(img_xds, *known, np.ones((2, 1, 4)))
    params = limits(0.5, 0.05)
    params["max_iter_per_cycle_updated"][0, 0, U] = 11

    roles = tuple(img_xds.attrs["data_groups"]["residual"])
    cube_xds = plane_zero_cube(img_xds, {"residual": roles}).copy(deep=True)
    beam = cube_xds.PRIMARY_BEAM
    cube_xds["MASK"] = beam.dims, np.ascontiguousarray(beam.values >= 0.05)
    cube_xds["SKY_MODEL"] = xr.zeros_like(cube_xds.SKY_RESIDUAL_ORTHONORMAL)
    cube_xds.SKY_MODEL.values[(..., *known)] = beam.values[(..., *known)]
    cube_xds.attrs["data_groups"]["residual"]["mask"] = "MASK"
    cube_xds.attrs["data_groups"]["model"] = {"sky": "SKY_MODEL"}

    steps, hogbom_clean = [], deconvolve.hogbom_clean

    def note_the_steps(**call):
        """An image cube hands over its four planes together, a continuum image one after
        the other in each step."""
        results = hogbom_clean(**call)
        n_iter = results["iterations_performed"]
        max_iter, level = (
            np.broadcast_to(call["deconvolve_params"][name], n_iter.shape)
            for name in ("max_iter_per_cycle_updated", "threshold_per_cycle")
        )
        for plane in map(tuple, np.argwhere(n_iter)):
            places = np.flatnonzero(call["mask_cube"][plane]).tolist()
            limits_of_step = max_iter[plane], round(level[plane], 12)
            steps.append((plane[-1], (places, *limits_of_step, n_iter[plane])))
        return results

    monkeypatch.setattr(deconvolve, "hogbom_clean", note_the_steps)
    expected = deconvolve.deconvolve(cube_xds, "hogbom", params)
    of_cube = steps.copy()
    planes = sorted(polarization for polarization, _ in of_cube)
    assert planes == 5 * [I] + 3 * [U] + [V]
    steps.clear()
    _, found, _ = update_taylor_sky(img_xds, known_xds, normalization, "hogbom", params)
    assert [step for _, step in steps] == [step for _, step in of_cube]
    for record, code in zip(found.values(), (2, 0, 1, 2), strict=True):
        assert record["model_update_stop_code"] == [code]
    for name in ("model_update_stop_code", "iter_done"):
        of_planes = [record[name] for record in expected.values()]
        assert [record[name] for record in found.values()] == of_planes
    np.testing.assert_allclose(
        residual, cube_xds.SKY_RESIDUAL_ORTHONORMAL.values[0, 0], atol=1e-12
    )


def test_the_limit_is_a_value_of_the_primary_beam():
    """Its best place is outside of the image, and its largest value here is 0.8. A source is
    not cleaned where it is below the limit. The flux in the record does not have a component
    of before that is there."""
    img_xds, normalization, _ = image(sources=SOURCES[:2])
    img_xds["PRIMARY_BEAM"] = 0.8 * img_xds.PRIMARY_BEAM
    far, bright = (pixel for pixel, _ in SOURCES[:2])
    in_image = np.linspace(0.0, 0.8, SHAPE[0])
    limit = 0.29
    assert 0.8 * limit < in_image[far[0]] < limit
    before = np.array([[[2.0, 1.0, 0.0, 0.0]] * 3])
    sky_xds, imaging_dict, _ = update_taylor_sky(
        img_xds,
        make_sky_xds(img_xds, *np.array([far]).T, before),
        normalization,
        "mtmfs",
        limits(0.15, primary_beam_limit=limit),
    )
    pixels = np.transpose([sky_xds.L_INDEX, sky_xds.M_INDEX]).tolist()
    assert pixels == [list(far), list(bright)]
    np.testing.assert_array_equal(sky_xds.SKY[0], before[0])
    record = imaging_dict[Key(0, I, 0)]
    assert record["masksum"] == [np.count_nonzero(in_image >= limit) * SHAPE[1]]
    assert not np.any(record["start_model_flux"][0])
    np.testing.assert_allclose(
        record["model_flux"][0], sky_xds.SKY.values[1:, :, I].sum(axis=0)
    )


def test_nothing_to_clean():
    img_xds, normalization, _ = image()
    before = img_xds.SKY_RESIDUAL_ORTHONORMAL.values.copy()
    sky_xds, imaging_dict, _ = update_taylor_sky(
        img_xds, None, normalization, "mtmfs", limits(10.0, 1.0)
    )
    assert dict(sky_xds.sizes) == {
        "pixel": 0,
        "taylor_term": 3,
        "polarization": 4,
        "l": SHAPE[0],
        "m": SHAPE[1],
    }
    np.testing.assert_array_equal(img_xds.SKY_RESIDUAL_ORTHONORMAL.values, before)
    record = imaging_dict[Key(0, I, 0)]
    assert record["iter_done"] == [0]
    assert record["model_update_stop_code"] == [2]
    np.testing.assert_array_equal(record["model_flux"][0], np.zeros(3))


@pytest.mark.parametrize("with_regions", [False, True])
@pytest.mark.parametrize("n_sources", [1, 0])
def test_a_clean_that_diverges(monkeypatch, n_sources, with_regions):
    """The model keeps the components up to the smallest residual, and a warning names the
    plane. In regions it diverges in those with a part of the noise."""
    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)
    img_xds, normalization, factor = image(
        psf=functions_of_a_cross(), sources=SOURCES[:n_sources]
    )
    residual = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0]
    row = SHAPE[0] // 2
    rng = np.random.default_rng(4)
    noise = rng.uniform(0.1, 0.12, SHAPE) * (-1.0) ** np.indices(SHAPE).sum(axis=0)
    residual[0, I, row:] = noise[row:]
    regions = in_regions(functions_of_a_cross(), factor) if with_regions else {}
    sky_xds, imaging_dict, _ = update_taylor_sky(
        img_xds, None, normalization, "mtmfs", limits(0.01, 0.001), **regions
    )
    assert imaging_dict[Key(0, I, 0)]["model_update_stop_code"] == [4]
    assert imaging_dict[Key(0, U, 0)]["model_update_stop_code"] == [2]
    in_windows = ""
    if with_regions:
        (n_windows,) = imaging_dict[Key(0, I, 0)]["n_diverged_windows"]
        assert n_windows >= 4
        in_windows = f" ({n_windows} windows)"
    assert len(messages) == 1 and f"diverged in Stokes I{in_windows}." in messages[0]
    np.testing.assert_allclose(residual[0, I, row:], noise[row:], atol=1e-12)
    pixels = np.transpose([sky_xds.L_INDEX, sky_xds.M_INDEX]).tolist()
    assert pixels == [list(pixel) for pixel, _ in SOURCES[:n_sources]]
    for (_, (components, _)), step in zip(
        SOURCES, sky_xds.ORTHONORMAL_STEP.values[:, :, I], strict=False
    ):
        np.testing.assert_allclose(step, components @ factor, atol=0.001)


@pytest.mark.parametrize("n_new", [1, 0])
@pytest.mark.parametrize("keeps_components", [True, False])
def test_a_step_at_the_known_sources_that_diverges_ends_only_itself(
    monkeypatch, keeps_components, n_new
):
    """25 components side by side. If one of them has a residual, what takes it away is more at
    the others, and their RMS falls first and then grows. If each has a residual with another
    sign than its neighbours, the RMS grows from the first iteration on, and the step keeps
    nothing. The search after it still finds a new source."""
    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)
    if keeps_components:
        psf, others, middle = None, -0.02, 0.45
    else:
        psf, middle = functions_of_a_cross(), 0.31
        others = 0.3 * (-1.0) ** np.indices((5, 5)).sum(axis=0)
    img_xds, normalization, _ = image(psf=psf, sources=SOURCES[:n_new])
    box = np.argwhere(np.ones((5, 5))) + (30, 20)
    residual = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0]
    residual[0, I, 30:35, 20:25] = others
    residual[0, I, 32, 22] = middle
    known_xds = make_sky_xds(img_xds, *box.T, np.ones((25, 3, 4)))
    params = limits(0.5, 0.1, record_iteration_history=True)
    sky_xds, imaging_dict, _ = update_taylor_sky(
        img_xds, known_xds, normalization, "mtmfs", params
    )
    found = set(zip(sky_xds.L_INDEX.values, sky_xds.M_INDEX.values, strict=True))
    assert found == {*map(tuple, box), *(pixel for pixel, _ in SOURCES[:n_new])}
    assert largest(residual, I) < 0.5
    record = imaging_dict[Key(0, I, 0)]
    assert record["model_update_stop_code"] == [2]
    assert (record["iter_done"][0] > 0) == (keeps_components or n_new > 0)
    assert len(record["iteration_peak_residual"][0]) == record["iter_done"][0]
    assert not messages


def test_only_stokes_i_has_no_negative_sources():
    """Asp: a wide negative source of Q gets the components of a positive one with the other
    sign. In I the components that have the shape of the residual are positive only."""
    img_xds, normalization, _ = image(1, cell=0.5 * CELL)
    l, m = np.indices(SHAPE)
    wide = np.exp(-((l - 24) ** 2 + (m - 20) ** 2) / 32.0)
    emission = convolve(functions(1), 0.05 * wide[None])[0]
    residual = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0, 0]
    for polarization, sign in ((I, -1), (Q, -1), (U, 1)):
        residual[polarization] = sign * emission
    sky_xds, _, _ = update_taylor_sky(
        img_xds,
        None,
        normalization,
        "asp",
        limits(0.05 * emission.max(), max_iter=40, gain=0.3),
    )
    step = sky_xds.ORTHONORMAL_STEP.values[:, 0]
    np.testing.assert_allclose(step[:, Q], -step[:, U], rtol=1e-9)
    assert abs(step[:, I] - step[:, Q]).max() > 0.01 * abs(step[:, Q]).max()


def test_an_image_of_two_times_is_refused():
    img_xds, normalization, _ = image(1)
    two_times = xr.concat([img_xds, img_xds.assign_coords(time=[1.0])], "time")
    with pytest.raises(ValueError, match="must have one time, got 2"):
        update_taylor_sky(two_times, None, normalization, "mtmfs", limits(0.5))


def test_more_terms_than_the_band_determines():
    """One channel has the same function in all orders, up to a factor."""
    psf = functions(1) * (0.1 ** np.arange(5))[:, None, None]
    img_xds, normalization, _ = image()
    img_xds.POINT_SPREAD_FUNCTION.values[0] = psf[:, None]
    with pytest.raises(ValueError, match="do not determine 3 Taylor terms"):
        update_taylor_sky(img_xds, None, normalization, "mtmfs", limits(0.5))


def test_a_wide_component_at_the_end_of_the_beams():
    """The part of it where nothing is seen has no flux in the sky."""
    components = (([1.0, 0.0, 0.0], [0.0, 0.0, 0.0]),)
    img_xds, normalization, _ = image(sources=(((4, 20), components[0]),))
    img_xds.PRIMARY_BEAM.load().data = np.array(img_xds.PRIMARY_BEAM.values)
    img_xds.PRIMARY_BEAM.values[..., :3, :] = 0.0
    sky_xds, _, _ = update_taylor_sky(
        img_xds, None, normalization, "mtmfs", limits(0.3, scales=[0, 5])
    )
    assert np.isfinite(sky_xds.SKY.values).all()
    is_seen = sky_xds.L_INDEX.values >= 3
    assert is_seen.any()
    assert not sky_xds.SKY.values[~is_seen].any()
