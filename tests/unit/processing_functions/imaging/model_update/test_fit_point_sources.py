"""The fit of point sources to residual images that are known at every place: the primary beam
and the point spread function are formulas, so the splines of the fit take no part in the
expected values. The pole is inside of the image. The last tests run the imaging cycles of
the exact interferometer."""

import numpy as np
import pytest
import xarray as xr
from scipy.ndimage import gaussian_filter

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    sin_project,
)
from astroviper.processing_functions.image_analysis.image_values_at import (
    pixels_of_place,
)
from astroviper.processing_functions.imaging.model_update import (
    fit_point_sources as module,
)
from astroviper.processing_functions.imaging.model_update.deconvolve import (
    deconvolve,
)
from astroviper.processing_functions.imaging.model_update.fit_point_sources import (
    fit_point_sources,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    make_point_source_list,
    point_sources_of_channel,
    set_point_sources_of_channel,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging import exact_small_mosaic as mosaic

DIMS = ("time", "frequency", "polarization", "l", "m")
CENTER = (1.0, np.pi / 2 - 1.6 * field.ARCMIN)
X, Y = np.indices(field.IMAGE_SIZE)
# Widths along the major and the minor axis (pixels) and the angle from m to l (rad).
BEAM = (5.6, 4.4, 0.5)
LEVEL = 2e-3


def _primary_beam(x, y):
    """At a place in pixels: 0.95 near the middle and 0.27 in the last corner."""
    return 0.95 - 4e-4 * ((x - 22) ** 2 + (y - 30) ** 2)


def _clean_beam(x, y, beam=BEAM):
    """At a distance in pixels. ``l`` falls with ``x``."""
    major, minor, angle = beam
    along = (-x * np.sin(angle) + y * np.cos(angle)) / major
    across = (-x * np.cos(angle) - y * np.sin(angle)) / minor
    return np.exp(-4.0 * np.log(2.0) * (along**2 + across**2))


def _psf(x, y, sidelobe=0.1, beam=BEAM):
    """A clean beam and a wave with ``sidelobe`` of the peak, which ends with the image."""
    wave = np.cos(2 * np.pi * (0.12 * x + 0.06 * y)) * np.exp(-(x**2 + y**2) / 60.5)
    return (1.0 - sidelobe) * _clean_beam(x, y, beam) + sidelobe * wave


def _behind_the_beam(place, flux):
    """What the image has of the I, Q, U and V of a source: Q and U relative to north at the
    place become relative to the axis m."""
    i, q, u, v = flux
    linear = (q + 1j * u) * np.exp(-2j * field.angle_of_axis_m_at(CENTER, place))
    return np.array([i, linear.real, linear.imag, v]) * _primary_beam(*place)


def _planes(sources, psf=_psf):
    """The residual image of sources ``(place, (I, Q, U, V))`` of the sky."""
    planes = np.zeros((4, *field.IMAGE_SIZE))
    for (x, y), flux in sources:
        planes += np.multiply.outer(_behind_the_beam((x, y), flux), psf(X - x, Y - y))
    return planes


def _image(residual, listed=(), length=20):
    """An image of one channel with an empty sky model and a list of sources."""
    img_xds = field.empty_image(list("IQUV"), CENTER)
    img_xds["SKY_RESIDUAL"] = (DIMS, residual[None, None].copy())
    img_xds.SKY_RESIDUAL.attrs["sky_convention"] = "flat_noise"
    primary_beam = np.broadcast_to(_primary_beam(X, Y), (1, 1, 4, *X.shape))
    img_xds["PRIMARY_BEAM"] = (DIMS, primary_beam.copy())
    beam = np.array([BEAM[0] * field.CELL, BEAM[1] * field.CELL, BEAM[2]])
    img_xds["BEAM_FIT"] = ((*DIMS[:3], "beam"), np.tile(beam, (1, 1, 4, 1)))
    img_xds.attrs["data_groups"] = {
        "residual": {
            "sky": "SKY_RESIDUAL",
            "primary_beam": "PRIMARY_BEAM",
            "beam_fit_params_point_spread_function": "BEAM_FIT",
        }
    }
    make_point_source_list(img_xds, length)
    set_point_sources_of_channel(img_xds, (0, 0), _list_of(listed))
    return img_xds


def _list_of(sources):
    flux = np.array([flux for _, flux in sources], dtype=float).reshape(-1, 4)
    ra_dec = [field.source_ra_dec(CENTER, place) for place, _ in sources]
    return PointSources(flux, np.array(ra_dec, dtype=float).reshape(-1, 2))


def _fit(
    img_xds, *, psf=_psf, is_active=(True,) * 4, mask=None, n_thread=1, **parameters
):
    """The answer of the fit without its two axes of time and frequency."""
    center = np.array(field.IMAGE_SIZE) // 2
    n_plane = img_xds.sizes["polarization"]
    found = fit_point_sources(
        img_xds,
        img_xds.SKY_RESIDUAL.values,
        psf(X - center[0], Y - center[1])[None, None, None],
        None if mask is None else np.broadcast_to(mask, img_xds.SKY_RESIDUAL.shape),
        np.full((1, 1, n_plane), LEVEL),
        np.array([[is_active[:n_plane]]]),
        {
            "max_point_sources": img_xds.sizes["point_source"],
            "threshold": 1e-6,
            **parameters,
        },
        n_thread,
    )
    return {name: values[0, 0] for name, values in found.items()}


def _listed(img_xds):
    """The sources ``(place, flux)`` in the list, the brightest first."""
    found = point_sources_of_channel(img_xds, (0, 0))
    lm = sin_project(np.array(CENTER), found.ra_dec)
    places = lm / [-field.CELL, field.CELL] + np.array(field.IMAGE_SIZE) // 2
    return list(zip(places, found.flux, strict=True))


def _assert_listed(img_xds, sources, of_flux=1e-4, of_place=1e-3):
    """The list has these sources, the brightest first, with errors of the flux in Jy and of
    the place in pixels that are not larger."""
    brightness = [np.abs(flux).max() for _, flux in sources]
    order = np.argsort(-np.array(brightness), kind="stable")
    found = _listed(img_xds)
    assert len(found) == len(sources)
    for number, tolerance in enumerate((of_place, of_flux)):
        np.testing.assert_allclose(
            [source[number] for source in found],
            [sources[i][number] for i in order],
            rtol=0,
            atol=tolerance,
        )


KNOWN = [
    ((24.3, 34.4), (1.0, 0.1, -0.2, -0.05)),
    ((31.6, 41.2), (0.5, -0.06, 0.1, 0.03)),
    ((12.45, 20.7), (0.3, 0.0, 0.05, 0.02)),
]
NEW = [
    ((18.2, 47.55), (2.0, -0.3, 0.2, 0.1)),
    # 1.3 beams from a known source, in the sidelobes of a strong one, and at a primary beam
    # of 0.3 in the corner.
    ((36.1, 45.7), (0.2, 0.02, -0.02, 0.0)),
    ((21.7, 57.3), (0.05, 0.0, 0.01, -0.01)),
    ((44.4, 60.3), (0.4, 0.1, 0.0, -0.04)),
]
# What the list has of the known sources before the fit.
BEFORE = [
    KNOWN[0],
    ((31.4, 41.5), (0.55, -0.02, 0.1, 0.07)),
    (KNOWN[2][0], (0.3, 0.03, -0.05, 0.02)),
]


def _missing(sources=(*KNOWN, *NEW), before=BEFORE):
    return _planes(sources) - _planes(before)


def _two_regions(*psfs):
    """The images of these point spread functions in two regions that meet between the rows 27
    and 28."""
    of_regions = np.stack([psf(X - 24, Y - 32) for psf in psfs])
    return xr.Dataset(
        {
            "POINT_SPREAD_FUNCTION": (
                ("time", "frequency", "region", "l", "m"),
                of_regions[None, None],
            ),
            "SQUARE_PIXELS": (
                ("square", "l_m_limit"),
                np.array([[0, 28, 0, 64], [28, 48, 0, 30], [28, 48, 30, 64]]),
            ),
            "REGION_OF_SQUARE": (("frequency", "square"), np.array([[0, 1, 1]])),
        }
    )


def _wider_psf(x, y):
    return _psf(x, y, 0.12, (6.0, 4.8, 0.3))


def test_known_and_new_sources():
    """All are fitted together, flux and place. The step of the second one is 0.36 pixels."""
    img_xds = _image(_missing(), BEFORE)
    answer = _fit(img_xds)
    _assert_listed(img_xds, [*KNOWN, *NEW])
    assert np.abs(img_xds.SKY_RESIDUAL).max() < LEVEL
    assert not img_xds.SKY_MODEL.any()
    np.testing.assert_array_equal(answer["n_listed_point_sources"], 7)
    # The first one had its flux and its place already, and the seventh has no Q.
    assert answer["n_fitted_point_sources"].tolist()[0] == 5
    np.testing.assert_array_equal(answer["threshold_per_cycle"], LEVEL)


def test_the_point_spread_functions_of_the_regions():
    """A source has the one of its pixel, also for its sidelobes beyond the border."""
    sources = [*KNOWN, *NEW, ((27.6, 12.3), (0.7, 0.1, 0.0, 0.0))]
    in_first = [source for source in sources if round(source[0][0]) < 28]
    in_second = [source for source in sources if round(source[0][0]) >= 28]
    assert len(in_first) == 4 and in_second[-1] == sources[-1]
    residual = _planes(in_first) + _planes(in_second, _wider_psf)
    img_xds = _image(residual)
    _fit(img_xds, region_psf_xds=_two_regions(_psf, _wider_psf))
    _assert_listed(img_xds, sources)
    assert np.abs(img_xds.SKY_RESIDUAL).max() < LEVEL


def test_the_quick_test_of_all_candidates(monkeypatch):
    """Wide emission with noise has many peaks. The quick test rules out nearly all of them,
    and none that the test of a single one takes: the list and both images have the same bits
    as without it. The sources lie in two regions and at the end of the image, and three have
    components on the pixels beside them already."""
    rng = np.random.default_rng(7)
    noise = gaussian_filter(rng.normal(size=(4, *X.shape)), (0, 1.5, 1.5))
    residual = 0.03 * noise / noise.std()
    residual[0] += 0.6 * np.exp(-((X - 22) ** 2 + (Y - 30) ** 2) / 600.0)
    model = np.zeros_like(residual)
    places = [(10.3, 12.4), (27.6, 12.3), (36.1, 45.7), (0.6, 62.7), (46.8, 30.2)]
    for number, (x, y) in enumerate(places):
        psf = _wider_psf if round(x) >= 28 else _psf
        flux = 1.0 + 0.5 * number
        if number < 3:
            pixel = round(x) + 1, round(y)
            model[0][pixel] = 0.6 * flux
            residual[0] -= model[0][pixel] * psf(X - pixel[0], Y - pixel[1])
        residual[0] += flux * psf(X - x, Y - y)
    look_for_point_sources = module.look_for_point_sources

    def fitted():
        tested = []

        def look(*args):
            tested.append(args)
            return look_for_point_sources(*args)

        monkeypatch.setattr(module, "look_for_point_sources", look)
        img_xds = _image(residual.astype(np.float32))
        img_xds["SKY_MODEL"] = DIMS, model[None, None].astype(np.float32)
        _fit(img_xds, region_psf_xds=_two_regions(_psf, _wider_psf))
        return img_xds, len(tested)

    found, n_tested = fitted()
    monkeypatch.setattr(
        module, "_can_be_new", lambda _, __, pixels, *_____: pixels >= 0
    )
    expected, n_candidates = fitted()
    xr.testing.assert_equal(found, expected)
    listed = np.array([place for place, _ in _listed(found)])
    nearest = np.linalg.norm(listed[:, None] - np.array(places), axis=2).min(axis=0)
    assert len(listed) == len(places) and nearest.max() < 0.2
    assert n_candidates > 40 and n_tested < 15


def test_the_residual_image_lacks_the_listed_sources():
    """A source between the pixels has the response of the 17 x 17 pixels around it. The
    point spread function has a wave up to its last pixels. So the sources change the image
    up to 8 pixels beyond the distance of these from their own pixel."""

    def psf(x, y):
        is_there = (x >= -24) & (x < 24) & (y >= -32) & (y < 32)
        wave = np.cos(2 * np.pi * (0.12 * x + 0.06 * y))
        return is_there * (0.9 * _clean_beam(x, y) + 0.1 * wave)

    image = _planes(
        [((40.3, 13.4), (1.0, 0.1, 0, 0)), ((8.2, 50.7), (0.5, 0, 0.1, 0.1))], psf
    )
    img_xds = _image(image)
    _fit(img_xds, psf=psf)
    listed = _listed(img_xds)
    assert len(listed) == 2
    for place, flux in listed:
        nearest = np.round(place).astype(int)
        (first,), (of_l,), (of_m,) = pixels_of_place(place[None], nearest[None])
        response = sum(
            a * b * psf(X - first[0] - i, Y - first[1] - j)
            for i, a in enumerate(of_l)
            for j, b in enumerate(of_m)
        )
        image = image - np.multiply.outer(_behind_the_beam(place, flux), response)
    np.testing.assert_allclose(img_xds.SKY_RESIDUAL[0, 0], image, rtol=0, atol=1e-10)


def test_components_go_from_the_pixels_into_a_new_source():
    """In three planes. V has stopped: it keeps its components and gets no flux. The last
    component is too far from a source, and the one before it is as small as those of Asp far
    from their middle."""
    source = ((20.4, 25.3), (1.0, 0.1, -0.2, 0.3))
    components = {(20, 25): 0.3, (21, 26): 0.2, (19, 24): -0.1, (22, 25): 1e-315}
    components[30, 50] = 5e-4
    of_stokes = np.array([1.0, 0.2, 0.1, 0.3])
    residual = _planes([source])
    model = np.zeros_like(residual)
    for (x, y), flux in components.items():
        model[:, x, y] = flux * of_stokes
        residual -= np.multiply.outer(flux * of_stokes, _psf(X - x, Y - y))
    img_xds = _image(residual)
    img_xds.SKY_MODEL.values[0, 0] = model
    with np.errstate(over="raise"):
        answer = _fit(img_xds, is_active=[True, True, True, False])
    _assert_listed(img_xds, [(source[0], (*source[1][:3], 0.0))], 2e-4)
    found = img_xds.SKY_MODEL.values[0, 0]
    is_left = np.zeros(X.shape, dtype=bool)
    is_left[30, 50] = True
    assert np.array_equal(found[:3] != 0, np.broadcast_to(is_left, found[:3].shape))
    assert np.array_equal(found[3], model[3])
    assert answer["n_fitted_point_sources"].tolist() == [1, 1, 1, 0]
    assert np.array_equal(img_xds.SKY_RESIDUAL.values[0, 0, 3], residual[3])


def test_components_that_stand_alone():
    """The residual image does not show the first source, whose flux is on its pixel. It goes
    into the list. The next two components are a beam apart, so none of them stands alone. The
    last one lies in emission that is two and a half beams wide. These three stay."""
    components = {
        (20, 25): (1.0, 0.1, -0.2, 0.3),
        (36, 44): (0.3, 0.0, 0.0, 0.0),
        (40, 46): (0.2, 0.0, 0.0, 0.0),
        (9, 48): (0.1, 0.0, 0.0, 0.0),
    }
    emission = np.zeros((4, *X.shape))
    emission[0] = 0.1 * _clean_beam(X - 9, Y - 48, (12.0, 12.0, 0.0))
    img_xds = _image(emission)
    model = img_xds.SKY_MODEL.values[0, 0]
    for place, flux in components.items():
        model[(slice(None), *place)] = _behind_the_beam(place, flux)
    expected = model.copy()
    expected[:, 20, 25] = 0.0
    _fit(img_xds)
    _assert_listed(img_xds, [((20, 25), components[20, 25])], 1e-5, 1e-5)
    np.testing.assert_array_equal(model, expected)
    np.testing.assert_allclose(
        img_xds.SKY_RESIDUAL.values[0, 0], emission, rtol=0, atol=1e-5
    )


def test_a_plane_that_has_stopped():
    """V keeps the flux that its sources have behind the primary beam, and a new source gets
    none. Stokes I moves a source, and the residual image of V follows."""
    img_xds = _image(_missing(), BEFORE)
    answer = _fit(img_xds, is_active=[True, True, True, False])
    behind = [flux[3] * _primary_beam(*place) for place, flux in BEFORE] + [0.0] * 4
    after = [
        (place, (*flux[:3], v / _primary_beam(*place)))
        for (place, flux), v in zip([*KNOWN, *NEW], behind, strict=True)
    ]
    _assert_listed(img_xds, after)
    found = [flux[3] * _primary_beam(*place) for place, flux in _listed(img_xds)]
    np.testing.assert_allclose(sorted(found), sorted(behind), rtol=0, atol=1e-12)
    assert answer["n_fitted_point_sources"].tolist()[3] == 0
    np.testing.assert_allclose(
        img_xds.SKY_RESIDUAL.values[0, 0, 3],
        _missing(before=after)[3],
        rtol=0,
        atol=1e-4,
    )


def test_a_stokes_i_that_has_stopped():
    """Its flux and the places keep every bit, and no source is new. Q, U and V are fitted at
    these places. A source outside of the image stays in the list, too."""
    before = [((-30.0, 10.0), (3.0, 0.1, 0.2, 0.3)), KNOWN[0], BEFORE[2]]
    residual = _missing(KNOWN[::2], before[1:])
    img_xds = _image(residual, before)
    answer = _fit(img_xds, is_active=[False, True, True, True])
    found, given = point_sources_of_channel(img_xds, (0, 0)), _list_of(before)
    assert np.array_equal(found.ra_dec, given.ra_dec)
    assert np.array_equal(found.flux[:, 0], given.flux[:, 0])
    assert np.array_equal(found.flux[0], given.flux[0])
    expected = [flux[1:] for _, flux in KNOWN[::2]]
    np.testing.assert_allclose(found.flux[1:, 1:], expected, rtol=0, atol=1e-4)
    assert answer["n_listed_point_sources"].tolist() == [3] * 4
    assert answer["n_fitted_point_sources"].tolist() == [0, 1, 1, 0]
    assert np.array_equal(img_xds.SKY_RESIDUAL.values[0, 0, 0], residual[0])


@pytest.mark.parametrize("plane", [1, 2])
def test_an_image_with_only_one_of_q_and_u(plane):
    """The other one is 0 relative to the axis m of the image. Relative to north both have a
    value, because the pole is in the image."""
    sources = []
    for place, flux in (*KNOWN, *NEW):
        linear = flux[plane] * (1.0 if plane == 1 else 1j)
        linear *= np.exp(2j * field.angle_of_axis_m_at(CENTER, place))
        sources.append((place, (flux[0], linear.real, linear.imag, 0.0)))
    img_xds = _image(_planes(sources)).isel(polarization=[plane, 0])
    for _ in range(2):
        _fit(img_xds)
        _assert_listed(img_xds, sources)
    assert np.abs(img_xds.SKY_RESIDUAL).max() < LEVEL


def test_the_threads(monkeypatch):
    """One subtracts the sources from the whole image, and four from ten rows and 23 columns
    at a time."""
    images = []
    for n_thread, n_row, n_column in ((1, 1000, 1000), (4, 10, 23)):
        monkeypatch.setattr(module, "_N_ROW", n_row)
        monkeypatch.setattr(module, "_N_COLUMN", n_column)
        images.append(_image(_missing().astype(np.float32), BEFORE))
        _fit(images[-1], n_thread=n_thread)
    xr.testing.assert_equal(*images)
    _assert_listed(images[0], [*KNOWN, *NEW])
    assert np.abs(images[0].SKY_RESIDUAL).max() < LEVEL


def test_a_full_list():
    """It has three places. One is free, and that of a source that is not in the sky becomes
    free. So it takes two of the three new sources in the mask, the brightest ones, and none
    of the others."""
    right, false = KNOWN[0], ((9.3, 50.6), (0.2, 0.02, 0.0, 0.0))
    new = [
        ((10.2, 12.4), (1.2, 0.1, 0.0, 0.0)),
        ((40.4, 24.7), (0.8, 0.0, 0.1, 0.0)),
        ((36.4, 52.2), (0.3, 0.0, 0.0, 0.05)),
    ]
    beside_the_mask = ((24.8, 10.3), (0.9, 0.1, 0.1, 0.1))
    sky = [right, *new, beside_the_mask]
    img_xds = _image(_planes(sky) - _planes([right, false]), [right, false], 3)
    mask = np.hypot(X - 24.8, Y - 10.3) > 6
    answer = _fit(img_xds, mask=mask)
    assert answer["n_listed_point_sources"].tolist() == [3] * 4
    # The two others have sidelobes at these three.
    _assert_listed(img_xds, [new[0], right, new[1]], 0.05, 0.1)
    np.testing.assert_allclose(
        img_xds.SKY_RESIDUAL.values[0, 0],
        _missing(sky, _listed(img_xds)),
        rtol=0,
        atol=3e-4,
    )


def test_a_list_of_another_length():
    img_xds = _image(_planes(KNOWN), KNOWN, length=5)
    with pytest.raises(ValueError, match="max_point_sources=6 must stay .* model, 5"):
        _fit(img_xds, max_point_sources=6)


def test_the_largest_step():
    """A source that is 1.5 pixels away comes nearer by half a pixel in each model update."""
    sky = [((20.3, 30.6), (1.0, 0.1, 0.0, 0.0))]
    img_xds = _image(_planes(sky), [((21.5, 29.7), (0.8, 0.0, 0.0, 0.0))])
    for distance in (1.0, 0.5, 0.0, 0.0):
        img_xds.SKY_RESIDUAL.values[0, 0] = _missing(sky, _listed(img_xds))
        _fit(img_xds)
        ((place, _),) = _listed(img_xds)
        assert np.linalg.norm(place - sky[0][0]) == pytest.approx(distance, abs=0.02)
    _assert_listed(img_xds, sky)


def test_sources_at_the_end_of_the_image():
    """The last pixels end half a pixel beyond their centres. The first source is 0.3 pixels
    beyond them. The splines are less exact there, so a model update leaves a tenth of the
    error of its place. The second source lies outside of the image. It stays in the list,
    at the end of the image."""
    sky = [((47.3, 30.6), (1.0, 0.1, 0.0, 0.0))]
    img_xds = _image(_planes(sky))
    for error in (0.2, 0.02, 0.002):
        img_xds.SKY_RESIDUAL.values[0, 0] = _missing(sky, _listed(img_xds))
        _fit(img_xds)
        ((place, _),) = _listed(img_xds)
        assert np.linalg.norm(place - sky[0][0]) < error
    _assert_listed(img_xds, sky, 2e-4, 2e-3)

    sky = [((47.9, 30.6), (1.0, 0.1, 0.0, 0.0))]
    img_xds = _image(_planes(sky))
    for _ in range(3):
        img_xds.SKY_RESIDUAL.values[0, 0] = _missing(sky, _listed(img_xds))
        _fit(img_xds)
    ((place, _),) = _listed(img_xds)
    np.testing.assert_allclose(place, (47.5, 30.6), rtol=0, atol=0.03)


def test_two_sources_close_to_each_other(monkeypatch):
    """They are 0.75 beams apart, so the flux and the place of one change the image and its
    slopes at the other. The matrix of the fit has this: three rounds are enough."""
    monkeypatch.setattr(module, "_N_ROUND", 3)
    sky = [((24.3, 34.4), (1.0, 0.1, -0.1, 0.05)), ((24.3, 38.1), (0.8, 0.0, 0.1, 0.0))]
    listed = [((24.6, 34.2), (0.9, 0, 0, 0)), ((24.05, 38.35), (0.9, 0, 0, 0))]
    img_xds = _image(_missing(sky, listed), listed)
    _fit(img_xds)
    _assert_listed(img_xds, sky)


def test_two_listed_sources_that_are_one():
    """They are a quarter of a beam apart. The fainter one leaves the list."""
    sky = [((24.6, 34.65), (1.4, 0.1, -0.1, 0.0))]
    listed = [
        ((24.3, 34.4), (1.0, 0.1, 0.0, 0.0)),
        ((25.3, 35.2), (0.4, 0.0, -0.1, 0.1)),
    ]
    img_xds = _image(_missing(sky, listed), listed)
    _fit(img_xds)
    _assert_listed(img_xds, sky)


@pytest.mark.parametrize("error_of_listed", [0.01, 0.5])
def test_the_level_for_the_deconvolver(error_of_listed):
    """The sidelobes of the sky are not those of the point spread function, so the fit leaves
    false peaks. The level is above them, but not above what the flux of the listed source
    lacked. Of a source that is new this is not known, and the level stays."""

    def psf(x, y):
        return _psf(x, y, 0.13)

    place, of_new = np.array(KNOWN[0][0]), np.array(NEW[0][0])
    missing = [(place, (error_of_listed, 0.0, 0.0, 0.0)), NEW[0]]
    residual = _planes(missing, psf)
    img_xds = _image(residual, KNOWN[:1])
    level = _fit(img_xds)["threshold_per_cycle"]
    # The fit takes the sidelobe of the new source for a part of the listed one, as far as it
    # is not that of the point spread function.
    distance = place - of_new
    lacked = error_of_listed * _primary_beam(*place)
    lacked += NEW[0][1][0] * _primary_beam(*of_new) * (psf(*distance) - _psf(*distance))
    false_peak = -2.5 * img_xds.SKY_RESIDUAL.values[0, 0, 0].min()
    assert false_peak > 5 * LEVEL
    np.testing.assert_allclose(level, min(abs(lacked), false_peak), rtol=0.02)
    level = _fit(_image(residual))["threshold_per_cycle"]
    np.testing.assert_array_equal(level, LEVEL)


def test_the_level_after_a_wrong_place():
    """A listed source that is 0.12 pixels away from its place, with the right flux: the image
    is right at the source and wrong beside it."""

    def psf(x, y):
        return _psf(x, y, 0.13)

    (x, y), flux = KNOWN[0]
    listed = [((x + 0.1, y - 0.06), flux)]
    residual = _planes([KNOWN[0], NEW[0]], psf) - _planes(listed, psf)
    level = _fit(_image(residual, listed))["threshold_per_cycle"]
    wrong = _planes(KNOWN[:1]) - _planes(listed)
    assert wrong[0].max() > 5 * LEVEL
    np.testing.assert_allclose(level, wrong[0].max(), rtol=0.1)


def test_the_level_on_extended_emission():
    """At the first of two listed sources the residual image has emission, but the flux is
    right. The second one has emission only around it, so that its flux gets smaller. None of
    them had a wrong flux, and the deconvolver may clean down to the level of cycle control."""
    sources = [
        ((24.0, 44.0), (1.0, 0.1, 0.0, 0.0)),
        ((20.0, 31.0), (0.8, 0.0, 0.1, 0.0)),
    ]
    from_second = X - 20.0, Y - 31.0
    emission = np.zeros((4, *X.shape))
    emission[0] = np.linspace(-0.04, 0.04, X.shape[1])
    emission[0] += 0.05 * _clean_beam(*from_second, (9.0, 9.0, 0.0))
    emission[0] -= 0.05 * _clean_beam(*from_second)
    img_xds = _image(emission, sources)
    level = _fit(img_xds)["threshold_per_cycle"]
    np.testing.assert_array_equal(level, LEVEL)
    first, second = (flux[0] for _, flux in _listed(img_xds))
    assert first == pytest.approx(1.0, abs=LEVEL)
    assert second < 0.8 - 5 * LEVEL


def test_extended_emission():
    """A Gaussian source that has half the width of the clean beam, or the same one, stays in
    the residual image to the last bit, and so does a point source on wide emission that is
    as bright. Of a bright point source on emission that is three beams wide only the point
    goes into the list."""

    def gaussian(peak, place, width):
        """``width`` is that behind the clean beam, in its units."""
        planes = np.zeros((4, *X.shape))
        beam = (BEAM[0] * width, BEAM[1] * width, BEAM[2])
        planes[0] = peak * _clean_beam(X - place[0], Y - place[1], beam)
        return planes

    place = (24.3, 30.6)
    for not_a_point in (
        gaussian(0.5, place, np.hypot(1.0, 0.5)),
        gaussian(0.5, place, np.hypot(1.0, 1.0)),
        _planes([(place, (0.2, 0.0, 0.0, 0.0))]) + gaussian(0.2, place, 10.0),
    ):
        img_xds = _image(not_a_point)
        answer = _fit(img_xds)
        assert answer["n_listed_point_sources"].tolist() == [0] * 4
        np.testing.assert_array_equal(img_xds.SKY_RESIDUAL.values[0, 0], not_a_point)

    emission = gaussian(0.2, (26.3, 33.6), 3.0)
    source = (place, (1.0, 0.1, 0.0, 0.0))
    img_xds = _image(_planes([source]) + emission)
    _fit(img_xds)
    _assert_listed(img_xds, [source], 0.02, 0.1)
    np.testing.assert_allclose(
        img_xds.SKY_RESIDUAL.values[0, 0], emission, rtol=0, atol=0.035
    )

    # What was listed by mistake where the emission has a minimum leaves the list.
    emission[0] = 0.1 - gaussian(0.05, place, 3.0)[0]
    mistake = [(place, (0.08, 0.0, 0.0, 0.0))]
    img_xds = _image(emission - _planes(mistake), mistake)
    _fit(img_xds)
    assert not _listed(img_xds)
    np.testing.assert_allclose(
        img_xds.SKY_RESIDUAL.values[0, 0], emission, rtol=0, atol=1e-4
    )


def _image_for_deconvolve(sources, before=(), length=20):
    """An image as :func:`_image` makes it, of ``sources`` without those in the list, with
    all that a deconvolver reads."""
    img_xds = _image(_missing(sources, before), before, length)
    psf = np.array([[[_psf(X - 24, Y - 32)] * 4]])
    img_xds["POINT_SPREAD_FUNCTION"] = (DIMS, psf)
    img_xds["MAX_SIDELOBE"] = (DIMS[:3], np.full((1, 1, 4), 0.1))
    img_xds.attrs["data_groups"]["residual"] |= {
        "point_spread_function": "POINT_SPREAD_FUNCTION",
        "max_sidelobe_point_spread_function": "MAX_SIDELOBE",
    }
    return img_xds


def test_the_fit_gets_the_mask_and_the_planes_that_continue():
    """From a model update. The mask has the second source only, and V has stopped."""
    sources = [((20.4, 25.3), (1.0, 0.1, -0.2, 0.3)), ((33.0, 44.0), (0.5, 0, 0, -0.1))]
    img_xds = _image_for_deconvolve(sources, length=2)
    mask = np.zeros(img_xds.SKY_RESIDUAL.shape, dtype=bool)
    mask[..., 28:, :] = True
    img_xds["MASK"] = (DIMS, mask)
    img_xds.attrs["data_groups"]["residual"]["mask"] = "MASK"
    of_v = img_xds.SKY_RESIDUAL.values[0, 0, 3].copy()
    parameters = {
        "max_point_sources": 2,
        "threshold": 1e-6,
        "threshold_per_cycle": LEVEL,
        "gain": 0.2,
        "max_iter_per_cycle_updated": np.array([[[200, 200, 200, 0]]]),
    }
    deconvolve(img_xds, "hogbom", parameters)
    # The first source is still in the residual image: its side lobes are at the other one.
    ((place, flux),) = _listed(img_xds)
    np.testing.assert_allclose(place, sources[1][0], rtol=0, atol=0.2)
    assert flux[0] == pytest.approx(0.5, abs=0.1) and flux[3] == 0.0
    np.testing.assert_array_equal(img_xds.SKY_RESIDUAL.values[0, 0, 3], of_v)


def test_the_deconvolver_cleans_what_the_list_does_not_take():
    """The list has a place for one source. The record of the model update counts it
    together with the pixels."""
    sources = [((20.4, 25.3), (1.0, 0.1, -0.2, 0.3)), ((33.0, 44.0), (0.5, 0, 0, -0.1))]
    before = [((20.3, 25.3), (0.7, 0.0, 0.0, 0.0))]
    img_xds = _image_for_deconvolve(sources, before, length=1)
    parameters = {
        "max_point_sources": 1,
        "threshold": 1e-6,
        "threshold_per_cycle": LEVEL,
        "gain": 0.2,
        "max_iter": 500,
        "record_iteration_history": True,
    }
    given = dict(parameters)
    record = deconvolve(img_xds, "hogbom", parameters)
    assert parameters == given

    _assert_listed(img_xds, sources[:1], 2e-3, 0.01)
    ((place, flux),) = _listed(img_xds)
    of_list = _behind_the_beam(place, flux)
    pixels = img_xds.SKY_MODEL.values[0, 0]
    assert set(zip(*np.nonzero(pixels.any(axis=0)), strict=True)) == {(33, 44)}
    truth = sum(_behind_the_beam(*source) for source in sources)
    at_start = _behind_the_beam(*before[0])
    for plane in range(4):
        of_plane = {
            name: values[0]
            for name, values in record[0, plane, 0].items()
            if isinstance(values, list)
        }
        assert of_plane["n_listed_point_sources"] == 1
        assert of_plane["n_fitted_point_sources"] == 1
        assert of_plane["t_fit_point_sources"] > 0
        # Above the false peaks that the bright source leaves after its fit.
        level = of_plane["threshold_per_cycle"]
        assert 5 * LEVEL < level < 0.05
        flux = of_list[plane] + pixels[plane].sum()
        assert flux == pytest.approx(truth[plane], abs=level)
        assert of_plane["start_model_flux"] == pytest.approx(at_start[plane], abs=1e-7)
        assert of_plane["model_flux"] == pytest.approx(flux, abs=1e-6)
        by_sign = of_plane["model_flux_positive"] + of_plane["model_flux_negative"]
        assert by_sign == pytest.approx(flux, abs=1e-6)
        history = of_plane["iteration_model_flux"]
        assert len(history) == of_plane["iter_done"] == (11, 0, 0, 4)[plane]
        if len(history):
            assert history[-1] == pytest.approx(flux, abs=1e-6)


def test_a_channel_without_a_clean_beam():
    """It has no data, and keeps its list. One source is outside of the image."""
    places = [(0.3, 20.7), (24.3, 34.4), (-3.0, 50.0)]
    listed = [(place, (1.0, 0.0, 0.0, 0.0)) for place in places]
    img_xds = _image(np.zeros((4, *X.shape)), listed)
    img_xds.BEAM_FIT.values[:] = np.nan
    answer = _fit(img_xds)
    assert answer["n_listed_point_sources"].tolist() == [3] * 4
    _assert_listed(img_xds, listed)


@pytest.mark.parametrize("scene", [field, mosaic], ids=["field", "mosaic"])
def test_sources_that_start_on_the_pixels(scene, monkeypatch):
    """The first two model updates look for no sources, so the deconvolver cleans all of them
    on the pixels. If the third one looks at the residual image only, it finds none of them,
    and the restored images have errors of 3e-3 and more after 14 updates."""
    sources = [
        ((21.6, 38.2), (1.0, 0.1, -0.06, 0.02)),
        ((31.3, 15.5), (0.5, -0.04, 0.1, -0.03)),
        ((9.5, 26.4), (0.4, 0.0, 0.0, 0.0)),
        ((40.2, 45.7), (0.3, 0.05, 0.02, 0.04)),
        ((28.4, 52.3), (0.05, 0.0, 0.005, 0.0)),
    ]
    searches, new_places = [], module._new_places

    def later(*args):
        searches.append(args)
        return new_places(*args) if len(searches) > 2 else np.zeros((0, 2))

    monkeypatch.setattr(module, "_new_places", later)
    img_xds, timing_df, record = scene.image(
        [scene.observe(sources=sources)], cycle_controls={"threshold": 1e-6}
    )
    assert record[0, 0, 0]["n_listed_point_sources"][:3] == [0, 0, 5]
    assert timing_df.n_cycles.item() <= 10
    assert field.errors_of_places(img_xds, sources).max() < 1e-4
    error = field.errors(img_xds, sources)
    assert max(error[name].max() for name in ("residual", "restored")) < 1e-6, error


def test_a_run_without_a_threshold_ends():
    """In single precision. A pixel with the flux of a source cannot hold a change that is
    smaller than its rounding. For a listed source this is no change either, so the run ends
    as it does with pixels alone."""

    def run(max_point_sources):
        _, timing_df, record = field.image(
            [field.observe()],
            cycle_controls={
                "threshold": 0.0,
                "max_cycles": 60,
                "max_point_sources": max_point_sources,
            },
            single_precision_image=True,
            restore=False,
        )
        last = [np.abs(fields["peakres"][-1]) for fields in record.values()]
        return timing_df.n_cycles.item(), max(last), record

    n_with_pixels_alone, of_pixels_alone, _ = run(0)
    n_model_updates, largest_residual, record = run(10)
    assert max(n_with_pixels_alone, n_model_updates) < 60
    assert largest_residual < min(of_pixels_alone, 2e-8)
    for fields in record.values():
        assert fields["n_listed_point_sources"][-1] == len(field.SOURCES)
        # Rounding in the FFT can change how long the deconvolver works on
        # faint pixels after the list has settled. Check the last change of
        # the list itself against the run with pixels alone.
        changes = np.flatnonzero(fields["n_fitted_point_sources"])
        assert changes.size and changes[-1] < n_with_pixels_alone
        assert fields["n_fitted_point_sources"][-1] == 0


def test_two_sources_that_are_a_beam_apart():
    """In the first model update each of the two looks extended, because of the other one. The
    deconvolver then puts the whole flux of one of them on its pixels, so that the next
    residual image does not show it. If the fit looks at the residual image only, it finds two
    of the three sources, and the restored image has errors of 2e-3 after 14 updates."""
    sources = [
        ((32.7, 45.4), (1.0, 0.1, -0.05, 0.02)),
        ((30.521, 47.997), (1.0, -0.1, 0.05, 0.03)),
        ((48.7, 28.8), (0.2, -0.02, 0.01, 0.0)),
    ]
    img_xds, timing_df, record = mosaic.image(
        [mosaic.observe(sources=sources)], cycle_controls={"threshold": 1e-6}
    )
    assert record[0, 0, 0]["n_listed_point_sources"][-1] == len(sources)
    assert timing_df.n_cycles.item() <= 6
    assert field.errors_of_places(img_xds, sources).max() < 1e-4
    assert field.errors(img_xds, sources)["restored"].max() < 1e-6


def test_a_negative_source_among_positive_ones():
    """It cannot be in the list. As long as the residual image has much of it, no faint source
    is brighter than its sidelobes could be, and the deconvolver cleans them. When the sky
    model has the negative source, they come from the pixels into the list."""
    sources = [
        ((22.83, 35.51), (1.0, 0.1, -0.05, 0.02)),
        ((30.13, 48.21), (0.3, 0.03, -0.02, 0.01)),
        ((36.5, 19.7), (0.1, -0.01, 0.0, 0.0)),
        ((17.1, 50.8), (0.05, 0.0, 0.005, 0.0)),
        ((33.7, 33.7), (0.03, 0.0, 0.0, 0.0)),
    ]
    negative = ((12.4, 22.1), (-0.3, 0.0, 0.0, 0.0))
    img_xds, _, record = field.image(
        [field.observe(sources=[*sources, negative])],
        cycle_controls={"max_cycles": 8},
    )
    listed = record[0, 0, 0]["n_listed_point_sources"]
    assert listed[1] < listed[-1] == len(sources)
    assert field.errors_of_places(img_xds, sources).max() < 0.02
    assert field.errors(img_xds, [*sources, negative])["restored"].max() < 1e-3


def test_faint_sources_beside_a_very_bright_one():
    """The false peaks that the fit of the bright source leaves are twice as high as the most
    negative residual and brighter than the others. If Asp cleans them, their components stay
    in the sky model, and the restored image has errors of 5e-6."""
    sources = [
        ((29.1, 18.4), (1.0, -0.1, -0.02, 0.01)),
        ((4.7, 3.9), (3e-5, 0.0, 0.0, 0.0)),
        ((36.3, 55.0), (4e-5, 0.0, 0.0, 0.0)),
        ((27.9, 44.6), (5e-5, 0.0, 0.0, 0.0)),
        ((25.3, 56.3), (6e-5, 0.0, 0.0, 0.0)),
    ]
    img_xds, timing_df, record = field.image(
        [field.observe(sources=sources)],
        gridder="w_projection",
        deconvolver="asp",
        cycle_controls={"threshold": 1e-6},
    )
    assert record[0, 0, 0]["n_listed_point_sources"][-1] == len(sources)
    assert not img_xds.SKY_MODEL.any()
    assert timing_df.n_cycles.item() <= 7
    assert field.errors(img_xds, sources)["restored"].max() < 2e-6
