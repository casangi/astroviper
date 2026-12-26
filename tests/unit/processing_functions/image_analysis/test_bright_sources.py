"""Unit tests for astroviper.processing_functions.image_analysis.bright_sources."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.image_analysis.bright_sources import (
    brightest_sources,
    flux_of_sources,
    model_flux_in_sources,
    pixels_near,
    place_of_maximum,
)

BEAM = 5.0  # pixels
BEAM_AREA = np.pi / (4.0 * np.log(2.0)) * BEAM**2


def _gaussian(shape, place, peak, width=BEAM):
    l_pixel, m_pixel = np.indices(shape)
    distance = np.hypot(l_pixel - place[0], m_pixel - place[1])
    return peak * np.exp(-4.0 * np.log(2.0) * (distance / width) ** 2)


def _field():
    """Three point sources (1, 0.5 and 0.012), a source 60 pixels long with two maxima,
    and one that is fainter than 10 times the noise of 0.001."""
    shape = (200, 220)
    image = np.zeros(shape)
    for place, peak in (((30, 40), 1.0), ((30, 56), 0.5), ((180, 30), 0.012)):
        image += _gaussian(shape, place, peak)
    for m_pixel in range(120, 181, 2):
        peak = 0.2 if m_pixel in (120, 180) else 0.05
        image += _gaussian(shape, (100, m_pixel), peak)
    return image + _gaussian(shape, (180, 180), 0.008)


def test_each_source_is_found_once_however_faint_it_is_beside_the_brightest():
    image = _field()
    image[0, 0] = np.nan
    places, sources = brightest_sources(image, 0.001, BEAM)
    assert places[:2].tolist() == [[30, 40], [30, 56]]
    # The long source is one, with its maximum near one of its ends.
    assert places[2, 0] == 100 and min(abs(places[2, 1] - [120, 180])) <= 1
    assert places[3:].tolist() == [[180, 30]]
    np.testing.assert_array_equal(np.unique(sources), np.arange(5))
    assert sources[100, 120] == sources[100, 150] == sources[100, 180] == 3
    assert image[sources > 0].min() > 0.005 and sources[180, 180] == 0

    few, _ = brightest_sources(image, 0.001, BEAM, n_sources=2, n_by_flux=0)
    np.testing.assert_array_equal(few, places[:2])
    # The two sources with the most flux are the long one and the brightest one.
    few, _ = brightest_sources(image, 0.001, BEAM, n_sources=1, n_by_flux=2)
    np.testing.assert_array_equal(few, places[[0, 2]])
    # Without a noise the limit is a part of the brightest pixel.
    places, _ = brightest_sources(image, np.nan, BEAM)
    assert [180, 180] in places.tolist()


@pytest.mark.parametrize("distance, n_sources", [(7, 1), (8, 2)])
def test_two_maxima_are_two_sources_if_the_saddle_is_low(distance, n_sources):
    """Two equal point sources have ``2 / 2 ** (distance / BEAM) ** 2`` of their peak
    between them: 51 % at 7 pixels and 34 % at 8."""
    shape = (60, 70)
    image = _gaussian(shape, (30, 30), 1.0) + _gaussian(shape, (30, 30 + distance), 1.0)
    # A bridge that is brighter than 1 % of the peak joins them no more.
    image += 0.02
    places, sources = brightest_sources(image, 0.001, BEAM)
    assert len(places) == n_sources
    # All pixels are above 5 times the noise: they are parted at the saddle.
    assert (sources > 0).all()
    if n_sources == 2:
        assert np.count_nonzero(sources == 1) + np.count_nonzero(sources == 2) == 4200
        sums, _ = flux_of_sources(image - 0.02, sources, 0.0)
        np.testing.assert_allclose(sums / BEAM_AREA, 1.0, rtol=0.05)


def test_a_cloud_with_noise_is_one_source():
    rng = np.random.default_rng(5)
    shape = (200, 200)
    transfer = np.fft.rfft2(np.fft.ifftshift(_gaussian(shape, (100, 100), 1.0)))
    noise = np.fft.irfft2(transfer * np.fft.rfft2(rng.normal(size=shape)), shape)
    noise *= 0.001 / noise.std()
    places, sources = brightest_sources(
        _gaussian(shape, (100, 100), 0.03, 80.0) + noise, 0.001, BEAM
    )
    assert len(places) == 1
    # The pixels above 5 times the noise are 1.61 widths across.
    expected = np.pi * (0.5 * 80.0) ** 2 * np.log2(0.03 / 0.005)
    assert np.count_nonzero(sources) == pytest.approx(expected, rel=0.05)


def test_the_components_of_a_model_near_each_other_are_one_source():
    model = np.zeros((40, 50))
    model[20, 25], model[22, 26], model[20, 35] = 1.0, 0.8, 0.5
    places, _ = brightest_sources(model, np.nan, BEAM)
    assert places.tolist() == [[20, 25], [20, 35]]


def test_the_place_of_a_maximum_between_the_pixels():
    """Exact for a Gaussian that is turned; unknown where no parabola has a maximum."""
    l_pixel, m_pixel = np.indices((30, 40))
    along = 0.6 * (l_pixel - 12.3) + 0.8 * (m_pixel - 20.4)
    across = 0.8 * (l_pixel - 12.3) - 0.6 * (m_pixel - 20.4)
    image = 3.0 * np.exp(-0.5 * ((along / 3.0) ** 2 + (across / 2.0) ** 2))
    np.testing.assert_allclose(place_of_maximum(image, (12, 20)), [12.3, 20.4], 1e-12)
    np.testing.assert_allclose(place_of_maximum(image, (13, 21)), [12.3, 20.4], 1e-12)
    for values, pixel in (
        (image, (0, 20)),
        (image, (29, 39)),
        (-image, (12, 20)),
        (1.0 / image, (12, 20)),
        (image, (5, 20)),  # the maximum is further away than one pixel
        (np.full((5, 5), np.nan), (2, 2)),
    ):
        assert np.isnan(place_of_maximum(values, pixel)).all()


@pytest.mark.parametrize("value", [0.0, -1.0, np.nan, 0.008])
def test_an_image_without_emission_has_no_source(value):
    """Also one with a peak of the noise, 8 times its rms."""
    places, sources = brightest_sources(np.full((20, 30), value), 0.001, BEAM)
    assert places.shape == (0, 2) and not sources.any()
    sums, n_pixels = flux_of_sources(np.ones((4, 20, 30)), sources, BEAM)
    assert sums.shape == (0, 4) and n_pixels.size == 0


def test_the_flux_of_a_faint_source_is_not_that_above_the_noise_alone():
    image = _field()
    planes = np.stack([image, -0.1 * image])
    _, sources = brightest_sources(image, 0.001, BEAM)
    sums, n_pixels = flux_of_sources(planes, sources, BEAM)
    np.testing.assert_allclose(sums[:, 1], -0.1 * sums[:, 0])
    np.testing.assert_allclose(sums[[0, 1, 3], 0] / BEAM_AREA, [1.0, 0.5, 0.012], 0.01)
    assert sums[2, 0] / BEAM_AREA == pytest.approx(2 * 0.2 + 29 * 0.05, rel=0.01)
    # The faint source: the pixels above 5 times the noise hold only half of its flux.
    inside = image[sources == 4].sum() / BEAM_AREA
    assert inside < 0.7 * 0.012
    assert np.count_nonzero(sources == 4) < n_pixels[3]


def test_the_wings_of_a_bright_source_are_not_flux_of_a_faint_one_beside_it():
    """The wing of the bright source, fainter than 1 % of its peak, is as bright as the
    faint source and connected with it."""
    shape = (90, 120)
    faint = _gaussian(shape, (45, 53), 0.004)
    image = _gaussian(shape, (45, 40), 1.0) + faint
    places, sources = brightest_sources(image, 2e-5, BEAM)
    assert places.tolist() == [[45, 40], [45, 53]]
    sums, _ = flux_of_sources(image, sources, BEAM)
    assert sums[0] / BEAM_AREA == pytest.approx(1.0, rel=2e-3)
    assert sums[1] / BEAM_AREA == pytest.approx(0.004, rel=0.05)
    # All around the bright source its wing belongs to it, down to 5 times the noise.
    alone = _gaussian(shape, (45, 40), 1.0) > 1.01e-4
    l_pixel, m_pixel = np.indices(shape)
    away = m_pixel < 45
    np.testing.assert_array_equal(sources[away] == 1, alone[away])


def test_the_flux_of_a_model_that_lies_in_no_source():
    shape = (200, 220)
    noise = 0.001
    model = np.zeros((2, 2, *shape))
    model[0, 0, 30, 40] = 1.0  # in the source
    model[0, 0, 33, 44] = 0.5  # at its edge, one beam away
    model[0, 0, 150, 150] = -0.5  # in no source
    model[0, 1, 90:110, 90:110] = 1e-5  # noise that was cleaned
    model[1, 0, 30, 40] = -2.0
    dims = ("frequency", "polarization", "l", "m")
    restored = np.zeros_like(model)
    restored[0, 0] = _gaussian(shape, (30, 40), 0.02)
    restored[1, 0] = _gaussian(shape, (30, 40), -2.0)
    result = model_flux_in_sources(
        xr.DataArray(model, dims=dims),
        xr.DataArray(restored, dims=dims),
        xr.DataArray(np.full((2, 2), noise), dims=dims[:2]),
        BEAM,
    )
    np.testing.assert_allclose(result["FLUX"], [[2.0, 4e-3], [2.0, 0.0]])
    np.testing.assert_allclose(result["PART_IN_SOURCES"], [[0.75, 0.0], [1.0, np.nan]])


def test_a_component_near_a_source_is_at_most_one_beam_away_from_it():
    """In all directions, as the pixels of the flux of a source."""
    restored = np.zeros((40, 50))
    restored[20, 25] = 1.0
    l_pixel, m_pixel = np.indices(restored.shape)
    is_near = np.hypot(l_pixel - 20, m_pixel - 25) <= BEAM
    np.testing.assert_array_equal(pixels_near(restored > 0, BEAM), is_near)
    assert not pixels_near(np.zeros((3, 4), dtype=bool), BEAM).any()
    dims = ("l", "m")
    model = np.where(l_pixel < 18, -1.0, 1.0)
    level = np.where(m_pixel < 25, 0.5, 1.0)
    level[20, 25] = 0.0
    result = model_flux_in_sources(
        xr.DataArray(model, dims=dims),
        xr.DataArray(restored, dims=dims),
        xr.DataArray(0.01),
        BEAM,
        level=xr.DataArray(level, dims=dims),
    )
    assert float(result["PART_IN_SOURCES"]) == pytest.approx(is_near.mean(), rel=1e-12)
    # On the sky, with its sign.
    is_near &= level > 0
    assert float(result["FLUX_IN_SOURCES"]) == pytest.approx(
        (model[is_near] / level[is_near]).sum()
    )
