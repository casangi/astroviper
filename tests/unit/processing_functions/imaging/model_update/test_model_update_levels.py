"""The steps of a model update: on planes calculated by hand, and Hogbom taking them for all
planes together against one plane after the other."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.model_update import (
    model_update_levels as module,
)
from astroviper.processing_functions.imaging.model_update.deconvolve import deconvolve
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    MODEL_UPDATE_CONTINUE,
    MODEL_UPDATE_DIVERGENCE,
    MODEL_UPDATE_MAX_ITER_PER_CYCLE,
    MODEL_UPDATE_THRESHOLD_PER_CYCLE,
)

# In pixels and radians; l decreases with the pixel.
BEAM = np.array([6.0, 4.0, 0.5])
CELL = (-1.0, 1.0)
SHAPE = (40, 52)
DIMS = ("time", "frequency", "polarization", "l", "m")


def _axes_of_beam(pixel, shape=SHAPE, beam=BEAM, cell=CELL):
    """Distance of each pixel from ``pixel`` along the axes of the beam, in its widths."""
    l = cell[0] * (np.arange(shape[0]) - pixel[0])[:, None]  # noqa: E741
    m = cell[1] * (np.arange(shape[1]) - pixel[1])
    major, minor, angle = beam
    along = (l * np.sin(angle) + m * np.cos(angle)) / major
    return along, (l * np.cos(angle) - m * np.sin(angle)) / minor


def _source(pixel, width=(0.0, 0.0), **image):
    """A Gaussian source with the peak 1 at a pixel. ``width`` is its own width along the
    axes of the beam, in units of that of the beam."""
    along, across = _axes_of_beam(pixel, **image)
    a, b = np.square(width)
    return 0.5 ** (4 * (along**2 / (1 + a) + across**2 / (1 + b)))


def _flat(*pixels):
    """Pixels ``(l, m)`` as sorted indices into the flat plane."""
    return sorted(np.ravel_multi_index(np.transpose(pixels), SHAPE).tolist())


@pytest.mark.parametrize(
    "beam, cell", [(BEAM, CELL), ((12.0, 3.0, 0.6), (-1.0, 0.7)), ((3, 3, 0), (1, -1))]
)
def test_the_ring(beam, cell):
    """The pixels where the clean beam is between two levels, in pairs."""
    image = _source((30, 40), shape=(61, 81), beam=beam, cell=cell)
    is_in_ring = (image < 0.5 ** (4 * 0.3**2)) & (image >= 0.5 ** (4 * 0.8**2))
    steps, mean, _ = module.make_ring(beam, cell)
    assert {(30 + l, 40 + m) for l, m in steps.tolist()} == set(  # noqa: E741
        map(tuple, np.argwhere(is_in_ring).tolist())
    )
    assert len(steps) == np.count_nonzero(is_in_ring)
    assert mean == pytest.approx(image[is_in_ring].mean())
    np.testing.assert_array_equal(steps, -steps[::-1])


def test_the_ring_of_a_wide_beam():
    """It has some of the pixels only, but the same mean, the integral over a round beam."""
    steps, mean, _ = module.make_ring((151.0, 115.0, 0.3), CELL)
    assert len(steps) < 200
    level = 0.5 ** (4 * np.square([0.3, 0.8]))
    expected = -np.diff(level) / (4 * np.log(2) * (0.8**2 - 0.3**2))
    assert mean == pytest.approx(expected.item(), rel=0.01)
    np.testing.assert_array_equal(steps, -steps[::-1])


@pytest.mark.parametrize("n_term", [1, 2])
@pytest.mark.parametrize(
    "width, measure",
    [
        ((0.0, 0.0), 1.0),
        ((1.0, 1.0), 0.64),
        ((1e6, 0.0), 0.57),  # a line that is narrower than the beam
        ((2.0, 2.0), 0.30),
        ((1e6, 1e6), 0.0),
    ],
)
def test_the_measure_of_a_point_source(width, measure, n_term, monkeypatch):
    """The numbers of its description, for sources of both signs, and beside a slope."""
    pixels = [(20, 25), (12, 43), (30, 8)]
    image = _source(pixels[0], width)
    if max(width) < 1e3:
        image = (
            image - 0.7 * _source(pixels[1], width) + 0.4 * _source(pixels[2], width)
        )
    else:
        del pixels[1:]
    slope = 0.01 * (np.arange(SHAPE[0]) - pixels[0][0])[:, None]
    ring = module.make_ring(BEAM, CELL)
    of_term = np.array([0.8, -0.6])[:n_term, None, None]
    # For small images one block holds all rows and all components. Here it holds two rows,
    # or two components.
    monkeypatch.setattr(module, "SCAN_BLOCK_ELEMENTS", 2 * SHAPE[1])
    for residual, known in ((image, pixels), (image + slope, pixels[:1])):
        model = np.zeros((n_term, *SHAPE))
        model[-1][tuple(np.transpose(known))] = 1e-9
        for smallest, expected in (
            (measure - 0.02, _flat(*known)),
            (measure + 0.02, []),
        ):
            monkeypatch.setattr(module, "_SMALLEST_MEASURE", smallest)
            found = module.point_source_pixels(
                of_term * residual, model, None, 1e-3, ring
            )
            assert sorted(found) == expected


@pytest.mark.parametrize(
    "width, is_point_source",
    [((0.5, 0.5), True), ((1.0, 1.0), False), ((1e6, 0.0), False)],
)
def test_which_sources_are_point_sources(width, is_point_source):
    """Neither one as wide as the beam nor a line that is narrower than the beam."""
    pixel = (20, 25)
    model = np.zeros((1, *SHAPE))
    model[0][pixel] = 1.0
    ring = module.make_ring(BEAM, CELL)
    residual = _source(pixel, width)[None]
    found = module.point_source_pixels(residual, model, None, 0.1, ring)
    assert found.tolist() == (_flat(pixel) if is_point_source else [])


@pytest.mark.parametrize("n_term", [1, 2])
@pytest.mark.parametrize("flux_of_component", [1e-9, 0.7, -0.5])
@pytest.mark.parametrize(
    "offset, is_at_centre",
    [
        ((0.36, 0.0), True),
        ((0.44, 0.0), False),
        ((0.0, -0.36), True),
        ((0.0, 0.44), False),
        ((-0.2, 0.16), True),
        ((0.25, -0.25), False),
    ],
)
def test_a_component_beside_its_source(offset, is_at_centre, flux_of_component, n_term):
    """The source is 0.4 pixels away at most. What the component has taken of its flux
    already does not change this, nor how wide a point source is."""
    pixel = (20, 25)
    model = np.zeros(SHAPE)
    model[pixel] = flux_of_component
    of_term = np.array([0.8, -0.6])[:n_term, None, None]
    for width in (1.0, 1.4):
        beam = BEAM * [width, width, 1.0]
        residual = _source(np.add(pixel, offset), beam=beam)
        residual -= flux_of_component * _source(pixel, beam=beam)
        ring = module.make_ring(BEAM, CELL, width=width)
        found = module.point_source_pixels(
            of_term * residual, of_term * model, None, 0.1, ring
        )
        assert found.tolist() == (_flat(pixel) if is_at_centre else [])


def test_each_component_is_judged_with_the_width_of_its_source():
    """In the second half of the image a point source is 1.4 times as wide as the clean beam.
    Beside a point each half has a source that is as wide as a point is there. The measure
    takes the width of the residual, and the distance that of the source with its
    component."""
    points, wide_sources = ((8, 12), (30, 12)), ((8, 40), (30, 40))
    residual, model, width = np.zeros((3, *SHAPE))
    for rows, factor, point, wide_source in zip(
        (slice(20), slice(20, 40)), (1.0, 1.4), points, wide_sources, strict=True
    ):
        beam = BEAM * [factor, factor, 1.0]
        both = _source(point, beam=beam) + _source(wide_source, (1.0, 1.0), beam=beam)
        residual[rows] = both[rows]
        width[rows] = factor
        model[point] = model[wide_source] = 1.0
    asked = []

    def ring_of(pixels, sources):
        asked.append((pixels, sources))
        return module.make_ring(BEAM, CELL, width=width.flat[pixels])

    for ring, expected in (
        (ring_of, points),
        (module.make_ring(BEAM, CELL), points[:1]),
    ):
        found = module.point_source_pixels(residual[None], model[None], None, 0.1, ring)
        assert sorted(found) == _flat(*expected)
    for (pixels, sources), image in zip(
        asked[1:], (residual, residual + model), strict=True
    ):
        np.testing.assert_array_equal(sources, [image.flat[pixels]])


@pytest.mark.parametrize(
    "pixel, other_end",
    [
        ((0, 25), np.s_[-6:]),
        ((39, 25), np.s_[:6]),
        ((20, 0), np.s_[:, -6:]),
        ((20, 51), np.s_[:, :6]),
        ((0, 0), np.s_[-6:, -6:]),
        ((0, 51), np.s_[-6:, :6]),
    ],
)
def test_a_component_at_the_edge(pixel, other_end, monkeypatch):
    """A point source has the measure 1 there, in a corner about 1, and even emission has 0.
    What is at the other end of the image does not count."""
    model = np.zeros((1, *SHAPE))
    model[0][pixel] = 1.0
    ring = module.make_ring(BEAM, CELL)
    error = 0.1 if pixel[0] == 0 and pixel[1] in (0, 51) else 1e-9
    for image, measure in ((_source(pixel), 1.0), (np.ones(SHAPE), 0.0)):
        for value in (0.0, 5.0, -5.0):
            residual = image[None].copy()
            residual[0][other_end] = value
            for smallest, expected in (
                (measure - error, _flat(pixel)),
                (measure + error, []),
            ):
                monkeypatch.setattr(module, "_SMALLEST_MEASURE", smallest)
                found = module.point_source_pixels(residual, model, None, 0.1, ring)
                assert found.tolist() == expected


def test_which_components_are_cleaned(monkeypatch):
    """All in the mask, if one of them is above the level, and none without a clean beam. The
    model is an image, or a list, in which a pixel can have no flux."""
    monkeypatch.setattr(module, "SCAN_BLOCK_ELEMENTS", 3 * SHAPE[1])
    pixels = [(20, 25), (12, 43), (30, 8)]
    residual, model = np.zeros((2, 1, *SHAPE))
    for pixel, flux in zip(pixels, (1.0, -0.7, 0.4), strict=True):
        residual[0] += flux * _source(pixel)
        model[0][pixel] = flux
    mask = np.ones(SHAPE, bool)
    mask[pixels[0]] = False
    ring = module.make_ring(BEAM, CELL)
    places = np.array(_flat(*pixels, (20, 26)))
    as_list = places, model.reshape(1, -1)[:, places]

    def found(threshold, ring=ring, mask=mask):
        of_image, of_list = (
            module.point_source_pixels(residual, components, mask, threshold, ring)
            for components in (model, as_list)
        )
        np.testing.assert_array_equal(of_image, of_list)
        return sorted(of_image)

    assert found(0.5) == _flat(*pixels[1:])
    assert found(0.8) == []
    assert found(0.8, mask=None) == _flat(*pixels)
    # The fit of the clean beam failed, or the beam is narrower than 1.25 pixels.
    for beam in ((np.nan,) * 3, (0.0, 0.0, 0.0), (1.2, 1.2, 0.0)):
        assert found(0.5, module.make_ring(beam, CELL)) == []


def test_extended_emission_above_the_level():
    """Neither it nor a source beside its component asks for a step at the point sources,
    which are all below the level."""
    residual, model = np.zeros((2, 1, *SHAPE))
    residual[0, :10] = 1.0
    residual[0] += _source((22.5, 10)) + 0.05 * _source((32, 40))
    model[0, [5, 22, 32], [25, 10, 40]] = 0.05
    ring = module.make_ring(BEAM, CELL)
    assert len(module.point_source_pixels(residual, model, None, 0.1, ring)) == 0
    found = module.point_source_pixels(residual, model, None, 0.01, ring)
    assert found.tolist() == _flat((32, 40))


def test_the_largest_residual(monkeypatch):
    rng = np.random.default_rng(1)
    residual = rng.normal(size=(3, *SHAPE)).astype(np.float32)
    mask = rng.random(SHAPE) > 0.9
    monkeypatch.setattr(module, "SCAN_BLOCK_ELEMENTS", 3 * SHAPE[1])
    for terms in (slice(1), slice(3)):
        size = np.sqrt(np.sum(residual[terms] ** 2, axis=0))
        for where in (None, mask, np.zeros(SHAPE)):
            inside = np.ones(SHAPE, bool) if where is None else where != 0
            expected = size[inside].max() if inside.any() else 0.0
            found = module.largest_residual(residual[terms], where)
            np.testing.assert_allclose(found, expected, rtol=1e-6)
    residual[0][5, 7] = np.nan
    mask[5, 7] = False
    assert np.isnan(module.largest_residual(residual, None))
    assert np.isfinite(module.largest_residual(residual, mask))


def _clean_exactly(residual, model, mask, steps):
    """Do what the steps ask for, with sources of one pixel and without sidelobes. Returns
    the pixels and the level of each."""
    asked = []
    for pixels, level in steps:
        asked.append((None if pixels is None else sorted(pixels), round(level, 6)))
        for pixel in np.flatnonzero(mask) if pixels is None else pixels:
            value = residual.flat[pixel]
            if abs(value) > level:
                model.flat[pixel] += value - np.sign(value) * level
                residual.flat[pixel] = np.sign(value) * level
    return asked


def test_the_steps_of_a_plane():
    """New sources down to 0.7 of the peak in the mask in each step, and the known ones
    after it."""
    a, b, c = (20, 25), (12, 45), (30, 4)
    residual, model = np.zeros((2, 1, *SHAPE))
    residual[0][a], residual[0][b], residual[0][c] = 1.0, -0.6, 0.05
    mask = np.ones(SHAPE, bool)
    mask[2, 2], residual[0][2, 2] = False, 9.0
    args = (residual, model, mask, 0.3, 0.1, module.make_ring(BEAM, CELL))

    def steps():
        return _clean_exactly(residual, model, mask, module.model_update_levels(*args))

    assert steps() == [
        (None, 0.7),
        (_flat(a), 0.1),
        (None, 0.42),
        (_flat(a, b), 0.1),
    ]
    # The next model update begins with the known sources. Nothing else is above its level.
    residual[0][a] = 0.2
    assert steps() == [(_flat(a, b), 0.1)]
    assert steps() == []
    # The last search ends at its level, not below it.
    residual[0][c] = 0.4
    assert steps() == [(None, 0.3), (_flat(a, b, c), 0.1)]
    residual[0][a], residual[0][c] = 0.2, np.nan
    assert steps() == []


def _psf():
    """The clean beam with sidelobes of 10 to 20 %, twice as large as the image."""
    along, across = _axes_of_beam(SHAPE, shape=(2 * SHAPE[0], 2 * SHAPE[1]))
    sidelobes = 0.2 * np.cos(1.9 * along) * np.cos(2.3 * across)
    return (0.8 * 0.5 ** (4 * (along**2 + across**2)) + sidelobes) * 0.5 ** (
        (along**2 + across**2) / 16
    )


def _at(psf, pixel):
    """The PSF with its peak at a pixel of the image."""
    return psf[
        tuple(slice(n - i, 2 * n - i) for n, i in zip(SHAPE, pixel, strict=True))
    ]


def _img_xds(residual, model, psf, beam, cell=CELL, mask=None):
    """An image cube with a sky model."""
    n_time, n_channel, n_polarization = residual.shape[:3]
    variables = {
        "SKY_RESIDUAL": (DIMS, residual),
        "SKY_MODEL": (DIMS, model),
        "PSF": (DIMS, np.broadcast_to(psf, residual.shape).copy()),
        "SIDELOBE": (DIMS[:3], np.full(residual.shape[:3], 0.2)),
        "BEAM": (
            (*DIMS[:3], "beam_params_label"),
            np.broadcast_to(beam, (*residual.shape[:3], 3)),
        ),
    }
    of_residual = {
        "sky": "SKY_RESIDUAL",
        "point_spread_function": "PSF",
        "max_sidelobe_point_spread_function": "SIDELOBE",
        "beam_fit_params_point_spread_function": "BEAM",
    }
    if mask is not None:
        variables["MASK"], of_residual["mask"] = (DIMS, mask), "MASK"
    return xr.Dataset(
        variables,
        coords={
            "time": np.arange(n_time, dtype=float),
            "frequency": 1e9 + np.arange(n_channel),
            "polarization": ["I", "Q"][:n_polarization],
            "l": cell[0] * np.arange(SHAPE[0]),
            "m": cell[1] * np.arange(SHAPE[1]),
        },
        attrs={"data_groups": {"residual": of_residual, "model": {"sky": "SKY_MODEL"}}},
    )


def test_every_plane_has_its_own_beam_and_levels():
    """Two times, three channels and two polarizations together against each alone."""
    rng = np.random.default_rng(5)
    shape = (2, 3, 2, *SHAPE)
    psf = _psf()
    residual, model = rng.normal(0.0, 1e-3, shape), np.zeros(shape)
    for plane in np.ndindex(shape[:3]):
        for flux in rng.uniform(0.3, 1.0, 5) * rng.choice([-1, 1], 5):
            pixel = tuple(rng.integers(3, np.array(SHAPE) - 3))
            residual[plane] += flux * _at(psf, pixel)
            model[plane][pixel] = rng.choice([0.0, flux])
    beam = np.tile(BEAM, (*shape[:3], 1))
    for plane in ((0, 0, 1), (0, 2, 0), (1, 1, 0), (1, 2, 1)):
        beam[plane] = np.nan
    limits = {
        "max_iter_per_cycle_updated": rng.integers(60, 200, shape[:3]),
        "threshold_per_cycle": rng.uniform(0.3, 0.6, shape[:3]),
        "refinement_threshold_per_cycle": rng.uniform(0.05, 0.2, shape[:3]),
    }
    codes = np.full(shape[:3], MODEL_UPDATE_THRESHOLD_PER_CYCLE)
    # No iterations, a pixel that is not a number, too few iterations, and a residual that is
    # below the level.
    limits["max_iter_per_cycle_updated"][0, 0, 0] = 0
    residual[1, 0, 1, 3, 3] = np.nan
    codes[0, 0, 0] = codes[1, 0, 1] = MODEL_UPDATE_CONTINUE
    limits["max_iter_per_cycle_updated"][0, 1, 1] = 5
    codes[0, 1, 1] = MODEL_UPDATE_MAX_ITER_PER_CYCLE
    limits["threshold_per_cycle"][1, 0, 0] = 2.0
    limits["refinement_threshold_per_cycle"][1, 0, 0] = 2.0
    params = {"gain": 0.3, "refinement_fraction": 0.1, "record_iteration_history": True}
    together = _img_xds(residual, model, psf[20:60, 26:78], beam)
    before = together.copy(deep=True)
    record = deconvolve(together, "hogbom", params | limits)

    for time, channel, polarization in np.ndindex(shape[:3]):
        one = np.s_[
            time : time + 1, channel : channel + 1, polarization : polarization + 1
        ]
        alone = before.isel(dict(zip(DIMS, one, strict=False))).copy(deep=True)
        of_plane = {name: limit[one] for name, limit in limits.items()}
        (expected,) = deconvolve(alone, "hogbom", params | of_plane).values()
        found = record[time, polarization, channel]
        np.testing.assert_equal(found, expected)
        for name in ("SKY_RESIDUAL", "SKY_MODEL"):
            np.testing.assert_array_equal(together[name][one], alone[name])
        (code,), (n_iter,) = found["model_update_stop_code"], found["iter_done"]
        assert code == codes[one]
        is_idle = (time, channel, polarization) in ((0, 0, 0), (1, 0, 0), (1, 0, 1))
        assert (n_iter == 0) == is_idle
        flux = np.sum(found["iteration_component_flux"][0])
        added = (together.SKY_MODEL - before.SKY_MODEL)[one].sum().item()
        assert flux == pytest.approx(added, abs=1e-6)
        assert found["refinement_fraction"] == 0.1


def test_the_axes_of_the_beam_in_deconvolve():
    """A ridge along a long beam is no point source. Across it, it would be one."""
    beam, cell, pixel = (10.0, 3.0, 0.6), (-1.0, 0.4), (20, 25)
    residual, model = np.zeros((2, 1, 1, 1, *SHAPE))
    residual[0, 0, 0] = 0.4 * _source(pixel, (6.0, 1.0), beam=beam, cell=cell)
    model[(0, 0, 0, *pixel)] = 1.0
    psf = _source((20, 26), beam=beam, cell=cell)
    levels = {"threshold_per_cycle": 0.5, "refinement_threshold_per_cycle": 0.1}
    for angle, is_cleaned in ((0.6, False), (-0.6, True)):
        image = residual.copy(), model.copy(), psf, (*beam[:2], angle), cell
        record = deconvolve(_img_xds(*image), "hogbom", {"gain": 0.3, **levels})
        assert (record[0, 0, 0]["iter_done"][0] > 0) == is_cleaned


def test_known_sources_are_cleaned_deeper():
    """What is left of the two sources above the level of the search is below 0.1 Jy, and
    the others are not in the model."""
    psf = _psf()
    residual = np.random.default_rng(3).normal(0.0, 1e-3, (1, 1, 1, *SHAPE))
    places = {(10, 12): 1.0, (25, 30): 0.7}
    for pixel, flux in {**places, (33, 9): -0.4, (8, 44): 0.2}.items():
        residual[0, 0, 0] += flux * _at(psf, pixel)
    model = np.zeros_like(residual)
    _in_levels(_hogbom(residual, psf, model), residual, model)
    assert set(zip(*np.nonzero(model[0, 0, 0]), strict=True)) == set(places)
    for pixel, flux in places.items():
        assert abs(residual[0, 0, 0][pixel]) <= 0.1
        assert abs(model[0, 0, 0][pixel] - flux) < 0.15


def test_a_component_beside_a_known_source_loses_its_flux():
    """The source has all of its flux at the right pixel, and nothing is above the level of the
    search. The deep step cleans both pixels."""
    psf, pixel, beside = _psf(), (20, 25), (20, 26)
    residual, model = np.zeros((2, 1, 1, 1, *SHAPE))
    model[0, 0, 0][pixel], model[0, 0, 0][beside] = 1.0, 0.45
    residual[0, 0, 0] = -0.45 * _at(psf, beside)
    _in_levels(_hogbom(residual, psf, model), residual, model)
    assert model[0, 0, 0][pixel] == pytest.approx(1.0, abs=0.02)
    assert abs(model[0, 0, 0][beside]) <= 0.1


def test_the_clean_box_of_a_search():
    """The search goes down from the peak in the box and in the mask."""
    psf = _psf()
    inside, outside, not_in_mask = (10, 40), (37, 20), (25, 25)
    for mask in (None, np.ones((1, 1, 1, *SHAPE), bool)):
        residual, model = np.zeros((2, 1, 1, 1, *SHAPE))
        residual[0, 0, 0] = _at(psf, inside)
        residual[(0, 0, 0, *outside)] = 9.0
        if mask is not None:
            residual[(0, 0, 0, *not_in_mask)] = 9.0
            mask[(0, 0, 0, *not_in_mask)] = False
        img_xds = _img_xds(residual, model, psf[20:60, 26:78], BEAM, mask=mask)
        params = {
            "gain": 0.3,
            "clean_box": (15, 45, 5, 35),  # along m and l
            "threshold_per_cycle": 0.5,
            "refinement_threshold_per_cycle": 0.1,
        }
        deconvolve(img_xds, "hogbom", params)
        assert set(zip(*np.nonzero(model[0, 0, 0]), strict=True)) == {inside}
        assert abs(residual[0, 0, 0][inside]) <= 0.1


def test_the_second_level_needs_the_clean_beam():
    residual, model = np.ones((2, 1, 1, 1, *SHAPE))
    img_xds = _img_xds(residual, model, np.ones(SHAPE), BEAM)
    del img_xds.data_groups["residual"]["beam_fit_params_point_spread_function"]
    with pytest.raises(ValueError, match="beam_fit_params_point_spread_function"):
        deconvolve(img_xds, "hogbom", {"refinement_threshold_per_cycle": 0.1})


def _hogbom(residual, psf, model, codes=None):
    """``clean`` for ``model_update_in_levels``. It adds the stop code of each call for the
    first plane to ``codes``."""

    def clean(mask_cube, max_iter_per_cycle_updated, threshold_per_cycle):
        results = DECONVOLVERS["hogbom"].deconvolve(
            residual_cube=residual,
            psf_cube=np.tile(psf, (*residual.shape[:3], 1, 1)),
            model_cube=model,
            deconvolve_params={
                "gain": 0.3,
                "max_iter_divergence": 1,
                "max_iter_per_cycle_updated": max_iter_per_cycle_updated,
                "threshold_per_cycle": threshold_per_cycle,
            },
            mask_cube=mask_cube,
        )
        if codes is not None:
            codes.append(results["stop_code"].flat[0])
        return results

    return clean


def _in_levels(clean, residual, model, max_iter=1000):
    """A model update down to 0.5 and 0.1 Jy, with one beam for all planes."""
    planes = residual.shape[:3]
    return module.model_update_in_levels(
        clean,
        residual[:, :, :, None],
        model[:, :, :, None],
        None,
        np.full(planes, max_iter),
        np.full(planes, 0.5),
        np.full(planes, 0.1),
        lambda *plane: module.make_ring(BEAM, CELL),
    )


def test_a_step_at_known_sources_that_diverges_ends_only_itself():
    """A residual at one of 25 components side by side is no source. Less of it is more at
    the others, and the deconvolver stops. The search after it still finds a source."""
    psf = _psf()
    residual, model = np.zeros((2, 1, 1, 1, *SHAPE))
    box = np.s_[0, 0, 0, 10:15, 10:15]
    residual[box], model[box] = -0.02, 1.0
    residual[0, 0, 0, 12, 12] = 0.45
    residual[0, 0, 0] += _at(psf, (33, 40))
    codes = []
    results = _in_levels(_hogbom(residual, psf, model, codes), residual, model)
    assert codes[0] == MODEL_UPDATE_DIVERGENCE
    assert model[0, 0, 0, 33, 40] > 0.7
    assert results["stop_code"].item() == MODEL_UPDATE_THRESHOLD_PER_CYCLE
    assert not results["diverged"].item()


@pytest.mark.parametrize(
    "peak, max_iter, limits, code",
    [
        (1.0, 9, [5, 4], MODEL_UPDATE_MAX_ITER_PER_CYCLE),
        (1.0, 1, [1], MODEL_UPDATE_MAX_ITER_PER_CYCLE),
        # No residual is above the level of the search.
        (0.3, 9, [5], MODEL_UPDATE_THRESHOLD_PER_CYCLE),
    ],
)
def test_known_sources_leave_iterations_for_the_search(peak, max_iter, limits, code):
    """They get half of those that are left, also if they could use all."""
    asked = []

    def clean(mask_cube, max_iter_per_cycle_updated, threshold_per_cycle):
        asked.append(max_iter_per_cycle_updated.item())
        return {
            "iterations_performed": np.array(max_iter_per_cycle_updated),
            "stop_code": np.full((1, 1, 1), MODEL_UPDATE_MAX_ITER_PER_CYCLE),
        }

    residual, model = np.zeros((2, 1, 1, 1, *SHAPE))
    residual[0, 0, 0] = peak * _source((20, 25))
    model[0, 0, 0, 20, 25] = 1.0
    results = _in_levels(clean, residual, model, max_iter)
    assert asked == limits
    assert results["iterations_performed"].item() == sum(limits)
    assert results["stop_code"].item() == code


def test_a_search_that_diverges_ends_the_plane():
    """Also one that does nothing. The other plane goes on."""
    asked = []

    def clean(mask_cube, max_iter_per_cycle_updated, threshold_per_cycle):
        asked.append(np.array(max_iter_per_cycle_updated)[0, 0].tolist())
        is_first = len(asked) == 1
        n_iter = np.where(max_iter_per_cycle_updated > 0, 1, 0)
        n_iter[0, 0, 1] *= not is_first
        stop_code = np.where(n_iter > 0, MODEL_UPDATE_THRESHOLD_PER_CYCLE, 0)
        if is_first:
            stop_code[0, 0, 0] = MODEL_UPDATE_DIVERGENCE
        return {"iterations_performed": n_iter, "stop_code": stop_code}

    residual = np.zeros((1, 1, 3, *SHAPE))
    residual[..., 5, 5] = 1.0
    results = _in_levels(clean, residual, np.zeros_like(residual), 9)
    assert asked == [[9, 9, 9], [0, 0, 8]]
    assert results["stop_code"][0, 0].tolist() == [
        MODEL_UPDATE_DIVERGENCE,
        MODEL_UPDATE_CONTINUE,
        MODEL_UPDATE_THRESHOLD_PER_CYCLE,
    ]
    assert results["diverged"][0, 0].tolist() == [True, False, False]
    assert results["iterations_performed"][0, 0].tolist() == [1, 0, 2]
