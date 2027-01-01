"""Components beside point sources that are drawn by hand, as their main lobes."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.model_update import (
    merge_components as module,
)
from tests.unit.processing_functions.imaging.model_update.test_model_update_levels import (
    SHAPE,
    _source,
)

# In pixels and radians.
BEAM = np.array([6.7, 5.0, 0.5])
CELL = np.array([-1.0, 1.0])
WIDTH = 1.2
FLUX = np.array([1.0, -0.3])


def merge(sources, components, mask=None, beam=BEAM, fitted_beam=None):
    """The components ``{pixel: [term]}`` that change, from the ``sources`` ``{place:
    [term]}`` and the components that stand for them in the sky model. Both have the main lobe
    of a source that is as wide as a point is in these images."""
    residual = np.zeros((2, *SHAPE), np.float32)
    for of_all, sign in ((sources, 1), (components, -1)):
        for place, flux in of_all.items():
            lobe = _source(place, beam=beam * [WIDTH, WIDTH, 1.0])
            residual += sign * np.multiply.outer(flux, lobe)
    places = sorted(components)
    where, change = module.merge_components(
        residual,
        np.ravel_multi_index(np.transpose(places), SHAPE),
        np.transpose([components[place] for place in places]),
        np.ones(SHAPE, bool) if mask is None else mask,
        beam if fitted_beam is None else fitted_beam,
        CELL,
        lambda pixels, sources: np.full(len(pixels), WIDTH),
    )
    assert np.all(np.diff(where) > 0)
    changed = zip(*np.divmod(where, SHAPE[1]), strict=True)
    return {
        (int(row), int(column)): components.get((row, column), 0.0) + of_pixel
        for (row, column), of_pixel in zip(changed, change, strict=True)
    }


@pytest.mark.parametrize("n_at_once", [2, 100])
@pytest.mark.parametrize(
    "pixel, steps",
    [
        ((20, 25), [(0, 1)]),
        ((20, 25), [(0, 0), (1, -1)]),
        ((20, 25), [(0, 2), (-1, 0), (1, 1), (0, 0)]),
        ((0, 25), [(0, 1), (1, 0)]),
        ((39, 51), [(-1, 0), (-1, -1)]),
    ],
)
def test_the_flux_goes_to_the_pixel_of_the_source(pixel, steps, n_at_once, monkeypatch):
    """The components have parts of it with other spectra. Another source has its component
    at the right pixel, and there nothing changes."""
    monkeypatch.setattr(module, "_N_AT_ONCE", n_at_once)
    parts = [np.array([0.4, -0.2]), np.array([0.3, 0.1]), np.array([-0.1, 0.1])]
    components = {
        tuple(np.add(pixel, step)): part
        for step, part in zip(steps, [*parts, np.array([0.2, 0.0])], strict=False)
    }
    other = (10, 8)
    changed = merge({pixel: FLUX, other: FLUX}, {**components, other: 0.9 * FLUX})
    assert set(changed) == {pixel, *components}
    np.testing.assert_allclose(changed.pop(pixel), FLUX, atol=1e-6)
    assert not np.any(list(changed.values()))


@pytest.mark.parametrize(
    "axes, step, is_near",
    [
        ((9.0, 4.0), (0, 4), True),
        ((9.0, 4.0), (-1, 3), True),
        ((9.0, 4.0), (0, 5), False),
        ((9.0, 4.0), (3, 0), False),
        ((3.4, 2.4), (1, 1), True),
        ((3.4, 2.4), (0, 2), False),
    ],
)
def test_components_are_up_to_half_a_width_away(axes, step, is_near):
    """A field that is low above the horizon has a long clean beam, and side lobes move the peak
    of a source farther along its major axis. All eight pixels around one are near."""
    pixel = 20, 25
    beside = tuple(np.add(pixel, step))
    changed = merge({pixel: FLUX}, {beside: 0.5 * FLUX}, beam=np.array([*axes, 0.0]))
    assert set(changed) == ({pixel, beside} if is_near else set())


def test_components_that_stay():
    """A component at the right pixel gets no flux here. More than four components near each
    other are extended emission. A source that is as wide as the beam is no point, and one
    outside of the mask has no pixel."""
    pixel = 20, 25
    source = {pixel: FLUX}
    beside = {
        (20 + i, 25 + j): 0.2 * FLUX for i, j in ((0, 1), (1, 0), (-1, 0), (0, -1))
    }
    assert set(merge(source, beside)) == {pixel, *beside}
    assert not merge(source, {pixel: 0.5 * FLUX})
    assert not merge(source, {**beside, (24, 26): 1e-6 * FLUX})
    assert not merge(source, beside, fitted_beam=np.full(3, np.nan))
    mask = np.ones(SHAPE, bool)
    mask[pixel] = False
    assert not merge(source, beside, mask)
    row, column = np.indices((7, 7)).reshape(2, -1)
    weight = 0.5 ** (((row - 3) ** 2 + (column - 3) ** 2) / 4)
    wide = {
        (17 + i, 22 + j): FLUX * w / weight.sum()
        for i, j, w in zip(row, column, weight, strict=True)
    }
    assert not merge(wide, beside)


@pytest.mark.parametrize("offset", [0.3, 0.5])
def test_a_source_between_two_pixels_keeps_its_two_components(offset):
    """They leave 1 to 2 per cent of it, and one component would leave 5 or more."""
    components = {(20, 25): (1.0 - offset) * FLUX, (20, 26): offset * FLUX}
    assert not merge({(20, 25 + offset): FLUX}, components)


def test_what_stands_near_a_source_that_changes_waits():
    """Two sources with a component beside each, and one between them that is less than one
    width away from both. Only the brighter one gets its flux in this model update."""
    bright, faint = (20, 20), (20, 31)
    sources = {bright: FLUX, faint: 0.8 * FLUX}
    beside_bright, beside_faint, between = (20, 21), (20, 30), (20, 25)
    components = {beside_bright: 0.6 * FLUX, beside_faint: 0.5 * FLUX}
    assert set(merge(sources, components)) == {bright, faint, *components}
    components[between] = 0.01 * FLUX
    assert set(merge(sources, components)) == {bright, beside_bright}
