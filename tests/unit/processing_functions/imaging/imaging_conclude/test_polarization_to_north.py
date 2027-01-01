"""The turn of Q and U from the axis ``m`` of an image to north, against great circles."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.imaging_conclude import (
    polarization_to_north,
)
from astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north import (
    turn_linear_polarization,
    turn_polarization_to_north,
)
from tests.unit.processing_functions.imaging import exact_small_field as field

DIMS = ("time", "frequency", "polarization", "l", "m")
CENTER = (1.0, np.pi / 2 - 1.6 * field.ARCMIN)  # the pole is inside of the image
NAMES = ("SKY_RESIDUAL", "SKY_RESTORED", "SKY_RESTORED_PRIMARY_BEAM_CORRECTED")


@pytest.fixture
def make_image(monkeypatch):
    """Images of two channels with random values, in blocks of 5 rows."""
    monkeypatch.setattr(polarization_to_north, "_BLOCK_PIXELS", 5 * 64)

    def make(stokes):
        img_xds = field.empty_image(list(stokes), CENTER, (2.9e9, 3.1e9))
        rng = np.random.default_rng(8)
        shape = tuple(img_xds.sizes[name] for name in DIMS)
        for name in NAMES:
            img_xds[name] = (DIMS, rng.normal(size=shape).astype(np.float32))
        img_xds.SKY_RESTORED_PRIMARY_BEAM_CORRECTED.values[..., :3, 2] = np.nan
        img_xds.attrs["data_groups"] = {
            "residual": {"sky": "SKY_RESIDUAL"},
            # The restore of an image that is not kept drops it.
            "model": {"sky": "SKY_MODEL"},
            "restored": {
                "sky": "SKY_RESTORED",
                "sky_primary_beam_corrected": "SKY_RESTORED_PRIMARY_BEAM_CORRECTED",
            },
        }
        return img_xds

    return make


def test_every_image_is_turned_once(make_image):
    img_xds = make_image("IQUV")
    # An image with two roles.
    img_xds.attrs["data_groups"]["other"] = {"sky": "SKY_RESTORED"}
    before = img_xds.copy(deep=True)
    buffers = {name: img_xds[name].values for name in NAMES}
    turn_polarization_to_north(
        img_xds,
        ("residual", "model", "restored", "other"),
        processing_function_threads=2,
    )
    to_north = np.exp(2j * field.angle_of_axis_m(CENTER))
    assert to_north.real.min() < -0.99 and to_north.real.max() > 0.99
    for name in NAMES:
        image, given = img_xds[name].values, before[name].values
        assert image is buffers[name] and image.dtype == np.float32
        linear = (given[:, :, 1] + 1j * given[:, :, 2]) * to_north
        np.testing.assert_allclose(image[:, :, 1], linear.real, atol=1e-6)
        np.testing.assert_allclose(image[:, :, 2], linear.imag, atol=1e-6)
        np.testing.assert_array_equal(image[:, :, [0, 3]], given[:, :, [0, 3]])
    assert np.isnan(img_xds[NAMES[2]].values).sum() == 2 * 4 * 3


def test_all_taylor_terms_are_turned_by_the_same_angle(make_image):
    """Also in the second restored image of a continuum image."""
    cube_xds = make_image("IQUV")
    names = {
        "SKY_RESTORED": "SKY_RESTORED_FLAT_NOISE",
        NAMES[2]: "SKY_RESTORED_FLAT_SKY",
    }
    img_xds = cube_xds.rename_vars(names).rename_dims(frequency="taylor_term")
    img_xds.attrs["data_groups"] = {
        "residual": {"sky": "SKY_RESIDUAL"},
        "restored": dict(zip(("sky", "sky_flat_sky"), names.values(), strict=True)),
    }
    turn_polarization_to_north(cube_xds)
    turn_polarization_to_north(img_xds)
    for name in NAMES:
        found = img_xds[names.get(name, name)]
        assert found.dims == ("time", "taylor_term", "polarization", "l", "m")
        np.testing.assert_array_equal(found.values, cube_xds[name].values)


def test_images_without_u_or_without_q(make_image):
    img_xds = make_image("IQ")
    before = img_xds.copy(deep=True)
    turn_polarization_to_north(img_xds, ["residual"])
    np.testing.assert_allclose(
        img_xds.SKY_RESIDUAL[0, :, 1],
        before.SKY_RESIDUAL[0, :, 1] * np.cos(2.0 * field.angle_of_axis_m(CENTER)),
        atol=1e-6,
    )
    assert img_xds.SKY_RESIDUAL[0, :, 0].equals(before.SKY_RESIDUAL[0, :, 0])
    assert img_xds.SKY_RESTORED.equals(before.SKY_RESTORED)
    img_xds = make_image("IV")
    before = img_xds.copy(deep=True)
    turn_polarization_to_north(img_xds)
    assert img_xds.equals(before)


def test_the_turn_back(make_image):
    img_xds = make_image("IQUV")
    image = img_xds.SKY_RESIDUAL.values.astype(np.float64)
    before = image.copy()
    axes = img_xds.l.values, img_xds.m.values, np.array(CENTER)
    turn_linear_polarization([image], list("IQUV"), *axes)
    assert np.abs(image - before).max() > 1.0
    turn_linear_polarization([image], list("IQUV"), *axes, to_north=False)
    np.testing.assert_allclose(image, before, atol=1e-14)
