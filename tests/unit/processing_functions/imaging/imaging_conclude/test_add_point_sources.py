"""The listed point sources in the restored images, with the pole inside of the image."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.imaging_conclude.primary_beam_correction import (
    correct_sky_by_primary_beam,
)
from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    restore_image,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    make_point_source_list,
    set_point_sources_of_channel,
)
from tests.unit.processing_functions.imaging import exact_small_field as field

DIMS = ("time", "frequency", "polarization", "l", "m")
CENTER = (1.0, np.pi / 2 - 1.6 * field.ARCMIN)
STOKES = "IQUV"
RESTORED, CORRECTED = "SKY_RESTORED", "SKY_RESTORED_PRIMARY_BEAM_CORRECTED"
# Major and minor axis (pixels) and position angle (rad) of the beam of each channel.
BEAMS = ((7.0, 3.5, 0.6), (5.0, 4.0, -1.1))
# Place in pixels and Stokes parameters of the sources of each channel. The third one is
# near the edge of the image, and the fourth one outside of it.
SOURCES = (
    [
        ((25.4, 36.3), (2.0, -0.15, 0.1, -0.05)),
        ((20.0, 11.0), (0.5, 0.05, 0.02, 0.04)),
        ((46.8, 60.5), (1.0, 0.1, 0.2, 0.0)),
        ((30.0, -0.7), (9.0, 1.0, 1.0, 1.0)),
    ],
    [((12.7, 40.5), (1.5, 0.2, 0.0, -0.1))],
)


def _primary_beam(channel, i_l, i_m):
    distance = (i_l - 24) ** 2 + (i_m - 32) ** 2
    return 1.0 - (3e-4 + 1e-4 * channel) * distance


def _image(dtype):
    """An image before the restore, with a residual of random values and an empty list."""
    img_xds = field.empty_image(list(STOKES), CENTER, (2.9e9, 3.1e9))
    pixels = np.indices(field.IMAGE_SIZE)
    beam = np.array([[_primary_beam(channel, *pixels)] * 4 for channel in (0, 1)])
    residual = np.random.default_rng(3).normal(size=(1, 2, 4, *field.IMAGE_SIZE))
    img_xds["PRIMARY_BEAM"] = (DIMS, beam[None].astype(dtype))
    img_xds["SKY_RESIDUAL"] = (
        DIMS,
        residual.astype(dtype),
        {
            "type": "sky",
            "sky_convention": "flat_noise",
            "linear_polarization_axis": "m",
        },
    )
    fits = np.array(BEAMS)[None, :, None] * [field.CELL, field.CELL, 1.0]
    img_xds["BEAM_FIT_PARAMS"] = (
        (*DIMS[:3], "beam_params_label"),
        np.repeat(fits, 4, axis=2),
    )
    img_xds.attrs["data_groups"] = {
        "residual": {
            "sky": "SKY_RESIDUAL",
            "primary_beam": "PRIMARY_BEAM",
            "beam_fit_params_point_spread_function": "BEAM_FIT_PARAMS",
        }
    }
    make_point_source_list(img_xds, 5)
    return img_xds


def _set_list(img_xds, sources_of_channels):
    for channel, sources in enumerate(sources_of_channels):
        places, flux = zip(*sources, strict=True)
        ra_dec = [field.source_ra_dec(CENTER, place) for place in places]
        set_point_sources_of_channel(
            img_xds, (0, channel), PointSources(np.array(flux), np.array(ra_dec))
        )


def _on_axis(place, flux):
    """The Stokes parameters with Q and U relative to the axis m of the image."""
    i, q, u, v = flux
    linear = (q + 1j * u) * np.exp(-2j * field.angle_of_axis_m_at(CENTER, place))
    return np.array([i, linear.real, linear.imag, v])


@pytest.mark.parametrize("dtype, tolerance", [("f4", 1e-6), ("f8", 1e-12)])
@pytest.mark.parametrize("output", ["both", "primary_beam_corrected"])
def test_each_source_is_the_beam_at_its_exact_place(dtype, tolerance, output):
    given, img_xds = _image(dtype), _image(dtype)
    _set_list(img_xds, SOURCES)
    for image in (given, img_xds):
        # The corners of the corrected image are below this limit. The model of an image
        # that is not kept becomes the restored one.
        restore_image(
            image, restoration_output=output, primary_beam_limit=0.6, consume_model=True
        )
        assert ("SKY_MODEL" in image) == (output != "both")
    expected = {
        name: np.zeros((2, 4, *field.IMAGE_SIZE)) for name in (RESTORED, CORRECTED)
    }
    i_l, i_m = np.indices(field.IMAGE_SIZE)
    for channel, sources in enumerate(SOURCES):
        major, minor, angle = BEAMS[channel]
        for (x, y), flux in sources[:3]:
            # The right ascension grows to the left, and the angle through east.
            east, north = -(i_l - x), i_m - y
            along = (east * np.sin(angle) + north * np.cos(angle)) / major
            across = (east * np.cos(angle) - north * np.sin(angle)) / minor
            image = np.multiply.outer(
                _on_axis((x, y), flux),
                np.exp(-4.0 * np.log(2.0) * (along**2 + across**2)),
            )
            expected[CORRECTED][channel] += image
            expected[RESTORED][channel] += _primary_beam(channel, x, y) * image
    names = [CORRECTED] if output == "primary_beam_corrected" else [RESTORED, CORRECTED]
    for name in names:
        added = img_xds[name].values[0].astype("f8") - given[name].values[0]
        is_blank = np.isnan(given[name].values[0])
        assert is_blank.any() == (name == CORRECTED)
        np.testing.assert_array_equal(np.isnan(added), is_blank)
        np.testing.assert_allclose(
            np.where(is_blank, 0.0, added),
            np.where(is_blank, 0.0, expected[name]),
            rtol=0,
            atol=tolerance,
        )
    changed = {n for n in given.data_vars if not img_xds[n].identical(given[n])}
    assert changed == {*names, "POINT_SOURCE_FLUX", "POINT_SOURCE_RA_DEC"}


@pytest.mark.parametrize("beam", [None, [8.0 * field.CELL, 7.5 * field.CELL, 0.3]])
@pytest.mark.parametrize("has_fit", [True, False])
def test_a_source_at_the_centre_of_a_pixel_is_that_of_the_restore(beam, has_fit):
    """Also with a given beam. A channel without any beam stays as it is. To 1e-10: that
    much of a beam comes back at the opposite edge in the restore."""
    options = {"restoration_output": "both", "primary_beam_limit": 0.6}
    options["restoring_beam"] = beam
    pixels = [((20, 11), (0.5, 0.05, 0.02, 0.04)), ((26, 35), (2.0, -0.15, 0.1, -0.05))]
    img_xds, on_pixels, without = (_image("f8") for _ in range(3))
    _set_list(img_xds, [pixels, pixels[:1]])
    for channel, sources in enumerate([pixels, pixels[:1]]):
        for pixel, flux in sources:
            on_pixels.SKY_MODEL.values[(0, channel, slice(None), *pixel)] = (
                _primary_beam(channel, *pixel) * _on_axis(pixel, flux)
            )
    for image in (img_xds, on_pixels, without):
        if not has_fit:
            image.BEAM_FIT_PARAMS.values[0, 1] = np.nan
        restore_image(image, **options)
    for name in (RESTORED, CORRECTED):
        for channel, has_beam in enumerate([True, has_fit or beam is not None]):
            expected = (on_pixels if has_beam else without)[name][0, channel]
            image = img_xds[name][0, channel]
            np.testing.assert_allclose(image, expected, rtol=0, atol=1e-10)
            assert image.equals(without[name][0, channel]) != has_beam


def test_a_finished_image_that_is_restored_again():
    """It keeps its images. Q and U refer to north by then, which has another direction at
    each pixel around the pole, so their last digit can change."""
    sources = [
        ((25.4, 36.3), (2.0, 0.3, 0.1, 0.05)),
        ((12.7, 45.5), (0.5, -0.1, 0.0, 0.0)),
    ]
    finished, _, _ = field.image(
        [field.observe(sources=sources, center=CENTER)],
        center=CENTER,
        cycle_controls={"threshold": 1e-5},
        image_data_variables_keep=["sky_residual", "sky_model", "primary_beam"],
    )
    again, corrected = finished.copy(deep=True), finished.copy(deep=True)
    options = {"primary_beam_limit": 0.05}
    restore_image(again, restoration_output="both", **options)
    correct_sky_by_primary_beam(corrected, **options)
    for image, name in ((again, RESTORED), (again, CORRECTED), (corrected, CORRECTED)):
        assert image[name].attrs == finished[name].attrs
        i_and_v = {"polarization": ["I", "V"]}
        assert image[name].sel(i_and_v).equals(finished[name].sel(i_and_v))
        np.testing.assert_allclose(image[name], finished[name], rtol=0, atol=1e-15)
