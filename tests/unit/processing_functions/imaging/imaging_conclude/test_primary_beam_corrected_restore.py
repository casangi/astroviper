"""The corrected restored image against the sky it should be.

The model is a set of point sources times the primary beam, the residual is
zero. The corrected image is then the sky convolved with the clean beam: a sum
of Gaussians, which the tests evaluate from their formula.
"""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    restore_continuum_image,
    restore_image,
)

SIZE = 128
CELL = 1e-5
CLEAN_BEAM = (6 * CELL, 4 * CELL, 0.4)
TARGET_BEAM = (9 * CELL, 7 * CELL, 0.9)
ALPHA = -0.7
SOURCES = ((64, 64), (90, 64), (40, 45), (64, 95))
FREQUENCIES = np.array([0.9, 1.0, 1.1])
L = (SIZE // 2 - np.arange(SIZE)) * CELL
M = -L
IMAGE_DIMS = ("polarization", "l", "m")


def _primary_beam(frequency):
    """A Gaussian power beam of 60 pixels at frequency 1, narrower above it."""
    radius = np.hypot(*np.meshgrid(L, M, indexing="ij")) / (60 * CELL)
    return np.exp(-4 * np.log(2) * (radius * frequency) ** 2)


# Use a sampled gain so the reference-frequency plane contains pixels exactly at the cutoff.
LIMIT = _primary_beam(1.0)[SIZE // 2, SIZE // 2 + 45]


def _sky(beam):
    """The sources, with a peak of 1, convolved with ``beam``."""
    major, minor, angle = beam
    image = np.zeros((SIZE, SIZE))
    for i, j in SOURCES:
        dl, dm = np.meshgrid(L - L[i], M - M[j], indexing="ij")
        along = dl * np.sin(angle) + dm * np.cos(angle)
        across = dl * np.cos(angle) - dm * np.sin(angle)
        image += np.exp(-4 * np.log(2) * ((along / major) ** 2 + (across / minor) ** 2))
    return image


def _image(axis, values, model_planes, beam_frequencies, beam_taylor=None):
    """Image of a model that is ``model_planes`` at the sources."""
    model = np.zeros((1, len(model_planes), 1, SIZE, SIZE))
    at = tuple(np.transpose(SOURCES))
    for plane, values_everywhere in enumerate(model_planes):
        model[(0, plane, 0, *at)] = values_everywhere[at]
    planes = ("time", axis, *IMAGE_DIMS)
    primary_beam = np.stack([_primary_beam(f) for f in beam_frequencies])
    img_xds = xr.Dataset(
        {
            "SKY_MODEL": (planes, model),
            "SKY_RESIDUAL": (planes, np.zeros_like(model)),
            "PRIMARY_BEAM": (
                ("time", "frequency", *IMAGE_DIMS),
                primary_beam[None, :, None],
            ),
            "POINT_SPREAD_FUNCTION": (
                ("time", "frequency", *IMAGE_DIMS),
                np.ones((1, len(beam_frequencies), 1, SIZE, SIZE)),
            ),
            "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION": (
                ("time", "frequency", "polarization", "beam_params"),
                np.tile(CLEAN_BEAM, (1, len(beam_frequencies), 1, 1)),
            ),
        },
        coords={
            "time": [0.0],
            axis: values,
            "polarization": ["I"],
            "l": L,
            "m": M,
            "beam_params": ["major", "minor", "pa"],
        },
    )
    residual = {
        "sky": "SKY_RESIDUAL",
        "primary_beam": "PRIMARY_BEAM",
        "point_spread_function": "POINT_SPREAD_FUNCTION",
        "beam_fit_params_point_spread_function": (
            "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
        ),
    }
    if beam_taylor is not None:
        img_xds["PRIMARY_BEAM_TAYLOR"] = planes, beam_taylor[None, :, None]
        residual["primary_beam_taylor"] = "PRIMARY_BEAM_TAYLOR"
    if beam_taylor is not None:
        img_xds = img_xds.assign_coords(frequency=beam_frequencies)
        img_xds.attrs["reference_frequency"] = beam_frequencies[0]
    img_xds.attrs["data_groups"] = {
        "residual": residual,
        "model": {"sky": "SKY_MODEL"},
    }
    return img_xds


@pytest.mark.parametrize("target", [None, TARGET_BEAM])
def test_the_corrected_cube_is_the_sky_convolved_with_the_beam(target):
    spectrum = FREQUENCIES**ALPHA
    beams = [_primary_beam(f) for f in FREQUENCIES]
    img_xds = _image(
        "frequency",
        FREQUENCIES,
        [flux * beam for flux, beam in zip(spectrum, beams, strict=True)],
        FREQUENCIES,
    )
    restore_image(
        img_xds,
        primary_beam_limit=LIMIT,
        restoration_output="both",
        restoring_beam=target,
    )
    sky = _sky(target or CLEAN_BEAM)
    for channel, (flux, beam) in enumerate(zip(spectrum, beams, strict=True)):
        inside = np.isfinite(beam) & (beam > LIMIT)
        corrected = img_xds.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.values[0, channel, 0]
        np.testing.assert_allclose(corrected[inside], flux * sky[inside], atol=1e-12)
        assert np.isnan(corrected[~inside]).all()
        # a division after the convolution is wrong beside each source
        divided = img_xds.SKY_RESTORED.values[0, channel, 0] / beam
        assert np.abs(divided - flux * sky)[inside].max() > 0.02


@pytest.mark.parametrize("target", [None, TARGET_BEAM])
@pytest.mark.parametrize("continuum_mode", ["mvc", "mfs"])
def test_the_corrected_continuum_is_the_sky_and_its_spectrum(continuum_mode, target):
    beam = _primary_beam(1.0)
    if continuum_mode == "mvc":
        # the common primary beam scales each Taylor term
        beam_taylor = np.stack([beam, 2 * beam * np.log(beam)])
        model = [beam, ALPHA * beam]
    else:
        # the Taylor polynomial of the beam times that of the sky, with
        # dP/dv = 2 P log(P) at frequency 1
        beam_taylor = np.stack([beam, 2 * beam * np.log(beam)])
        model = [beam, ALPHA * beam + beam_taylor[1]]
    img_xds = _image("taylor_term", [0, 1], model, [1.0], beam_taylor)
    restore_continuum_image(
        img_xds,
        primary_beam_limit=LIMIT,
        restoration_output="both",
        continuum_mode=continuum_mode,
        restoring_beam=target,
    )
    sky = _sky(target or CLEAN_BEAM)
    inside = np.isfinite(beam) & (beam > LIMIT)
    corrected = img_xds.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.values[0, :, 0]
    np.testing.assert_allclose(corrected[0][inside], sky[inside], atol=1e-12)
    np.testing.assert_allclose(corrected[1][inside], ALPHA * sky[inside], atol=1e-12)
    assert np.isnan(corrected[:, ~inside]).all()
    bright = inside & (sky > 0.01)
    from astroviper.processing_functions.image_analysis import spectral_products

    analyzed = spectral_products(
        img_xds, "primary_beam_corrected_restored", products=("ALPHA",)
    )
    np.testing.assert_allclose(analyzed.ALPHA.values[0, 0, 0][bright], ALPHA, rtol=1e-9)
    divided = img_xds.SKY_RESTORED.values[0, 0, 0] / beam
    assert np.abs(divided - sky)[inside].max() > 0.02
