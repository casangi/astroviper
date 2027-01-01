"""The restored Taylor terms of an image with beam models, for a residual and a model made by
hand."""

import itertools

import numpy as np
import pytest

from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    restore_continuum_image,
)
from astroviper.processing_functions.imaging.imaging_conclude.restore_taylor_sky import (
    restore_taylor_sky,
)
from astroviper.processing_functions.imaging.imaging_conclude.spectral_index import (
    make_spectral_index,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    taylor_factor,
    turn_taylor_residual,
)
from tests.unit.processing_functions.imaging.normalization.test_taylor_normalization import (
    REFERENCE_FREQUENCY,
    _normalization,
    _sums,
    _taylor_image,
)

N_TERMS = 3
SOURCE = (9, 14)
CELL = 1e-4
AXES = -(np.arange(20) - 10) * CELL, (np.arange(24) - 8) * CELL
# Full widths at half maximum along m and l, in rad.
BEAM = 8 * CELL, 5 * CELL
# The number of Taylor terms that are good enough: 1 and 2 in the first columns.
N_GOOD_TERMS = np.full((20, 24), N_TERMS)
N_GOOD_TERMS[:, :4], N_GOOD_TERMS[:, 4:11] = 1, 2


def source_at_its_pixel(major, minor, pixel=SOURCE):
    """1 Jy at this pixel with this beam along ``m`` and ``l``."""
    l, m = np.meshgrid(*AXES, indexing="ij")  # noqa: E741
    l = (l - l[pixel]) / minor  # noqa: E741
    m = (m - m[pixel]) / major
    return np.exp(-4.0 * np.log(2.0) * (l**2 + m**2))


@pytest.fixture
def image():
    """With flux densities in all pixels that the model does not have."""
    left = np.random.default_rng(5).normal(0.0, 1e-3, (N_TERMS, 4, 20, 24))
    return *image_of(left), left


def image_of(left, beam=BEAM):
    """The image with the moments of ``left``, and a model with a source. All channels have the
    point spread function ``beam``."""
    normalization = _normalization(_sums(), REFERENCE_FREQUENCY, N_TERMS)
    l, m = AXES  # noqa: E741
    img_xds = _taylor_image(left, l, m)
    img_xds = img_xds.rename(TAYLOR_SKY_SUM="SKY_RESIDUAL")
    dims = img_xds.SKY_RESIDUAL.dims
    model = np.zeros(img_xds.SKY_RESIDUAL.shape)
    flux = np.random.default_rng(6).normal(size=(N_TERMS, 4))
    # The noise of these terms is 0.4, 1 and 6 Jy/beam: Stokes I has a spectral index.
    flux[:, 0] = 30.0, -20.0, 15.0
    model[(0, slice(None), slice(None), *SOURCE)] = flux
    img_xds["SKY_MODEL"] = (dims, model)
    img_xds["PRIMARY_BEAM"] = (
        ("time", "frequency", "polarization", "l", "m"),
        np.broadcast_to(
            np.linspace(0.02, 1.0, l.size)[:, None], (1, 1, 4, l.size, m.size)
        ),
    )
    img_xds["N_TAYLOR_TERMS"] = (
        ("time", "polarization", "l", "m"),
        np.broadcast_to(N_GOOD_TERMS.astype(np.uint8), (1, 4, l.size, m.size)),
    )
    powers = normalization.TAYLOR_VARIABLE.values ** np.arange(5)[:, None]
    of_orders = powers @ normalization.CHANNEL_WEIGHT.values
    img_xds["POINT_SPREAD_FUNCTION"] = (
        ("time", "psf_taylor_order", "polarization", "l", "m"),
        np.broadcast_to(
            np.multiply.outer(of_orders, source_at_its_pixel(*beam, (10, 12)))[:, None],
            (1, 5, 4, l.size, m.size),
        ),
    )
    img_xds["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"] = (
        ("time", "frequency", "polarization", "beam_params_label"),
        np.broadcast_to([*beam, 0.0], (1, 1, 4, 3)),
    )
    img_xds = img_xds.assign_coords(
        frequency=[REFERENCE_FREQUENCY],
        taylor_term=np.arange(N_TERMS),
        beam_params_label=["major", "minor", "pa"],
    )
    # The restoration must not take these away, and the restored images do not get the last.
    img_xds.time.attrs = {"units": "d", "scale": "utc", "format": "mjd"}
    img_xds.l.attrs = {"note": "to the east"}
    img_xds.SKY_RESIDUAL.attrs = {"description": "moments"}
    img_xds.attrs = {
        "type": "image_dataset",
        "data_groups": {
            "residual": {
                "sky": "SKY_RESIDUAL",
                "primary_beam": "PRIMARY_BEAM",
                "n_taylor_terms": "N_TAYLOR_TERMS",
                "point_spread_function": "POINT_SPREAD_FUNCTION",
                "beam_fit_params_point_spread_function": "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
            },
            "model": {"sky": "SKY_MODEL"},
        },
    }
    # The moments of the terms that are left are L L^T times these.
    factor, n_terms = taylor_factor(
        normalization, *(axis.ravel() for axis in np.meshgrid(l, m, indexing="ij"))
    )
    assert set(n_terms) == {N_TERMS}
    of_pixels = left.reshape(N_TERMS, 4, -1)
    moments = np.einsum("ptu,pqu,qsp->tsp", factor, factor, of_pixels)
    img_xds.SKY_RESIDUAL.values[0] = moments.reshape(left.shape)
    return img_xds, normalization


@pytest.mark.parametrize("name", ["SKY_RESIDUAL", "SKY_RESIDUAL_ORTHONORMAL"])
def test_restored_terms(image, name):
    """The model with the clean beam, and the flux that the residual still holds."""
    img_xds, normalization, left = image
    if name != "SKY_RESIDUAL":
        turn_taylor_residual(img_xds, normalization, True)
    before = img_xds.copy(deep=True)
    timing_df = restore_taylor_sky(
        img_xds,
        {"taylor_normalization_xds": normalization},
        primary_beam_limit=0.1,
        restoration_output="both",
    )
    flux = img_xds.SKY_MODEL.values[(0, slice(None), slice(None), *SOURCE)]
    model = flux[..., None, None] * source_at_its_pixel(*BEAM)
    found = img_xds.SKY_RESTORED_FLAT_NOISE
    assert found.dims == before[name].dims
    assert found.attrs == {}
    np.testing.assert_allclose(found.values[0], model + left, atol=1e-10)
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    # The model gets its flux density before the convolution.
    expected = model / primary_beam[SOURCE] + left / primary_beam
    expected[..., primary_beam < 0.1] = np.nan
    index_images = make_spectral_index(
        expected[:, 0], N_GOOD_TERMS, *AXES, normalization, primary_beam
    )
    for term in range(N_TERMS):
        expected[term][:, N_GOOD_TERMS <= term] = np.nan
    np.testing.assert_allclose(
        img_xds.SKY_RESTORED_FLAT_SKY.values[0], expected, atol=1e-9
    )
    group = img_xds.attrs["data_groups"]["restored"]
    for name, of_total_intensity in zip(
        ("ALPHA", "ALPHA_ERROR", "BETA"), index_images, strict=True
    ):
        assert group[name.lower()] == name
        index = img_xds[name]
        assert index.dims == ("time", "polarization", "l", "m")
        assert np.isfinite(of_total_intensity[SOURCE])
        np.testing.assert_allclose(index.sel(polarization="I")[0], of_total_intensity)
        assert index.sel(polarization=["Q", "U", "V"]).isnull().all()
        assert "above 5 times its noise" in index.attrs["spectral_product_threshold"]
    assert set(timing_df) == {
        "T_restore",
        "T_correct_sky_by_primary_beam",
        "T_spectral_index",
    }
    assert group["sky"] == "SKY_RESTORED_FLAT_NOISE"
    for name, image_before in before.data_vars.items():
        assert img_xds[name].identical(image_before)


@pytest.mark.parametrize("restoration_output", ["both", "primary_beam_corrected"])
def test_one_stokes_parameter_after_the_other(image, restoration_output):
    """Three images with a part of the Stokes parameters get the same values as one."""
    img_xds, normalization, _ = image
    parts = [
        img_xds.isel(polarization=planes).copy(deep=True)
        for planes in ([0], [3], [1, 2])
    ]
    for one in (img_xds, *parts):
        restore_taylor_sky(
            one,
            {"taylor_normalization_xds": normalization},
            restoration_output=restoration_output,
        )
    assert "ALPHA" in img_xds
    for part in parts:
        assert set(part.data_vars) == set(img_xds.data_vars)
        for name, values in part.data_vars.items():
            assert values.identical(
                img_xds[name].sel(polarization=part.polarization.values)
            )


def test_restored_terms_with_another_beam():
    """The part of a source that the residual still holds gets the beam of its model, and
    the error of the spectral index the noise of the residual at this beam."""
    beam, target = (3 * CELL, 2.5 * CELL), (4.5 * CELL, 3.5 * CELL)
    left = np.random.default_rng(7).normal(size=(N_TERMS, 4))
    img_xds, normalization = image_of(
        left[..., None, None] * source_at_its_pixel(*beam), beam
    )
    restore_taylor_sky(
        img_xds,
        {"taylor_normalization_xds": normalization},
        restoring_beam=[*target, 0.0],
    )
    flux = img_xds.SKY_MODEL.values[(0, slice(None), slice(None), *SOURCE)] + left
    expected = flux[..., None, None] * source_at_its_pixel(*target)
    np.testing.assert_allclose(
        img_xds.SKY_RESTORED_FLAT_NOISE.values[0], expected, atol=5e-5
    )
    _, alpha_error, _ = make_spectral_index(
        expected[:, 0], N_GOOD_TERMS, *AXES, normalization
    )
    assert np.isfinite(alpha_error[SOURCE])
    # The noise is correlated as the beam. The correcting Gaussian convolves it from both sides.
    growth = np.prod(
        [
            new / old * np.sqrt(old / np.sqrt(2.0 * new**2 - old**2))
            for old, new in zip(beam, target, strict=True)
        ]
    )
    assert growth > 1.1
    np.testing.assert_allclose(
        img_xds.ALPHA_ERROR.values[(0, 0, *SOURCE)] / alpha_error[SOURCE],
        growth,
        rtol=1e-4,
    )


def test_the_normalization_is_needed(image):
    img_xds, _, _ = image
    before = img_xds.copy(deep=True)
    with pytest.raises(KeyError, match="must have the taylor_normalization_xds"):
        restore_taylor_sky(img_xds, None)
    assert img_xds.identical(before)


def test_a_stored_image_is_not_restored_again(image):
    """The present restoration would divide its terms by those of one primary beam."""
    img_xds, _, _ = image
    names = [name for name in IMAGERS if IMAGERS[name].uses_beam_models]
    assert names == ["continuum_mvc_wide_field", "continuum_mvc_mosaic"]
    for name, input_checked in itertools.product(names, (False, True)):
        img_xds.attrs["imager"] = name
        before = img_xds.copy(deep=True)
        with pytest.raises(ValueError, match="Give restoring_beam to the application"):
            restore_continuum_image(
                img_xds, continuum_mode="mvc", input_checked=input_checked
            )
        assert img_xds.identical(before)
