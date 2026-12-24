"""Aperture models: the values at the channels and the beams that they give."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.antenna_beams.aperture_models import (
    aperture_model_response,
    interpolation_rows,
    pack_aperture_model,
)
from tests.unit.processing_functions.simulation.exact_interferometer import (
    jones_matrix,
)
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

LINEAR = ["XX", "XY", "YX", "YY"]
CIRCULAR = ["RR", "RL", "LR", "LL"]


def _directions(n=6):
    return np.random.default_rng(1).uniform(-0.03, 0.03, (n, 2))


@pytest.mark.parametrize("elevations", [(np.pi / 2,), (0.4, 0.9, 1.3)])
def test_response_is_the_integral_of_the_illumination(elevations):
    """The matrix on the axis is removed at each row of the model; then the
    coefficients and both radii are interpolated in frequency and elevation,
    with the values at the ends outside."""
    model = aperture_model(0, elevations)
    frequency = np.array([0.8e9, 1.0e9, 1.13e9, 1.4e9, 1.7e9])
    lm = _directions()
    elevation = np.array([0.1, 0.4, 0.6, 1.0, 1.25, 1.5])
    response = aperture_model_response(
        pack_aperture_model(as_dataset(model, LINEAR), frequency),
        lm,
        frequency,
        elevation,
    )
    expected = [
        [jones_matrix(model, *direction, f, e).ravel() for f in frequency]
        for direction, e in zip(lm, elevation, strict=True)
    ]
    np.testing.assert_allclose(response, expected, rtol=0, atol=1e-12)
    assert np.abs(response[..., 1:3]).max() > 0.02


def test_nearest_takes_all_values_of_one_frequency():
    model = as_dataset(aperture_model(1), CIRCULAR)
    nearest = pack_aperture_model(model, [1.09e9, 1.11e9, 1.6e9], "nearest")
    rows = pack_aperture_model(model, [1.0e9, 1.2e9, 1.5e9])
    for name in ("coefficients", "radius", "axis_ratio"):
        np.testing.assert_array_equal(nearest[name], rows[name])


def test_planes_are_found_by_their_label():
    model = aperture_model(2)
    model["coefficients"][:, :, [0, 1], [1, 0]] = 0.0
    frequency = np.array([1.1e9])
    expected = pack_aperture_model(as_dataset(model, LINEAR), frequency)
    for labels in (["YY", "XX"], ["XY", "YY", "XX", "YX"]):
        packed = pack_aperture_model(
            as_dataset(model, LINEAR).sel(polarization=labels), frequency
        )
        np.testing.assert_array_equal(packed["coefficients"], expected["coefficients"])
    assert packed["polarization_basis"] == ("X", "Y")


def test_valid_radius_is_a_dict_or_a_data_array():
    """The two forms of a quantity that the schema of XRADIO allows."""
    model = as_dataset(aperture_model(2), LINEAR)
    radius = model.attrs["max_radius_1ghz"]
    other = model.assign_attrs(
        max_radius_1ghz=xr.DataArray(radius["data"], attrs=radius["attrs"])
    )
    for form in (model, other):
        assert pack_aperture_model(form, [1.1e9])["max_rad_1GHz"] == radius["data"]


def test_interpolation_rows():
    lower, upper, weight = interpolation_rows(
        [1.0, 2.0, 4.0], [0.0, 1.0, 3.0, 4.0, 9.0]
    )
    np.testing.assert_array_equal(lower, [0, 0, 1, 2, 2])
    np.testing.assert_array_equal(upper, [1, 1, 2, 2, 2])
    np.testing.assert_array_equal(weight, [0.0, 0.0, 0.5, 0.0, 0.0])
    np.testing.assert_array_equal(interpolation_rows([5.0], [1.0, 9.0])[2], 0.0)


def _with(name, change):
    def changed(model):
        model = model.copy(deep=True)
        model[name].values[...] = change(model[name].values)
        return model

    return changed


def _singular(coefficients):
    coefficients[1, :, 0] = 1.0
    return coefficients


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda m: m.assign_attrs(type="other"), "'type' must be one of"),
        (lambda m: m.assign_attrs(domain="sky"), "'domain' must be one of"),
        (lambda m: m.assign_attrs(basis="noll"), "'basis' must be one of"),
        (lambda m: m.assign_attrs(aperture_frame="sky"), "'aperture_frame' must be"),
        (lambda m: m.assign_attrs(normalization="peak"), "'normalization' must be"),
        (lambda m: m.sel(polarization=["XX", "XY"]), "response of both receptors"),
        (lambda m: m.isel(frequency=[1, 0]), "frequency must increase"),
        (lambda m: m.isel(coefficient=slice(1, None)), "first coefficient must be 0"),
        (_with("ZERNIKE_RADIUS", lambda v: v * [1, 0, 1]), "at \\[1.2\\] GHz"),
        (_with("ZERNIKE_AXIS_RATIO", lambda v: v * [1, 1, np.nan]), "at \\[1.5\\] GHz"),
        (_with("ZERNIKE_POLYNOMIAL_COEFFICIENTS", _singular), "at \\[1.2\\] GHz"),
    ],
)
def test_models_that_have_no_beam_are_refused(change, message):
    model = change(as_dataset(aperture_model(4), LINEAR))
    with pytest.raises(ValueError, match=message):
        pack_aperture_model(model, [1.1e9])


def test_unknown_interpolation_is_refused():
    with pytest.raises(ValueError, match="frequency_interpolation must be one of"):
        pack_aperture_model(as_dataset(aperture_model(4), LINEAR), [1.1e9], "cubic")


@pytest.mark.parametrize("elevations", [(np.pi / 2,), (0.4, 0.9)])
def test_dataset_has_the_schema_of_xradio(elevations):
    antenna_response_model = pytest.importorskip("xradio.antenna_response_model")
    model = as_dataset(aperture_model(5, elevations), CIRCULAR)
    issues = antenna_response_model.check_zpc(model)
    assert not issues, issues
