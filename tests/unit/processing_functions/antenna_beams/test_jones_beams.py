"""Antenna beam models: analytic responses, sampling, Jones and Mueller matrices."""

import numpy as np
import pytest

from astroviper.processing_functions.antenna_beams import jones_beams
from astroviper.processing_functions.antenna_beams.airy_disk import (
    airy_disk_response,
    casa_airy_disk_response,
)
from astroviper.processing_functions.antenna_beams.beam_models import (
    AIRY_DISK_MODELS,
    airy_disk_model,
    beam_model_kind,
    beam_polynomial_coefficient_index,
    list_beam_polynomial_coefficient_models,
    normalize_beam_model_dict,
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.jones_beams import (
    MAP_MUELLER_TO_JONES,
    aperture_diameters,
    apply_mueller,
    beam_at_frequencies,
    beam_model_effects,
    beam_without_end,
    check_receptors,
    make_jones_beam,
    make_mueller_matrix,
    pack_beam_models,
    packed_model_at_channels,
    receptor_rotation,
    resolve_beam_params,
    sample_jones,
)
from astroviper.processing_functions.antenna_beams.symmetric_beams import (
    polynomial_beam_response,
    symmetric_beam_response,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    directional_cosines,
)
from astroviper.processing_functions.visibility_prediction.calculate_visibilities_cpp import (
    cpp_kernel_available,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

LINEAR = ["XX", "XY", "YX", "YY"]
CIRCULAR = ["RR", "RL", "LR", "LL"]
IMPLEMENTATIONS = ["numpy", "cpp"] if cpp_kernel_available() else ["numpy"]


# ----------------------------------------------------------------------------
# shipped models
# ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "name,dish,blockage,max_rad",
    [
        ("vla_nvss", 24.5, 0.0, 0.014946999714079439),
        ("aca", 6.25, 0.75, 0.06227334771115768),
        ("alma", 10.7, 0.75, 0.03113667385557884),
        ("ngvla", 18.0, 0.0, 1.5 * np.pi / 180),
    ],
)
def test_airy_disk_models(name, dish, blockage, max_rad):
    """Legacy SIRIUS test_airy_disk values, those of CASA's Airy disk; by
    default the textbook Airy disk of the same diameters, without a cut."""
    model = airy_disk_model(name)
    assert model["func"] == "airy"
    assert model["dish_diameter"] == dish
    assert model["blockage_diameter"] == blockage
    assert model["max_rad_1GHz"] is None
    casa = airy_disk_model(name, func="casa_airy")
    assert casa == {**model, "func": "casa_airy", "max_rad_1GHz": casa["max_rad_1GHz"]}
    assert np.isclose(casa["max_rad_1GHz"], max_rad)
    assert airy_disk_model(name, func="none")["max_rad_1GHz"] == casa["max_rad_1GHz"]
    assert AIRY_DISK_MODELS[name]["func"] == "airy"  # copies, not mutated


def test_defaults_of_an_analytic_beam_model():
    given = {"dish_diameter": 25.0, "max_rad_1GHz": 0.01}
    assert normalize_beam_model_dict(given) == {
        "func": "airy",
        "dish_diameter": 25.0,
        "blockage_diameter": 0.0,
        "max_rad_1GHz": 0.01,
    }
    assert given == {"dish_diameter": 25.0, "max_rad_1GHz": 0.01}
    with pytest.raises(ValueError):
        normalize_beam_model_dict({"func": "airy"})
    for func in ("casa_airy", "none"):
        with pytest.raises(ValueError, match="needs max_rad_1GHz"):
            normalize_beam_model_dict(
                {"func": func, "dish_diameter": 25.0, "max_rad_1GHz": None}
            )


def test_read_shipped_beam_polynomials():
    assert "EVLA_" in list_beam_polynomial_coefficient_models()
    bpc = read_beam_polynomial_coefficients("EVLA_")
    assert bpc.BPC.dims == ("frequency", "polarization", "coefficient")
    assert bpc.sizes["frequency"] == 235 and bpc.sizes["coefficient"] == 5
    assert bpc.band.values[0] == "P" and bpc.band.values[-1] == "Q"
    assert [b[0] for b in bpc.attrs["band_definitions"]] == list("PLSCXUKAQ")
    assert bpc.attrs["band_definitions"][0] == ["P", 224e6, 480e6]
    # The file has powers of arcmin, the dataset powers of radians.
    np.testing.assert_allclose(
        bpc.BPC.values[0, 0],
        np.array([1.0, -1.137e-3, 5.19e-7, -1.04e-10, 0.71e-14])
        * np.degrees(60.0) ** (2 * np.arange(5)),
        rtol=1e-14,
    )
    assert np.all(np.diff(bpc.frequency.values) > 0)
    assert "n_sample" not in bpc.attrs
    casa_lookup = read_beam_polynomial_coefficients("EVLA_", n_sample=10000)
    assert casa_lookup.attrs["n_sample"] == 10000
    for n_sample in (0, 1, -2):
        with pytest.raises(ValueError, match="n_sample"):
            read_beam_polynomial_coefficients("EVLA_", n_sample=n_sample)
        with pytest.raises(ValueError, match="n_sample"):
            pack_beam_models([casa_lookup.assign_attrs(n_sample=n_sample)], [3e9])
    with pytest.raises(FileNotFoundError):
        read_beam_polynomial_coefficients("nope")


def test_beam_model_kind():
    models = [
        airy_disk_model("aca"),
        as_dataset(aperture_model(0), LINEAR),
        read_beam_polynomial_coefficients("EVLA_"),
    ]
    assert [beam_model_kind(model) for model in models] == [
        "analytic",
        "zernike_polynomial_coefficients",
        "beam_polynomial_coefficients",
    ]
    for other in (models[1].assign_attrs(type="other"), "evla_s.arm.zarr"):
        with pytest.raises(TypeError, match="Unsupported beam model"):
            beam_model_kind(other)


@pytest.mark.parametrize(
    "frequency, table_frequency_mhz",
    [
        (33e9, 34052),  # a tie goes to the higher entry
        (3e9, 3052),
        (6e9, 6052),
        (2.01e9, 2052),  # S band, clamped to its first entry
        (4000.5e6, 3948),  # S band (listed before C), clamped to its last entry
        (45e9, 43948),  # Q band, clamped
        (60e9, 43948),  # no band
        (1.5e9, 1488),
        (100e6, 232),
    ],
)
def test_beam_polynomial_coefficient_index_is_casa_pick(frequency, table_frequency_mhz):
    bpc = read_beam_polynomial_coefficients("EVLA_")
    index = beam_polynomial_coefficient_index(bpc, frequency)
    assert bpc.frequency.values[index] == table_frequency_mhz * 1e6


def test_beam_polynomial_default_radius_is_that_of_casa_evla():
    """CASA's 58 arcmin table at 1 GHz (PBMath1DEVLA)."""
    assert read_beam_polynomial_coefficients("EVLA_").attrs[
        "max_rad_1GHz"
    ] == pytest.approx(np.radians(58.0 / 60.0), rel=1e-15)


def test_beam_polynomial_coefficient_index_of_the_table():
    bpc = read_beam_polynomial_coefficients("EVLA_")
    np.testing.assert_array_equal(
        beam_polynomial_coefficient_index(bpc, bpc.frequency.values),
        np.arange(bpc.sizes["frequency"]),
    )
    # without band definitions nothing is clamped
    bpc.attrs.pop("band_definitions")
    index = beam_polynomial_coefficient_index(bpc, [2.01e9, 3e9])
    np.testing.assert_array_equal(bpc.frequency.values[index], [2000e6, 3052e6])


# ----------------------------------------------------------------------------
# analytic responses (legacy SIRIUS test_beam_utils values)
# ----------------------------------------------------------------------------
def test_casa_airy_matches_legacy_scalar_values():
    lmn = directional_cosines(np.array([[2.1, 3.2]]))[0]
    val = casa_airy_disk_response(
        lmn[0], lmn[1], 1.2e9, 25.0, 2.0, 0.03113667385557884, 1
    )
    np.testing.assert_allclose(val, -0.00026466, rtol=1e-4)
    # at the pointing centre both responses are one
    assert casa_airy_disk_response(0.0, 0.0, 1.2e9, 25.0, 0.0, 0.03, 1) == 1.0
    assert airy_disk_response(0.0, 0.0, 1.2e9, 25.0, 0.0) == 1.0
    # power = voltage squared
    l, m = 1e-3, 2e-3  # noqa: E741
    v = airy_disk_response(l, m, 3e9, 25.0, 2.0, 1)
    p = airy_disk_response(l, m, 3e9, 25.0, 2.0, 2)
    np.testing.assert_allclose(p, v**2)
    # vectorised broadcasting over frequency
    out = casa_airy_disk_response(
        np.array([[1e-3], [2e-3]]), 0.0, np.array([[1e9, 2e9, 3e9]]), 25.0, 0.0, 0.015
    )
    assert out.shape == (2, 3)
    assert np.all(np.abs(out) <= 1.0)


def test_polynomial_beam_response():
    coef = np.array([1.0, -1.34e4, 7.25e7, -1.72e11, 1.38e14])
    assert polynomial_beam_response(0.0, 0.0, 1e9, coef, 0.015) == 1.0
    r = np.array([1e-3, 2e-3, 4e-3])
    v = polynomial_beam_response(r, 0.0, 1e9, coef, 0.015, 1, n_sample=None)
    p = polynomial_beam_response(r, 0.0, 1e9, coef, 0.015, 2, n_sample=None)
    np.testing.assert_allclose(p, v**2)
    assert np.all(np.diff(v) < 0)


# ----------------------------------------------------------------------------
# packing / sampling
# ----------------------------------------------------------------------------
def test_pack_beam_models_resolves_beam_polynomials_to_the_channels():
    bpc = read_beam_polynomial_coefficients("EVLA_")
    frequency = np.array([33e9, 2.01e9, 3e9])
    packed = pack_beam_models([airy_disk_model("vla_nvss"), bpc], frequency)
    assert [model["kind"] for model in packed] == ["analytic", "polynomial"]
    np.testing.assert_array_equal(packed[1]["frequency"], frequency)
    np.testing.assert_array_equal(
        packed[1]["coefficients"],
        bpc.BPC.sel(frequency=[34052e6, 2052e6, 3052e6]).values[:, 0],
    )


def test_packed_models_at_frequencies_between_their_channels():
    """The aperture model is that packed for the frequencies themselves, as no frequency of
    the model is between two of the channels. The channels are in no order."""
    model = aperture_model(1, elevation=(0.4, 0.9))
    aperture = as_dataset(model, LINEAR)
    models = [
        aperture,
        read_beam_polynomial_coefficients("EVLA_"),
        airy_disk_model("vla_nvss"),
    ]
    channels = np.array([1.15e9, 1.4e9, 1.05e9, 1.2e9])
    packed = pack_beam_models(models, channels)
    frequency = np.array([1.09e9, 1.31e9, 1.2e9, 1.45e9])
    found = [beam_at_frequencies(beam, frequency) for beam in packed]
    expected = pack_beam_models(models, [*frequency[:3], 1.4e9])
    for beam in found[:2]:
        np.testing.assert_array_equal(beam["frequency"], frequency)
    for name in ("coefficients", "radius", "axis_ratio"):
        np.testing.assert_allclose(found[0][name], expected[0][name], atol=1e-14)
    np.testing.assert_array_equal(
        found[1]["coefficients"], packed[1]["coefficients"][[2, 1, 3, 1]]
    )
    assert found[2] == packed[2]

    # The aperture changes with the frequency. That of the whole model does not depend on
    # the channels.
    axes = 2.0 * np.stack([model["radius"], model["radius"] * model["axis_ratio"]])
    diameters = axes.min(), axes.max()
    assert aperture_diameters(packed[0], True) == pytest.approx(diameters)
    assert aperture_diameters(packed[0])[1] < diameters[1]
    assert aperture_diameters(packed[2], True) == aperture_diameters(packed[2])


def test_sample_jones_analytic_and_polynomial():
    frequency = np.array([3e9, 3.4e9])
    packed = pack_beam_models(
        [
            airy_disk_model("vla_nvss", func="casa_airy"),
            read_beam_polynomial_coefficients("EVLA_"),
        ],
        frequency,
    )
    lm = np.array([[0.0, 0.0], [1e-3, 0.0], [0.02, 0.0]])
    j = sample_jones(packed[0], lm, frequency, 0.0)
    assert j.shape == (3, 2, 4)
    np.testing.assert_allclose(j[0, :, [0, 3]], 1.0)
    np.testing.assert_array_equal(j[:, :, [1, 2]], 0.0)
    assert np.all(np.abs(j[1, :, 0]) < 1.0)
    np.testing.assert_array_equal(j[2], 0.0)  # outside max_rad at 3 GHz
    jp = sample_jones(packed[1], lm, frequency, 0.0)
    np.testing.assert_allclose(jp[0, 0, [0, 3]], 1.0)
    assert 0 < np.abs(jp[1, 0, 0]) < 1.0
    with pytest.raises(ValueError):
        sample_jones({"kind": "bogus", "max_rad_1GHz": 1.0}, lm, np.array([3e9]), 0.0)


def test_symmetric_beam_response_is_the_sampled_voltage_pattern():
    frequency = np.array([3e9, 3.4e9])
    packed = pack_beam_models(
        [
            airy_disk_model("vla_nvss", func="casa_airy"),
            read_beam_polynomial_coefficients("EVLA_"),
        ],
        frequency,
    )
    lm = np.array([[0.0, 0.0], [1e-3, 0.0], [0.02, 0.0]])
    for model in packed:
        voltage = symmetric_beam_response(model, lm[:, :1], lm[:, 1:], frequency)
        np.testing.assert_array_equal(
            sample_jones(model, lm, frequency, 0.0)[:, :, 0], voltage
        )
        power = symmetric_beam_response(model, lm[:, :1], lm[:, 1:], frequency, 2)
        np.testing.assert_allclose(power, voltage**2, rtol=0, atol=1e-15)
        np.testing.assert_array_equal(power[2], 0.0)  # beyond max_rad at 3 GHz
    with pytest.raises(ValueError, match="not azimuthally symmetric"):
        symmetric_beam_response({"kind": "aperture"}, 0.0, 0.0, 3e9)


def test_coefficients_are_those_of_the_channel():
    """A frequency other than that of a channel changes only the size of its beam: also between
    channels that are closer to each other, on both sides of a step of the coefficients."""
    frequency = 3.0e9 + 1e4 * np.arange(-40, 40)
    model = read_beam_polynomial_coefficients("EVLA_")
    packed = pack_beam_models([model], frequency)[0]
    assert np.unique(packed["coefficients"], axis=0).shape[0] == 2
    lm = np.stack([np.linspace(0.0, 3e-3, 7), np.linspace(1e-3, 0.0, 7)], axis=-1)
    np.testing.assert_allclose(
        sample_jones(packed, lm, 1.0001 * frequency, 0.0),
        sample_jones(packed, 1.0001 * lm, frequency, 0.0),
        rtol=1e-13,
    )


def test_symmetric_beam_cut_is_at_sqrt_of_l2_plus_m2():
    """The beam is zero where sqrt(l * l + m * m), the radius the C++ kernel
    computes, reaches the cut, and not one ulp inside it."""
    frequency = 100e9
    packed = pack_beam_models([airy_disk_model("alma", func="casa_airy")], frequency)[0]
    cut = packed["max_rad_1GHz"] / (frequency / 1e9)
    angle = np.linspace(0.0, 2.0 * np.pi, 1000)
    # sqrt(fl(x * x)) == |x| in binary64, so the last two points lie on and
    # one ulp inside the cut on every platform.
    l = np.append(cut * np.cos(angle), [cut, np.nextafter(cut, 0.0)])  # noqa: E741
    m = np.append(cut * np.sin(angle), [0.0, 0.0])
    outside = np.sqrt(l * l + m * m) >= cut
    np.testing.assert_array_equal(outside[-2:], [True, False])
    voltage = symmetric_beam_response(packed, l, m, frequency)
    np.testing.assert_array_equal(voltage == 0.0, outside)
    np.testing.assert_array_equal(
        sample_jones(packed, np.stack([l, m], axis=-1), np.array([frequency]), 0.0)[
            :, 0, 0
        ],
        voltage,
    )


@pytest.mark.parametrize("name", ["vla_nvss", "aca", "alma", "ngvla"])
def test_default_airy_disk_has_no_cut(name):
    """The textbook Airy disk is sampled exactly, also its sidelobes beyond
    CASA's table radius."""
    model = airy_disk_model(name)
    frequency = np.array([3e9, 100e9])
    packed = pack_beam_models([model], frequency)[0]
    assert packed["func"] == "airy" and packed["max_rad_1GHz"] == np.inf
    cut = airy_disk_model(name, func="casa_airy")["max_rad_1GHz"] / (
        frequency.min() / 1e9
    )
    lm = np.array([[0.0, 0.0], [0.3 * cut, 0.0], [0.0, 1.5 * cut], [3 * cut, cut]])
    voltage = airy_disk_response(
        lm[:, :1],
        lm[:, 1:],
        frequency,
        model["dish_diameter"],
        model["blockage_diameter"],
    )
    np.testing.assert_array_equal(
        symmetric_beam_response(packed, lm[:, :1], lm[:, 1:], frequency), voltage
    )
    np.testing.assert_array_equal(
        sample_jones(packed, lm, frequency, 0.0)[:, :, [0, 3]],
        np.stack([voltage, voltage], axis=-1),
    )
    assert np.all(voltage[2:] != 0.0)


def test_beam_polynomial_is_exact_unless_it_has_n_sample():
    """The EVLA polynomial at the exact radius, or on CASA's lookup table with
    n_sample, zero beyond its 58 arcmin table either way."""
    lm = np.array([[1e-3, 2e-3], [3e-3, 0.0], [0.0, 0.007]])
    frequency = np.array([3e9])
    l, m = lm[:, :1], lm[:, 1:]  # noqa: E741
    for n_sample in (None, 10000):
        bpc = read_beam_polynomial_coefficients("EVLA_", n_sample=n_sample)
        packed = pack_beam_models([bpc], frequency)[0]
        assert packed["n_sample"] == n_sample
        expected = polynomial_beam_response(
            l,
            m,
            frequency,
            packed["coefficients"][0],
            packed["max_rad_1GHz"],
            1,
            n_sample,
        )
        expected[2] = 0.0  # beyond 58 arcmin at 3 GHz
        np.testing.assert_array_equal(
            symmetric_beam_response(packed, l, m, frequency), expected
        )
        np.testing.assert_array_equal(
            sample_jones(packed, lm, frequency, 0.0)[:, :, 0], expected
        )
    assert not np.isclose(
        symmetric_beam_response(packed, l[:2], m[:2], frequency),
        polynomial_beam_response(
            l[:2],
            m[:2],
            frequency,
            packed["coefficients"][0],
            packed["max_rad_1GHz"],
            1,
            None,
        ),
        rtol=1e-9,
    ).any()


def test_sample_jones_of_an_aperture_model_ends_at_its_radius():
    """Zero at and beyond max_radius_1ghz at 1 GHz, scaled with the wavelength."""
    model = aperture_model(1)
    frequency = np.array([1.1e9, 1.4e9])
    packed = pack_beam_models([as_dataset(model, LINEAR)], frequency)[0]
    radius = model["max_radius_1ghz"] / (frequency / 1e9)
    lm = np.array([[0.0, 0.99 * radius[1]], [0.0, radius[1]], [-radius[0], 0.0]])
    jones = sample_jones(packed, lm, frequency, 0.0)
    np.testing.assert_array_equal(
        np.any(jones != 0.0, axis=-1), [[True, True], [True, False], [False, False]]
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_extrapolated_aperture_model_is_the_integral_of_its_illumination(
    implementation,
):
    """Also at 2.7 times the valid radius; the bits inside of it do not change. The
    zenith is in the north: the azimuth increases to the west."""
    model = aperture_model(2, (0.4, 0.9, 1.3))
    frequency, elevation = np.array([1.1e9, 1.4e9]), 0.7
    l, m = np.array([0.02, -0.035, 0.1]), np.array([-0.01, 0.06])  # noqa: E741
    zero, extrapolated = (
        make_jones_beam(
            as_dataset(model, LINEAR), frequency, l, m, LINEAR, elevation=elevation,
            beyond_valid_radius=beyond, implementation=implementation,
        ).JONES.values[0].transpose(0, 2, 3, 1)
        for beyond in ("zero", "extrapolate")
    )  # fmt: skip
    without_limit = {**model, "max_radius_1ghz": np.inf}
    expected = [
        [
            [exact.jones_matrix(without_limit, -x, y, f, elevation).ravel() for y in m]
            for x in l
        ]
        for f in frequency
    ]
    np.testing.assert_allclose(extrapolated, expected, rtol=0, atol=1e-12)
    radius = model["max_radius_1ghz"] / (frequency[:, None, None] / 1e9)
    inside = np.hypot(l[:, None], m) < radius
    assert inside.any() and not inside.all()
    np.testing.assert_array_equal(zero, np.where(inside[..., None], extrapolated, 0.0))


def test_only_aperture_models_are_extrapolated():
    """The radius of an analytic model or of a beam polynomial is a part of it."""
    models = [
        airy_disk_model("alma", func="casa_airy"),
        read_beam_polynomial_coefficients("EVLA_"),
        as_dataset(aperture_model(1), LINEAR),
    ]
    own, extrapolated = (
        [
            packed["max_rad_1GHz"]
            for packed in pack_beam_models(models, 1.4e9, **options)
        ]
        for options in ({}, {"beyond_valid_radius": "extrapolate"})
    )
    assert np.isfinite(own).all()
    assert extrapolated == [*own[:2], np.inf]
    with pytest.raises(ValueError, match="beyond_valid_radius must be .* got 'cut'"):
        pack_beam_models(models[:1], 1.4e9, beyond_valid_radius="cut")


_ROUND = {"dish_diameter": 14.0, "blockage_diameter": 1.0, "max_rad_1GHz": 0.0088}


@pytest.mark.parametrize(
    "model",
    [
        as_dataset({**aperture_model(1), "max_radius_1ghz": 0.0088}, LINEAR),
        {"func": "airy", **_ROUND},
        {"func": "casa_airy", **_ROUND},
        {"func": "none", **_ROUND},
    ],
    ids=["aperture", "airy", "casa_airy", "none"],
)
def test_a_beam_without_end_has_no_step(model):
    """The model ends where it has more than half of its power."""
    frequency = np.array([1.1e9, 1.4e9])
    packed = pack_beam_models([model], frequency)[0]
    for i, end in enumerate(packed["max_rad_1GHz"] / (frequency / 1e9)):
        lm = end * np.array([[0.5, 0.0], [0.999, 0.0], [1.001, 0.0], [1.02, 0.0]])
        own, without_end = (
            np.abs(sample_jones(beam, lm, frequency, 0.7)[:, i, 0]) ** 2
            for beam in (packed, beam_without_end(packed))
        )
        assert own[1] > 0.5 and not own[2:].any()
        np.testing.assert_allclose(without_end[:2], own[:2], atol=1e-3)
        np.testing.assert_allclose(without_end[2:], own[1], atol=0.03)


def test_a_beam_without_end_stops_at_the_next_minimum():
    """CASA's Airy disk ends for the 12 m dishes of ALMA just before its first null, and for
    the 7 m dishes behind it, where the power grows."""
    large, small = pack_beam_models(
        [airy_disk_model(name, "casa_airy") for name in ("alma", "aca")], [1e11]
    )
    goes_on = beam_without_end(large)
    end = goes_on["max_rad_1GHz"]
    assert 1.05 * large["max_rad_1GHz"] < end < 1.15 * large["max_rad_1GHz"]
    voltage = sample_jones(
        goes_on, end / 100.0 * np.array([[0.95, 0.0], [0.999, 0.0]]), [1e11], 0.0
    )[:, 0, 0].real
    assert 0.02 < voltage[0] < 0.05 and abs(voltage[1]) < 0.01
    assert beam_without_end(small) == small


def test_a_polynomial_without_end_stops_before_it_grows():
    """One channel has the smallest power, 0.1, at the radius 0.03**0.5, and the other one
    falls through 0."""
    packed = {
        "kind": "polynomial",
        "frequency": np.array([1.0e9, 1.1e9]),
        "coefficients": np.array([[1.0, -60.0, 1000.0], [1.0, -80.0, 0.0]]),
        "dish_diameter": 2.5,
        "max_rad_1GHz": 0.1,
        "n_sample": None,
    }
    assert beam_without_end(packed)["max_rad_1GHz"] == pytest.approx(0.03**0.5, 2e-2)
    # The power of 0 does not grow. This beam goes on by two wavelengths / diameter.
    never_grows = {
        **packed,
        "frequency": packed["frequency"][1:],
        "coefficients": packed["coefficients"][1:],
    }
    assert beam_without_end(never_grows)["max_rad_1GHz"] == pytest.approx(0.33983, 1e-4)
    grows_at_its_end = {**never_grows, "coefficients": np.array([[1.0, -60.0, 4e3]])}
    assert beam_without_end(grows_at_its_end)["max_rad_1GHz"] == pytest.approx(0.1)


def test_a_packed_model_at_one_channel_has_the_beam_of_the_channel():
    frequency = np.array([1.0e9, 1.1e9, 1.35e9])
    lm = np.random.default_rng(2).uniform(-0.01, 0.01, (50, 2))
    models = [
        airy_disk_model("vla_nvss"),
        read_beam_polynomial_coefficients("EVLA_"),
        as_dataset(aperture_model(1, elevation=(0.4, 1.0)), LINEAR),
    ]
    for packed_model in pack_beam_models(models, frequency):
        jones = sample_jones(packed_model, lm, frequency, 0.7)
        assert np.abs(np.diff(jones[..., 0], axis=1)).max(axis=0).min() > 1e-2
        for i in range(3):
            of_channel = packed_model_at_channels(packed_model, [i])
            np.testing.assert_array_equal(
                sample_jones(of_channel, lm, frequency[[i]], 0.7)[:, 0], jones[:, i]
            )


# ----------------------------------------------------------------------------
# polarization
# ----------------------------------------------------------------------------
def test_receptor_rotation():
    """Receptor X takes all of a field along its own position angle, and circular
    receptors have the phase of the linear ones they are made of."""
    angle = np.array([0.0, 0.3, -2.1])
    linear = receptor_rotation(angle, ("X", "Y"))
    field = np.stack([np.cos(angle), np.sin(angle)], axis=-1)  # towards north, east
    np.testing.assert_allclose(linear @ field[:, :, None], [[[1], [0]]] * 3, atol=1e-15)
    to_circular = exact.LINEAR_TO_CIRCULAR
    np.testing.assert_allclose(
        receptor_rotation(angle, ("R", "L")),
        to_circular @ linear @ to_circular.conj().T,
        atol=1e-15,
    )
    with pytest.raises(ValueError, match="polarization_basis must be"):
        receptor_rotation(angle, ("L", "R"))


def test_apply_mueller_is_the_product_of_the_jones_matrices():
    rng = np.random.default_rng(3)
    j1, j2, flux = rng.normal(size=(3, 5, 4)) + 1j * rng.normal(size=(3, 5, 4))
    matrices = [x.reshape(5, 2, 2) for x in (j1, flux, j2)]
    expected = matrices[0] @ matrices[1] @ matrices[2].conj().swapaxes(1, 2)
    np.testing.assert_allclose(
        apply_mueller(j1, j2, flux, np.arange(16)), expected.reshape(5, 4), rtol=1e-13
    )


@pytest.mark.parametrize("element", range(16))
def test_apply_one_mueller_element(element):
    """Element ``f`` takes the flux ``f % 4`` to the correlation ``f // 4``."""
    rng = np.random.default_rng(4)
    j1, j2, flux = rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))
    mueller = np.kron(j1.reshape(2, 2), j2.reshape(2, 2).conj())
    row, column = divmod(element, 4)
    expected = np.zeros(4, complex)
    expected[row] = mueller[row, column] * flux[column]
    np.testing.assert_allclose(apply_mueller(j1, j2, flux, [element]), expected)
    a, b = MAP_MUELLER_TO_JONES[element]
    np.testing.assert_allclose(j1[a] * np.conj(j2[b]), mueller[row, column])


def test_resolve_beam_params():
    np.testing.assert_array_equal(
        resolve_beam_params(None)["mueller_selection"], np.arange(16)
    )
    params = resolve_beam_params({"mueller_selection": [15, 0, 0]})
    np.testing.assert_array_equal(params["mueller_selection"], [0, 15])
    assert params["frequency_interpolation"] == "linear"
    assert params["beyond_valid_radius"] == "zero"
    for bad, message in [
        ({"mueller_selection": []}, "0 to 15"),
        ({"mueller_selection": [16]}, "0 to 15"),
        ({"mueller_selection": [0.0, 5.5]}, "0 to 15"),
        ({"mueller_selection": [-1]}, "0 to 15"),
        ({"mueller_selection": np.eye(4, dtype=bool).ravel()}, "0 to 15"),
        ({"frequency_interpolation": "cubic"}, "frequency_interpolation must be one"),
        ({"beyond_valid_radius": "cut"}, "beyond_valid_radius must be one"),
        ({"image_size": [500, 500]}, "unknown keys"),
    ]:
        with pytest.raises(ValueError, match=message):
            resolve_beam_params(bad)


def test_effects_of_a_beam_model():
    """A round aperture that both receptors share gets one property after the other. The
    polynomial 4 is round and the polynomial 5 is not."""
    round_model = aperture_model(0)
    round_model["axis_ratio"] = np.ones_like(round_model["axis_ratio"])
    coefficients = np.zeros_like(round_model["coefficients"])
    coefficients[..., [0, 1], [0, 1], 0] = 1.0
    coefficients[..., [0, 1], [0, 1], 4] = 0.2

    def effects(receptor_1, receptor_2, polynomial, value, **changes):
        model = {**round_model, "coefficients": coefficients.copy(), **changes}
        number = model["index"].tolist().index(polynomial)
        model["coefficients"][..., receptor_1, receptor_2, number] += value
        (packed_model,) = pack_beam_models([as_dataset(model, LINEAR)], [1.1e9])
        return beam_model_effects(packed_model)

    both = [0, 1]
    assert effects(both, both, 4, 0.1) == []
    assert effects(0, 0, 4, 0.1) == ["squint"]
    assert effects(both, both, 5, 0.1) == ["rotation"]
    assert effects(1, 1, 5, 0.1) == ["squint", "rotation"]
    assert effects(1, 0, 4, 0.1) == ["leakage", "rotation"]
    assert effects(1, 0, 4, 1e-9) == []
    oval = {"axis_ratio": 1.1 * round_model["axis_ratio"]}
    assert effects(both, both, 4, 0.1, **oval) == ["rotation"]
    for model in (
        airy_disk_model("alma"),
        read_beam_polynomial_coefficients("EVLA_"),
    ):
        assert beam_model_effects(*pack_beam_models([model], [3e9])) == []


def test_check_receptors():
    packed = pack_beam_models(
        [as_dataset(aperture_model(0), LINEAR), airy_disk_model("alma")], [1.1e9]
    )
    check_receptors(packed[0], ("X", "Y"))
    check_receptors(packed[1], ("R", "L"))  # a symmetric beam has no receptors
    with pytest.raises(ValueError, match="receptors \\('X', 'Y'\\)"):
        check_receptors(packed[0], ("R", "L"))


# ----------------------------------------------------------------------------
# images
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize("polarization", [LINEAR, CIRCULAR], ids=["linear", "circular"])
def test_jones_image_is_that_of_an_antenna_on_the_sky(polarization, implementation):
    """An antenna that points at the centre of the image, for two directions of its
    zenith: the pattern at each pixel, between the turns to and from the receptors."""
    model = aperture_model(6, (0.5, 1.2))
    circular = polarization is CIRCULAR
    receptor_angle, frequency = 0.7, 1.1e9
    pointing = exact.unit_vector([1.2, -0.4])
    north, east = exact.north_and_east(pointing)
    elevation = 0.8
    angles = np.array([0.4, -2.5])
    l, m = np.array([0.02, 0.0, -0.013]), np.array([-0.017, 0.011])  # noqa: E741
    beam = make_jones_beam(
        as_dataset(model, polarization), frequency, l, m, polarization, angles,
        receptor_angle, elevation, implementation=implementation,
    )  # fmt: skip
    assert beam.JONES.dims == (
        "parallactic_angle",
        "frequency",
        "polarization",
        "l",
        "m",
    )
    for i_angle, angle in enumerate(angles):
        # the zenith at this position angle and elevation
        towards_zenith = np.cos(angle) * north + np.sin(angle) * east
        zenith = np.sin(elevation) * pointing + np.cos(elevation) * towards_zenith
        axes = exact.azimuth_and_elevation(pointing, zenith)
        turn = (
            exact.field_to_receptors(
                exact.receptor_vectors(pointing, zenith, receptor_angle),
                pointing,
                circular,
            )
            @ (exact.LINEAR_TO_CIRCULAR if circular else np.eye(2)).conj().T
        )
        for i_l, l_pixel in enumerate(l):
            for i_m, m_pixel in enumerate(m):
                offset = l_pixel * east + m_pixel * north
                pattern = exact.jones_matrix(
                    model, offset @ axes[0], offset @ axes[1], frequency, elevation
                )
                np.testing.assert_allclose(
                    beam.JONES.values[i_angle, 0, :, i_l, i_m],
                    (np.linalg.inv(turn) @ pattern @ turn).ravel(),
                    rtol=0,
                    atol=1e-12,
                )


def test_jones_image_is_the_same_for_other_blocks_and_threads(monkeypatch):
    model = as_dataset(aperture_model(8), LINEAR)
    frequency = np.array([1.0e9, 1.2e9, 1.4e9])
    l, m = np.linspace(-0.03, 0.02, 11), np.linspace(-0.01, 0.04, 7)  # noqa: E741
    arguments = (model, frequency, l, m, ["YY", "XY"], [0.3, 2.0], 0.1)
    expected = make_jones_beam(*arguments, implementation="numpy").JONES.values
    images = []
    for block_bytes, threads in [(8 << 20, 1), (5000, 1), (5000, 3)]:
        monkeypatch.setattr(jones_beams, "_IMAGE_BLOCK_BYTES", block_bytes)
        images.append(
            make_jones_beam(*arguments, processing_function_threads=threads).JONES
        )
        np.testing.assert_allclose(images[-1], expected, rtol=0, atol=1e-14)
        np.testing.assert_array_equal(images[-1], images[0])
    with pytest.raises(ValueError, match="implementation must be 'numpy' or 'cpp'"):
        make_jones_beam(*arguments, implementation="fortran")


def test_jones_image_of_a_symmetric_beam():
    """The voltage pattern in both parallel hands at every angle, no cross hands."""
    model = airy_disk_model("vla_nvss", func="casa_airy")
    frequency = np.array([1.5e9, 3e9])
    l = m = np.linspace(-0.012, 0.012, 9)  # noqa: E741
    beam = make_jones_beam(model, frequency, l, m, ["LL", "RL"], [0.0, 1.0], 0.5)
    voltage = symmetric_beam_response(
        pack_beam_models([model], frequency)[0],
        l[:, None],
        m,
        frequency[:, None, None],
    )
    assert (voltage == 0.0).any()
    for image in beam.JONES.values:
        np.testing.assert_allclose(image[:, 0], voltage, rtol=1e-14)
        np.testing.assert_array_equal(image[:, 1], 0.0)


def test_jones_image_needs_the_elevation_and_the_receptors_of_the_model():
    model = as_dataset(aperture_model(7, (0.5, 1.2)), LINEAR)
    with pytest.raises(ValueError, match="depends on the elevation"):
        make_jones_beam(model, 1.1e9, [0.0], [0.0], LINEAR)
    with pytest.raises(ValueError, match="elevation must be finite"):
        make_jones_beam(model, 1.1e9, [0.0], [0.0], LINEAR, elevation=np.nan)
    with pytest.raises(ValueError, match="receptors"):
        make_jones_beam(model, 1.1e9, [0.0], [0.0], CIRCULAR, elevation=1.0)


def test_make_mueller_matrix():
    l, m = np.array([0.01, 0.0]), np.array([-0.012])  # noqa: E741
    beams = [
        make_jones_beam(as_dataset(aperture_model(i), LINEAR), 1.1e9, l, m, LINEAR, i)
        for i in (0, 1)
    ]
    mueller = make_mueller_matrix(*beams, range(16))
    for i_l in range(2):
        j1, j2 = (beam.JONES.values[0, 0, :, i_l, 0].reshape(2, 2) for beam in beams)
        np.testing.assert_allclose(
            mueller.MUELLER.values[0, 0, :, i_l, 0], np.kron(j1, j2.conj()).ravel()
        )
    # element 7 holds J_xy of antenna 1 and J_yy of antenna 2
    assert mueller.polarization_1.values[7] == "XY"
    assert mueller.polarization_2.values[7] == "YY"
    assert mueller.parallactic_angle_1 == 0.0 and mueller.parallactic_angle_2 == 1.0
    parallel_hands = [beam.sel(polarization=["XX", "YY"]) for beam in beams]
    diagonal = make_mueller_matrix(*parallel_hands, [0, 15])
    np.testing.assert_array_equal(
        diagonal.MUELLER.values, mueller.MUELLER.values[:, :, [0, 15]]
    )
    with pytest.raises(ValueError, match="need the elements \\[1\\]"):
        make_mueller_matrix(*parallel_hands, [1])
    with pytest.raises(ValueError, match="0 to 15"):
        make_mueller_matrix(*beams, [-1])
    for other, message in [
        (beams[1].assign_coords(l=-l), "differ in 'l'"),
        (beams[1].assign_coords(m=-m), "differ in 'm'"),
        (beams[1].assign_coords(frequency=[1.2e9]), "differ in 'frequency'"),
        (beams[1].isel(parallactic_angle=[0, 0]), "number of angles"),
    ]:
        with pytest.raises(ValueError, match=message):
            make_mueller_matrix(beams[0], other, [0])
