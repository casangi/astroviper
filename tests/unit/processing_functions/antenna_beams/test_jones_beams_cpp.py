"""The C++ evaluation of the beam models: the values of the NumPy implementation."""

import numpy as np
import pytest

from astroviper.processing_functions.antenna_beams.beam_models import (
    airy_disk_model,
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.jones_beams import (
    pack_beam_models,
    sample_jones,
)
from astroviper.processing_functions.antenna_beams.jones_beams_cpp import (
    packed_model_for_cpp,
    sample_jones_cpp,
)
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

beam_model_cpp = pytest.importorskip(
    "astroviper.processing_functions.antenna_beams.beam_model_cpp"
)

LINEAR = ["XX", "XY", "YX", "YY"]
FREQUENCY = np.array([0.9e9, 1.1e9, 1.37e9, 3.0e9])
BEAM_MODELS = {
    "no beam": lambda: airy_disk_model("aca", func="none"),
    "airy": lambda: airy_disk_model("aca"),
    "casa_airy": lambda: airy_disk_model("aca", func="casa_airy"),
    "polynomial": lambda: read_beam_polynomial_coefficients("EVLA_"),
    "casa polynomial": lambda: read_beam_polynomial_coefficients(
        "EVLA_", n_sample=10000
    ),
    "aperture": lambda: as_dataset(aperture_model(3), LINEAR),
    "aperture of the elevation": lambda: as_dataset(
        aperture_model(4, (0.4, 0.9, 1.3)), LINEAR
    ),
}


def jones_arguments(name="aperture of the elevation", n=50):
    """Arguments of the C++ function; the first direction is the beam axis, and the
    second one is not finite."""
    rng = np.random.default_rng(2)
    packed_model = pack_beam_models([BEAM_MODELS[name]()], FREQUENCY)[0]
    limit = packed_model["max_rad_1GHz"]
    limit = 0.05 if limit is None or not np.isfinite(limit) else 1.2 * limit
    lm = rng.uniform(-limit, limit, (n, 2))
    lm[0] = 0.0
    lm[1] = np.nan
    return dict(
        jones=np.empty((n, FREQUENCY.size, 4), complex),
        packed_model=packed_model_for_cpp(packed_model),
        lm=lm,
        frequency=FREQUENCY,
        elevation=rng.uniform(0.2, 1.5, n),
        processing_function_threads=1,
    )


@pytest.mark.parametrize("name", BEAM_MODELS)
def test_every_beam_model_has_the_values_of_the_numpy_implementation(name):
    packed_model = pack_beam_models([BEAM_MODELS[name]()], FREQUENCY)[0]
    arguments = jones_arguments(name)
    lm, elevation = arguments["lm"], arguments["elevation"]
    for angle in (elevation, 0.7):  # of each direction, and one for all
        expected = sample_jones(packed_model, lm, FREQUENCY, angle)
        one = sample_jones_cpp(packed_model, lm, FREQUENCY, angle)
        np.testing.assert_allclose(one, expected, rtol=0, atol=1e-13)
        np.testing.assert_allclose(np.abs(one[0, :, [0, 3]]), 1.0, atol=1e-13)
        for threads in (0, 7):
            more = sample_jones_cpp(packed_model, lm, FREQUENCY, angle, threads)
            np.testing.assert_array_equal(more, one)


def test_bessel_functions():
    from scipy.special import j1, jv

    x = np.linspace(0, 50, 201)
    np.testing.assert_allclose(
        [beam_model_cpp.bessel_j1(v) for v in x], j1(x), atol=1e-15, rtol=0
    )
    order = np.arange(1, 22)
    for value in (1e-3, 0.7, 5.0, 21.0, 60.0):
        expected = jv(order, value) / value
        np.testing.assert_allclose(
            beam_model_cpp.bessel_j_over_x(value, 20),
            expected,
            rtol=0,
            atol=1e-14 * abs(expected).max(),
        )
    limit = np.append(0.5, np.zeros(20))
    for value in (0.0, 1e-300):
        np.testing.assert_array_equal(beam_model_cpp.bessel_j_over_x(value, 20), limit)
    with pytest.raises(RuntimeError, match="must not be negative"):
        beam_model_cpp.bessel_j_over_x(-1.0, 3)


def test_buffers_are_used_in_place_or_refused(unaligned_array):
    reference = jones_arguments(n=3)
    beam_model_cpp.sample_jones(**reference)
    for name in ("lm", "frequency", "elevation"):
        for offset in range(1, 8):
            trial = jones_arguments(n=3)
            trial[name] = unaligned_array(trial[name], offset)
            beam_model_cpp.sample_jones(**trial)
            np.testing.assert_array_equal(trial["jones"], reference["jones"])
    jones = reference["jones"]
    for changed, message in [
        ({"jones": unaligned_array(jones, 1)}, "jones must be naturally aligned"),
        ({"jones": jones[:, ::-1]}, "jones must be C-contiguous"),
        ({"jones": jones[:, :3].copy()}, "jones must have shape"),
        ({"lm": reference["lm"].T.copy()}, "lm must have shape"),
        ({"elevation": np.zeros(2)}, "elevation must have shape"),
        (
            {"frequency": FREQUENCY[:2].copy(), "jones": jones[:, :2].copy()},
            r"\['coefficients'\] must have shape",
        ),
    ]:
        with pytest.raises((RuntimeError, ValueError), match=message):
            beam_model_cpp.sample_jones(**{**reference, **changed})
