"""The C++ visibility kernel takes each buffer as it is, or refuses it."""

import copy
import pickle

import numpy as np
import pytest

from astroviper.processing_functions.antenna_beams.beam_models import (
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.visibility_prediction.visibility_kernel_cpp import (
    calculate_visibilities as kernel,
)
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

NO_BEAM = {"func": "none", "dish_diameter": 25.0, "max_rad_1GHz": 1.0}


def _kernel_arguments():
    """The arguments of the C++ kernel for one visibility, one antenna of each kind."""
    integers = np.zeros(1, dtype=np.int64)
    of_antennas = np.full((1, 3), 0.3)
    frequency = np.array([1.1e9])
    models = [
        NO_BEAM,
        read_beam_polynomial_coefficients("EVLA_"),
        as_dataset(aperture_model(2, elevation=(0.5, 0.9)), ["XX", "XY", "YX", "YY"]),
    ]
    packed = pack_beam_models(models, frequency)
    packed[1]["n_sample"] = 0
    return dict(
        visibility=np.zeros((1, 1, 1, 1), complex),
        uvw=np.ones((1, 1, 3)),
        antenna1=integers + 1,
        antenna2=integers + 2,
        frequency=frequency,
        correlation_index=integers,
        point_source_flux=np.ones((1, 1, 1, 4), complex),
        direction_offset=np.full((1, 1, 3), 1e-3),
        point_source_ra_dec=np.full((1, 1, 2), 1e-3),
        pointing_ra_dec=np.zeros((1, 1, 2)),
        beam_model_map=np.arange(3),
        beam_models=packed,
        parallactic_angle=of_antennas,
        elevation=of_antennas + 0.4,
        receptor_position_angle=of_antennas,
        corrected_angle=of_antennas,
        circular_receptors=False,
        mueller_selection=integers,
        processing_function_threads=1,
    )


def test_cpp_kernel_refuses_what_it_cannot_use_in_place():
    """Never a copy: a wrong dtype, layout or shape and an index out of range raise."""
    # Not from the package, where the test plugin can put in vis=fast: it takes complex64.
    from astroviper.processing_functions.visibility_prediction.visibility_kernel_cpp._visibility_kernel_ext import (
        calculate_visibilities as kernel,
    )

    read_only = np.zeros((1, 1, 1, 1), complex)
    read_only.flags.writeable = False
    polynomial, aperture = _kernel_arguments()["beam_models"][1:]
    cases = [
        ({"visibility": np.zeros((1, 1, 1, 1), np.complex64)}, "dtype"),
        ({"visibility": read_only}, "writeable"),
        ({"uvw": np.ones((1, 1, 6))[..., ::2]}, "C-contiguous"),
        ({"receptor_position_angle": np.zeros((1, 2))}, r"receptor_position_angle must have shape"),
        ({"correlation_index": np.array([4])}, "correlation_index values"),
        ({"mueller_selection": np.array([16])}, "mueller_selection values"),
        ({"beam_model_map": np.array([0, 1, 3])}, "beam_model_map must index"),
        ({"beam_models": [{**polynomial, "n_sample": 1}] * 3}, "n_sample"),
        ({"beam_models": [{**polynomial, "n_sample": -1}] * 3}, "n_sample"),
        (
            {"beam_models": [{**aperture, "radius": np.ones((1, 1))}] * 3},
            r"\['radius'\] must have shape",
        ),
        (
            {"beam_models": [{**aperture, "radial_order": aperture["radial_order"] - 1}] * 3},
            "radial order",
        ),
    ]  # fmt: skip
    for changed, message in cases:
        with pytest.raises(RuntimeError, match=message):
            kernel(**{**_kernel_arguments(), **changed})


def test_cpp_kernel_uses_unaligned_and_unpickled_buffers_in_place(unaligned_array):
    """Every buffer, also those of the beam models, at every offset from its alignment."""

    def arrays(arguments):
        """``(container, key)`` of each array argument."""
        for container in (arguments, *arguments["beam_models"]):
            for key, value in container.items():
                if isinstance(value, np.ndarray):
                    yield container, key

    reference = _kernel_arguments()
    kernel(**reference)
    assert np.all(reference["visibility"] != 0.0)
    for index, (container, key) in enumerate(arrays(_kernel_arguments())):
        for offset in range(1, container[key].dtype.alignment):
            trial = copy.deepcopy(_kernel_arguments())
            place, name = list(arrays(trial))[index]
            place[name] = unaligned_array(place[name], offset)
            kernel(**trial)
            np.testing.assert_array_equal(trial["visibility"], reference["visibility"])
            assert place[name].base[0] == place[name].base[-1] == 0xA5

    trial = copy.deepcopy(_kernel_arguments())
    for container, key in list(arrays(trial)):
        dtype = pickle.loads(pickle.dumps(container[key].dtype))
        container[key] = container[key].copy().view(dtype)
    kernel(**trial)
    np.testing.assert_array_equal(trial["visibility"], reference["visibility"])
