"""The exact sum over point sources against the exact interferometer."""

import tracemalloc

import numpy as np
import pytest

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    make_antenna_response,
)
from astroviper.processing_functions.visibility_prediction.point_source_visibilities import (
    add_point_source_visibilities,
)
from tests.unit.kernels.vis_cases import needs_fast_kernel
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

STRONGEST = 5.0  # Jy
POLARIZATION = {
    "linear": ["XX", "XY", "YX", "YY"],
    "circular": ["RR", "RL", "LR", "LL"],
}


@pytest.fixture(scope="module", params=["linear", "circular"])
def observation(request):
    """The arguments of ``add_point_source_visibilities`` and the exact visibilities.

    Four antennas of two types with leakage and squint, each with its own zenith,
    receptor angle and pointing, which is new at each time. Six polarized sources,
    the last one 3 degrees from the phase centre: it adds up to 0.03 Jy.
    """
    rng = np.random.default_rng(11)
    n_time, n_antenna, n_source = 2, 4, 6
    phase_center = np.array([[1.0, 0.9], [1.002, 0.899]])
    pointing = phase_center[:, None] + rng.uniform(-5e-3, 5e-3, (n_time, n_antenna, 2))
    zenith = exact.unit_vector(
        phase_center[:, None] + rng.uniform(-0.6, 0.6, (n_time, n_antenna, 2))
    )
    source = phase_center[0] + rng.uniform(-0.02, 0.02, (n_source, 2))
    source[-1] = phase_center[0] + [0.0, np.radians(3.0)]
    stokes_i = np.array([STRONGEST, 0.2, 1.0, 0.7, 0.4, 2.0])
    q, u, v = stokes_i * rng.uniform(-0.5, 0.5, (3, n_source))
    if request.param == "circular":
        flux = [stokes_i + v, q + 1j * u, q - 1j * u, stokes_i - v]
    else:
        flux = [stokes_i + q, u + 1j * v, u - 1j * v, stokes_i - q]
    flux = np.stack(flux, axis=-1)
    models = [
        {**aperture_model(seed, elevation), "max_radius_1ghz": 0.2}
        for seed, elevation in ((1, (0.5, 0.9, 1.3)), (2, (1.0,)))
    ]
    array = {
        "uvw": rng.uniform(-800.0, 800.0, (n_time, 5, 3)),
        "antenna1": np.array([0, 0, 0, 1, 2]),
        "antenna2": np.array([1, 2, 3, 3, 3]),
        "frequency": np.array([0.95e9, 1.1e9, 1.6e9]),
    }
    beam_model_map = np.array([0, 1, 1, 0])
    receptor_angle = np.array([0.3, -1.2, 2.0, 0.0])
    expected = exact.mueller_terms(
        **array,
        circular=request.param == "circular",
        flux=flux,
        source_ra_dec=source,
        phase_center_ra_dec=phase_center,
        pointing_ra_dec=pointing,
        zenith=zenith,
        receptor_angle=receptor_angle,
        models=models,
        beam_model_map=beam_model_map,
    ).sum(axis=-1)
    polarization = POLARIZATION[request.param]
    antenna_response = make_antenna_response(
        polarization,
        phase_center,
        pointing,
        zenith,
        beam_model_map,
        pack_beam_models([as_dataset(m, polarization) for m in models], array["frequency"]),
        np.arange(16),
        receptor_angle,
    )  # fmt: skip
    arguments = {
        **array,
        "point_source_flux": flux[:, None, None],
        "point_source_ra_dec": source[None],
        "antenna_response": antenna_response,
    }
    return arguments, expected


def one_source():
    """The arguments of ``add_point_source_visibilities`` for a source of 1 Jy, on 276
    baselines at 8 times and in 32 channels, and the visibilities of the NumPy
    implementation in double precision."""
    rng = np.random.default_rng(5)
    n_time, n_antenna = 8, 24
    antenna1, antenna2 = np.triu_indices(n_antenna, 1)
    position = rng.uniform(-4000.0, 4000.0, (n_time, n_antenna, 3))
    frequency = np.linspace(1.0e9, 1.5e9, 32)
    phase_center = np.array([[1.0, 0.5]])
    polarization = POLARIZATION["circular"]
    models = [as_dataset(aperture_model(seed), polarization) for seed in (1, 2)]
    antenna_response = make_antenna_response(
        polarization,
        phase_center,
        phase_center + rng.normal(0.0, 1e-3, (n_time, n_antenna, 2)),
        exact.unit_vector(phase_center + rng.uniform(-0.6, 0.6, (n_time, n_antenna, 2))),
        np.arange(n_antenna) % 2,
        pack_beam_models(models, frequency),
        np.arange(16),
    )  # fmt: skip
    arguments = {
        "uvw": position[:, antenna1] - position[:, antenna2],
        "antenna1": antenna1,
        "antenna2": antenna2,
        "frequency": frequency,
        "point_source_flux": np.array([1.0, 0.0, 0.0, 1.0]).reshape(1, 1, 1, 4),
        "point_source_ra_dec": phase_center[None] + [0.006, 0.008],
        "antenna_response": antenna_response,
    }
    shape = (n_time, antenna1.size, frequency.size, len(polarization))
    expected = np.zeros(shape, np.complex128)
    add_point_source_visibilities(expected, **arguments, implementation="numpy")
    return arguments, expected


def _something(shape, dtype=np.complex128):
    """Visibilities that are there before."""
    rng = np.random.default_rng(3)
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(dtype)


@pytest.mark.parametrize(
    "options",
    [
        {"implementation": "numpy"},
        {"implementation": "cpp"},
        {"kernels": "vis=ref"},
        pytest.param({"kernels": "vis=fast"}, marks=needs_fast_kernel),
    ],
    ids=lambda options: next(iter(options.values())),
)
@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("dtype, tolerance", [(np.complex128, 1e-10), (np.complex64, 1e-6)])  # fmt: skip
def test_sum_is_that_of_the_exact_interferometer(
    observation, dtype, tolerance, step, options
):
    """Added to the visibilities that are there, also to some channels of an array."""
    arguments, expected = observation
    n_time, n_baseline, n_frequency, n_correlation = expected.shape
    everything = _something(
        (n_time, n_baseline, step * n_frequency, n_correlation), dtype
    )
    before = everything.copy()
    add_point_source_visibilities(everything[:, :, ::step], **arguments, **options)
    added = everything - before
    np.testing.assert_allclose(
        added[:, :, ::step], expected, rtol=0, atol=tolerance * STRONGEST
    )
    if step > 1:
        assert not added[:, :, 1::step].any()


@needs_fast_kernel
def test_fast_kernel_adds_to_single_precision_itself():
    """The error of a source of 1 Jy is at most 2e-7 Jy rms, and no array in double
    precision is made for the sum."""
    arguments, expected = one_source()
    visibility = np.zeros(expected.shape, np.complex64)
    tracemalloc.start()
    try:
        add_point_source_visibilities(visibility, **arguments, kernels="vis=fast")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < visibility.nbytes / 2
    assert np.sqrt(np.mean(np.abs(expected) ** 2)) > 0.3
    assert np.sqrt(np.mean(np.abs(visibility - expected) ** 2)) <= 2e-7


@pytest.mark.parametrize("implementation", ["cpp", "numpy"])
def test_sources_in_blocks_add_up(observation, implementation):
    """With a flux for each time and channel and a direction for each time."""
    arguments, expected = observation
    rng = np.random.default_rng(8)
    flux = arguments["point_source_flux"] * rng.uniform(0.5, 1.5, (6, 2, 3, 1))
    ra_dec = arguments["point_source_ra_dec"] + rng.uniform(-1e-3, 1e-3, (2, 6, 2))
    together, in_blocks = np.zeros((2, *expected.shape), dtype=np.complex128)
    for visibility, blocks in (
        (together, [(0, 6)]),
        (in_blocks, [(0, 2), (2, 2), (2, 6)]),
    ):
        for start, stop in blocks:
            add_point_source_visibilities(
                visibility,
                **{
                    **arguments,
                    "point_source_flux": flux[start:stop],
                    "point_source_ra_dec": ra_dec[:, start:stop],
                },
                implementation=implementation,
            )  # fmt: skip
    assert np.abs(together).max() > 1.0
    np.testing.assert_allclose(in_blocks, together, rtol=0, atol=1e-13)


def _read_only(shape):
    visibility = np.zeros(shape, dtype=np.complex64)
    visibility.flags.writeable = False
    return visibility


@pytest.mark.parametrize("implementation", ["cpp", "numpy"])
@pytest.mark.parametrize(
    "changed, message",
    [
        ({"visibility": np.ones((2, 5, 3, 4))}, "complex64 or complex128, got ndarray of float64"),
        ({"visibility": np.ones((2, 5, 3, 4), ">c16")}, "got ndarray of >c16"),
        ({"visibility": _read_only((2, 5, 3, 4))}, "must be a writeable array"),
        ({"visibility": [[1j]]}, "got list of None"),
        ({"visibility": np.ones((2, 5, 3, 2), complex)}, r"visibility must have shape .* = \[2, 5, 3, 4\]"),
        ({"uvw": np.ones((1, 5, 3))}, "uvw must have shape"),
        # as from a caller who takes the shape of the visibilities from uvw
        ({"uvw": np.ones((2, 4, 3)), "visibility": np.ones((2, 4, 3, 4), complex)}, "uvw must have shape"),
        ({"antenna2": np.array([1, 2, 3])}, "antenna2 must have shape"),
        ({"antenna1": np.array([0, 0, 0, 1, -1])}, r"numbers 0 \.\. 3 of the 4 antennas"),
        ({"antenna2": np.array([1, 2, 3, 3, 4])}, r"numbers 0 \.\. 3 of the 4 antennas"),
        ({"frequency": np.ones(2)}, "visibility must have shape"),
        # other channels than those of the beam models, as many or fewer
        ({"frequency": np.array([0.95e9, 1.1e9, 1.7e9])}, "beam model for the frequencies"),
        ({"frequency": np.ones(1), "visibility": np.ones((2, 5, 1, 4), complex)}, "beam model for the frequencies"),
        ({"point_source_flux": np.ones((6, 3, 1, 4))}, "point_source_flux must have shape"),
        ({"point_source_ra_dec": np.ones((1, 5, 2))}, "point_source_ra_dec must have shape"),
        # also without a source
        ({"kernels": "vis=nonsense", "point_source_flux": np.ones((0, 1, 1, 4)), "point_source_ra_dec": np.ones((1, 0, 2))}, "kernels='vis=nonsense'"),
    ],
)  # fmt: skip
def test_refused_call_changes_nothing(observation, changed, message, implementation):
    arguments, expected = observation
    arguments = {"visibility": _something(expected.shape), **arguments, **changed}
    before = np.array(arguments["visibility"])
    with pytest.raises(ValueError, match=message):
        add_point_source_visibilities(**arguments, implementation=implementation)
    np.testing.assert_array_equal(arguments["visibility"], before)


def test_implementation_that_does_not_exist(observation):
    arguments, expected = observation
    with pytest.raises(ValueError, match="must be 'numpy' or 'cpp', got 'fortran'"):
        add_point_source_visibilities(
            np.zeros(expected.shape, complex), **arguments, implementation="fortran"
        )
