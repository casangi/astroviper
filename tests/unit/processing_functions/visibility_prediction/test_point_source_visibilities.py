"""The exact sum over point sources against the exact interferometer."""

import tracemalloc
from functools import cache

import numpy as np
import pytest

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.coordinates.observation_geometry import (
    apparent_uvw_scale,
)
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    EFFECTS_IN_TIME,
    make_antenna_response,
    select_antenna_response,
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


# The effects of a measurement: the speed of the array in units of the speed of light and the
# frequency that it measures over that of the data, the width of a channel (Hz) and whether it
# is smoothed, the length of an integration (s) and the way of the antennas in it (rad). The
# channels (Hz) and the largest u, v and w (m) can be others than those of measurement(). Then
# how much of a source of 1 Jy the effects change at least, and the error that is left.
MEASUREMENTS = {
    "aberration": ({"speed": 0.01, "frequency_factor": 1.007}, 1e-2, 1e-9),
    "channel_width": ({"channel_width": 4e6}, 1e-2, 2.5e-5),
    "hanning_smoothing": (
        {"channel_width": 2e6, "hanning_smoothing": True, "frequency": (3.0e9, 2.9e9)},
        2e-2,
        3e-5,
    ),
    # up to 0.7 times the inverse of the channel width, and nothing is left from half of it on
    "hanning_smoothing of long delays": (
        {
            "channel_width": 4e6,
            "hanning_smoothing": True,
            "frequency": (3.0e9,),
            "largest_uvw": 9000.0,
        },
        0.2,
        5e-4,
    ),
    "integration_time": ({"integration_time": 10.0}, 5e-3, 5e-5),
    "beam_motion": ({"integration_time": 0.45, "motion": 4.4e-4}, 5e-3, 8e-5),
    "all": (
        {
            "speed": 1e-4,
            "frequency_factor": 1.0001,
            "channel_width": 2e6,
            "integration_time": 0.45,
            "motion": 4.4e-4,
        },
        5e-3,
        8e-5,
    ),
}
MEASUREMENTS["all, smoothed"] = (
    {**MEASUREMENTS["all"][0], "hanning_smoothing": True},
    2e-2,
    8e-5,
)


@cache
def measurement(name):
    """The arguments of ``add_point_source_visibilities``, the exact visibilities, and the
    baselines as the data have them.

    Four antennas with the same aperture model, with leakage and squint, and five sources of
    1 Jy within one width of the beam, on baselines of up to 5 km at 3 GHz."""
    effects, _, _ = MEASUREMENTS[name]
    speed, factor, channel_width, hanning_smoothing, integration_time, motion = (
        effects.get(name, default)
        for name, default in (
            ("speed", 0.0),
            ("frequency_factor", 1.0),
            ("channel_width", 0.0),
            ("hanning_smoothing", False),
            ("integration_time", 0.0),
            ("motion", 0.0),
        )
    )
    rng = np.random.default_rng(11)
    n_time, n_antenna, polarization = 2, 4, POLARIZATION["circular"]
    phase_center = np.array([[1.0, 0.6], [1.002, 0.599]])
    sin_dec, cos_dec = np.sin(phase_center[:, 1]), np.cos(phase_center[:, 1])
    pointing = np.repeat(phase_center[:, None] + [1e-4, 2e-4], n_antenna, axis=1)
    zenith = exact.unit_vector(pointing + [0.5, 0.3])
    velocity = rng.normal(size=(n_time, 3))
    velocity *= speed / np.linalg.norm(velocity, axis=1, keepdims=True)
    distance, angle = np.linspace(0.05, 1.0, 5) * 4e-3, rng.uniform(0.0, 6.3, 5)
    source = phase_center[0] + distance[:, None] * np.stack(
        [np.sin(angle) / cos_dec[0], np.cos(angle)], axis=-1
    )
    q, u, v = rng.uniform(-0.3, 0.3, (3, 5))
    flux = np.stack([1.0 + v, q + 1j * u, q - 1j * u, 1.0 - v], axis=-1)
    model = {
        **aperture_model(1, (0.4, 0.9, 1.3)),
        "max_radius_1ghz": 0.05,
        "radius": np.full((3, 3), 12.5),
    }
    array = {
        "antenna1": np.array([0, 0, 0, 1, 2]),
        "antenna2": np.array([1, 2, 3, 3, 3]),
        "frequency": np.array(effects.get("frequency", (2.9e9, 3.0e9))),
    }
    largest_uvw = effects.get("largest_uvw", 3000.0)
    uvw = rng.uniform(-largest_uvw, largest_uvw, (n_time, 5, 3))
    # The antennas move to the east and three times slower to the north.
    way = motion * np.array([1.0, 0.3])
    expected = [
        exact.mueller_terms(
            uvw[[t]],
            array["antenna1"],
            array["antenna2"],
            array["frequency"] * factor,
            circular=True,
            flux=flux,
            source_ra_dec=source,
            phase_center_ra_dec=phase_center[[t]],
            pointing_ra_dec=pointing[[t]],
            zenith=zenith[[t]],
            receptor_angle=np.zeros(n_antenna),
            models=[model],
            beam_model_map=np.zeros(n_antenna, int),
            velocity=velocity[[t]],
            channel_width=channel_width * factor,
            hanning_smoothing=hanning_smoothing,
            integration_time=integration_time,
            pointing_rate=np.broadcast_to(
                way / [np.cos(pointing[t, 0, 1]), 1.0] / (integration_time or 1.0),
                (1, n_antenna, 2),
            ),
        ).sum(axis=-1)
        for t in range(n_time)
    ]
    turn = exact.TURN_OF_THE_EARTH * integration_time
    of_effects = {
        "array_velocity": velocity,
        "frequency_factor": np.full(n_time, factor),
        "channel_width": channel_width,
        "hanning_smoothing": hanning_smoothing,
        "uvw_rotation": turn * np.stack([0 * cos_dec, cos_dec, sin_dec], axis=-1),
        "pointing_motion": np.tile(way, (n_time, 1)),
    }
    scale = apparent_uvw_scale(velocity, phase_center, factor)
    arguments = {
        **array,
        "uvw": uvw * scale[:, None],
        "point_source_flux": flux[:, None, None],
        "point_source_ra_dec": source[None],
        "antenna_response": make_antenna_response(
            polarization,
            phase_center,
            pointing,
            zenith,
            np.zeros(n_antenna, int),
            pack_beam_models([as_dataset(model, polarization)], array["frequency"]),
            np.arange(16),
            measurement_effects={
                name: value for name, value in of_effects.items() if np.any(value)
            },
        ),
    }
    return arguments, np.concatenate(expected), uvw


ARCMIN = np.pi / 180 / 60
FIRST_NULL = 16.58 * ARCMIN  # of a dish of 25 m with a blockage of 2.36 m at 3 GHz


@cache
def moving_discs(diameters, pointing_error, distances, longest):
    """The arguments of ``add_point_source_visibilities`` and the exact visibilities, for a
    source of 1 Jy at another place at each time.

    Its ``distances`` (rad) from the phase centre are in all directions. Five antennas with the
    Airy discs of dishes of the ``diameters`` (m) in turn, and with a ``pointing_error`` (rad,
    rms), move by 1.5 arcmin to the north in 0.45 s. Their baselines are up to ``longest`` (m)
    long, at 3 GHz."""
    rng = np.random.default_rng(1)
    n_time, n_antenna = len(distances), 5
    polarization, integration_time = POLARIZATION["circular"], 0.45
    phase_center = np.array([[1.0, 0.6]])
    sin_dec, cos_dec = np.sin(0.6), np.cos(0.6)
    way = np.array([0.0, 1.5 * ARCMIN])
    error = pointing_error * rng.normal(size=(n_antenna, 2))
    pointing = phase_center + (error - error.mean(axis=0)) / [cos_dec, 1.0]
    angle = np.linspace(0.0, 5.0, n_time)
    source = phase_center + np.array(distances)[:, None] * np.stack(
        [np.sin(angle) / cos_dec, np.cos(angle)], axis=-1
    )
    antenna1, antenna2 = np.triu_indices(n_antenna, 1)
    position = 0.5 * longest * rng.uniform(-1.0, 1.0, (n_antenna, 3))
    of_beams = {
        "uvw": (position[antenna1] - position[antenna2])[None],
        "antenna1": antenna1,
        "antenna2": antenna2,
        "frequency": np.array([3.0e9]),
    }
    zenith = np.tile(exact.unit_vector(phase_center[0] + [0.5, 0.3]), (1, n_antenna, 1))
    beam_model_map = np.arange(n_antenna) % len(diameters)
    disc = {"blockage_diameter": 2.36, "max_radius_1ghz": 0.05}
    expected = [
        exact.mueller_terms(
            **of_beams,
            circular=True,
            flux=np.array([[1.0, 0.0, 0.0, 1.0]]),
            source_ra_dec=source[[t]],
            phase_center_ra_dec=phase_center,
            pointing_ra_dec=pointing[None],
            zenith=zenith,
            receptor_angle=np.zeros(n_antenna),
            models=[{**disc, "dish_diameter": diameter} for diameter in diameters],
            beam_model_map=beam_model_map,
            integration_time=integration_time,
            pointing_rate=np.tile(way / integration_time, (1, n_antenna, 1)),
        ).sum(axis=-1)
        for t in range(n_time)
    ]
    disc = {"func": "airy", "blockage_diameter": 2.36, "max_rad_1GHz": 0.05}
    turn = exact.TURN_OF_THE_EARTH * integration_time * np.array([0, cos_dec, sin_dec])
    arguments = {
        **of_beams,
        "uvw": np.repeat(of_beams["uvw"], n_time, axis=0),
        "point_source_flux": np.array([1.0, 0.0, 0.0, 1.0]).reshape(1, 1, 1, 4),
        "point_source_ra_dec": source[:, None],
        "antenna_response": make_antenna_response(
            polarization,
            phase_center,
            pointing[None],
            np.repeat(zenith, n_time, axis=0),
            beam_model_map,
            pack_beam_models(
                [{**disc, "dish_diameter": diameter} for diameter in diameters],
                of_beams["frequency"],
            ),
            np.arange(16),
            measurement_effects={
                "uvw_rotation": np.tile(turn, (n_time, 1)),
                "pointing_motion": np.tile(way, (n_time, 1)),
            },
        ),
    }
    return arguments, np.concatenate(expected)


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


def predicted(arguments, dtype=np.complex128, **options):
    n_time, n_baseline, _ = arguments["uvw"].shape
    n_correlation = arguments["antenna_response"]["correlation_index"].size
    shape = (n_time, n_baseline, arguments["frequency"].size, n_correlation)
    visibility = np.zeros(shape, dtype)
    add_point_source_visibilities(visibility, **arguments, **options)
    return visibility


def without_effects(arguments, *names):
    """The arguments with an antenna response without the effects ``names``."""
    response = arguments["antenna_response"]
    response = {name: value for name, value in response.items() if name not in names}
    return {**arguments, "antenna_response": response}


all_implementations = pytest.mark.parametrize(
    "options",
    [
        {"implementation": "numpy"},
        {"kernels": "vis=ref"},
        pytest.param({"kernels": "vis=fast"}, marks=needs_fast_kernel),
        pytest.param(
            {"kernels": "vis=fast", "dtype": np.complex64}, marks=needs_fast_kernel
        ),
    ],
    ids=["numpy", "ref", "fast", "fast-complex64"],
)


@all_implementations
@pytest.mark.parametrize("name", MEASUREMENTS)
def test_what_a_measurement_does_is_that_of_the_exact_interferometer(name, options):
    """Against its sums over frequencies and times and its apparent directions."""
    arguments, expected, _ = measurement(name)
    _, effect, error = MEASUREMENTS[name]
    single = options.get("dtype") == np.complex64
    found = predicted(arguments, **options)
    np.testing.assert_allclose(
        found, expected, rtol=0, atol=error + (1e-6 if single else 0.0)
    )
    # Without the effect, and with the baselines that belong to this.
    without = without_effects(arguments, *EFFECTS_IN_TIME, "channel_width")
    assert np.abs(predicted(without, **options) - expected).max() > effect


@all_implementations
def test_beams_that_move_near_their_null(options):
    """The beams of antennas with pointing errors of 20 arcsec are very different there, and
    those of some baselines have opposite signs: what a source loses or gains is not a part of
    its flux."""
    distances = tuple(FIRST_NULL + ARCMIN * np.linspace(-1.0, 1.0, 11))
    arguments, expected = moving_discs((25.0,), 20 / 60 * ARCMIN, distances, 6000.0)

    def error(arguments):
        return np.abs(predicted(arguments, **options) - expected)[..., [0, 3]]

    def rms(values):
        return np.sqrt(np.mean(values**2))

    without = error(without_effects(arguments, "pointing_motion"))
    assert np.abs(expected).max() < 5e-3 and rms(without) > 2e-4
    assert error(arguments).max() < 1e-4 and rms(error(arguments)) < 0.1 * rms(without)


@all_implementations
def test_motion_of_two_beam_models(options):
    """A baseline between two of them has the change of both. All antennas are at one place, so
    that a source has no phase that depends on where it is in the integration."""
    distances = tuple(ARCMIN * np.linspace(1.0, 20.0, 11))
    arguments, expected = moving_discs((25.0, 18.0), 0.0, distances, 0.0)
    single = options.get("dtype") == np.complex64
    found = predicted(arguments, **options)
    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-6 if single else 2e-8)
    without = predicted(without_effects(arguments, "pointing_motion"), **options)
    assert np.abs(without - expected).max() > 1e-3


@all_implementations
def test_dishes_without_a_direction_do_not_change_the_others(options):
    """Nothing is known about the motion of the smaller ones: the visibilities of the larger ones
    are those of an array without the smaller ones."""
    distances = tuple(ARCMIN * np.linspace(1.0, 20.0, 5))
    arguments, _ = moving_discs((25.0, 18.0), 0.0, distances, 6000.0)
    antenna1, antenna2 = arguments["antenna1"], arguments["antenna2"]
    is_large = (antenna1 % 2 == 0) & (antenna2 % 2 == 0)
    of_large = {"antenna1": antenna1[is_large], "antenna2": antenna2[is_large]}
    of_large["uvw"] = np.ascontiguousarray(arguments["uvw"][:, is_large])
    pointing = arguments["antenna_response"]["pointing_ra_dec"].copy()
    pointing[:, 1::2] = np.nan
    response = {**arguments["antenna_response"], "pointing_ra_dec": pointing}
    found = predicted({**arguments, "antenna_response": response}, **options)
    np.testing.assert_array_equal(np.isnan(found).any(axis=(0, 2, 3)), ~is_large)
    np.testing.assert_allclose(
        found[:, is_large], predicted({**arguments, **of_large}, **options), atol=1e-14
    )


@pytest.mark.parametrize("has_data", [False, True])
def test_an_antenna_that_points_elsewhere_does_not_change_the_other_baselines(has_data):
    """The mean antennas stand for those that have a baseline and point like the others."""
    arguments, _, _ = measurement("beam_motion")
    response = select_antenna_response(
        arguments["antenna_response"], antennas=np.array([0, 1, 2, 3, 3])
    )
    away = np.array([0.0, 0.0, 0.0, 0.0, np.radians(10.0)])[:, None]
    response["pointing_ra_dec"] = response["pointing_ra_dec"] + away
    changed = {**arguments, "antenna_response": response}
    if has_data:
        changed["antenna1"] = np.append(arguments["antenna1"], [0, 3])
        changed["antenna2"] = np.append(arguments["antenna2"], [4, 4])
        uvw = arguments["uvw"]
        changed["uvw"] = np.concatenate([uvw, uvw[:, :2]], axis=1)
    found = predicted(changed)[:, : arguments["antenna1"].size]
    np.testing.assert_allclose(found, predicted(arguments), rtol=0, atol=1e-14)


def test_baselines_need_their_scale_once():
    """Those of the data, without the scale of the apparent sky, are wrong with the velocity,
    and so are baselines that have it twice."""
    arguments, expected, stored = measurement("aberration")
    scaled = arguments["uvw"]
    assert np.abs(predicted(arguments) - expected).max() < 1e-9
    for uvw in (stored, scaled * scaled / stored):
        assert np.abs(predicted({**arguments, "uvw": uvw}) - expected).max() > 1e-2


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
