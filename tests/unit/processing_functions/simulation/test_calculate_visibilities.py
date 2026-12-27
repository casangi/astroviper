"""The visibility kernels against the exact interferometer, SIRIUS and each other."""

import tracemalloc

import numpy as np
import pytest
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.beam_models import (
    airy_disk_model,
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.jones_beams import (
    pack_beam_models,
)
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    calculate_zenith_directions,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    direction_offset,
)
from astroviper.processing_functions.simulation.calculate_noise import (
    calculate_noise,
    calculate_noise_sigma,
    resolve_noise_params,
)
from astroviper.processing_functions.simulation.calculate_visibilities import (
    calculate_visibilities,
)
from astroviper.processing_functions.simulation.calculate_visibilities_cpp import (
    cpp_kernel_available,
)
from astroviper.processing_functions.simulation.simulate_processing_set import (
    simulate_processing_set,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.legacy_fixtures import load_legacy
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

IMPLEMENTATIONS = ["numpy", "cpp"] if cpp_kernel_available() else ["numpy"]
needs_cpp_kernel = pytest.mark.skipif(
    not cpp_kernel_available(), reason="C++ kernel not built"
)
CORRELATIONS = {
    "linear": ["XX", "XY", "YX", "YY"],
    "circular": ["RR", "RL", "LR", "LL"],
}
NO_BEAM = {"func": "none", "dish_diameter": 25.0, "max_rad_1GHz": 1.0}
# Rounding in ``observation``, in Jy. The sines and cosines of a direction are rounded by
# 1e-16, a phase of 4e-12 rad on the longest baseline (5400 wavelengths). The largest
# phase is 450 rad: one rounding of it is 5e-14 rad.
ROUNDING_OF_DIRECTIONS, ROUNDING_OF_PHASES = 1e-11, 5e-13


# ----------------------------------------------------------------------------
# the exact interferometer
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module", params=["linear", "circular"])
def observation(request):
    """An observation, and the exact part of each Mueller element in its visibilities.

    The three antennas differ in everything: two aperture models without
    symmetry, one of which changes with the elevation, and an obscured disc; a
    zenith and a receptor angle of their own; and a pointing up to 0.4 degrees
    from the phase centre, which is new at every time. The two sources are
    polarized, 0.5 and 1.1 degrees from the phase centre at a declination of
    60 degrees. The channels are between the frequencies of the aperture models
    and outside of their range.
    """
    circular = request.param == "circular"
    rng = np.random.default_rng(42)
    models = [
        aperture_model(1),
        aperture_model(2, elevation=(0.5, 0.9, 1.3)),
        {"dish_diameter": 12.0, "blockage_diameter": 3.0, "max_radius_1ghz": 0.2},
    ]
    phase_center = np.array([[1.0, 1.05], [1.001, 1.049]])
    zenith = exact.unit_vector(
        [[[0.2, 0.6], [1.9, 0.7], [0.5, 0.8]], [[0.9, 0.7], [1.0, 1.3], [1.5, 0.3]]]
    )
    pointing = phase_center[:, None] + rng.uniform(-5e-3, 5e-3, (2, 3, 2))
    stokes_i, q, u, v = np.array([[1.0, 0.3, -0.2, 0.1], [0.7, -0.1, 0.25, -0.05]]).T
    if circular:
        flux = np.stack([stokes_i + v, q + 1j * u, q - 1j * u, stokes_i - v], axis=-1)
    else:
        flux = np.stack([stokes_i + q, u + 1j * v, u - 1j * v, stokes_i - q], axis=-1)
    source = phase_center[0] + np.array([[0.012, -0.006], [-0.03, 0.012]])
    common = {
        "uvw": rng.uniform(-800.0, 800.0, (2, 3, 3)),
        "antenna1": np.array([0, 0, 1]),
        "antenna2": np.array([1, 2, 2]),
        "frequency": np.array([0.9e9, 1.1e9, 1.3e9, 1.6e9]),
        "phase_center_ra_dec": phase_center,
        "pointing_ra_dec": pointing,
        "beam_model_map": np.arange(3),
    }
    receptor_angle = np.array([0.3, -1.2, 2.0])
    terms = exact.mueller_terms(
        **common,
        circular=circular,
        flux=flux,
        source_ra_dec=source,
        zenith=zenith,
        receptor_angle=receptor_angle,
        models=models,
    )
    polarization = CORRELATIONS[request.param]
    beam_models = [as_dataset(model, polarization) for model in models[:2]]
    beam_models.append(
        {"func": "airy", "dish_diameter": 12.0, "blockage_diameter": 3.0, "max_rad_1GHz": 0.2}
    )  # fmt: skip
    arguments = {
        **common,
        "polarization": polarization,
        "point_source_flux": flux[:, None, None],
        "point_source_ra_dec": source[None],
        "packed_beam_models": pack_beam_models(beam_models, common["frequency"]),
        "zenith_direction": zenith,
        "antenna_receptor_angle": receptor_angle,
        "mueller_selection": np.arange(16),
    }
    return arguments, terms


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_visibilities_are_those_of_the_exact_interferometer(
    observation, implementation
):
    arguments, terms = observation
    np.testing.assert_allclose(
        calculate_visibilities(**arguments, implementation=implementation),
        terms.sum(axis=-1),
        rtol=0,
        atol=ROUNDING_OF_DIRECTIONS,
    )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_every_mueller_element_is_exact(observation, implementation):
    """Element ``4 p + q`` takes the flux ``q`` to the correlation ``p`` and to no
    other, once, also when the selection names it twice."""
    arguments, terms = observation
    for element in range(16):
        p, q = divmod(element, 4)
        expected = np.zeros(terms.shape[:-1], complex)
        expected[..., p] = terms[..., p, q]
        assert np.abs(expected).max() > 1e-3
        selection = {**arguments, "mueller_selection": np.array([element, element])}
        visibility = calculate_visibilities(**selection, implementation=implementation)
        np.testing.assert_allclose(
            visibility, expected, rtol=0, atol=ROUNDING_OF_DIRECTIONS
        )


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_flux_of_every_time_and_channel(observation, implementation):
    arguments, _ = observation
    scale = np.arange(1.0, 17.0).reshape(2, 2, 4, 1)  # [source, time, frequency, 1]
    flux = arguments["point_source_flux"]
    visibility = calculate_visibilities(
        **{**arguments, "point_source_flux": scale * flux},
        implementation=implementation,
    )
    of_source = [
        calculate_visibilities(
            **{
                **arguments,
                "point_source_flux": flux[s : s + 1],
                "point_source_ra_dec": arguments["point_source_ra_dec"][:, s : s + 1],
            },
            implementation=implementation,
        )
        for s in range(2)
    ]
    expected = scale[0][:, None] * of_source[0] + scale[1][:, None] * of_source[1]
    np.testing.assert_allclose(visibility, expected, rtol=0, atol=1e-13)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_correlations_in_the_order_asked_for(observation, implementation):
    arguments, _ = observation
    all_four = calculate_visibilities(**arguments, implementation=implementation)
    labels = [arguments["polarization"][i] for i in (3, 0, 2)]
    some = calculate_visibilities(
        **{**arguments, "polarization": labels}, implementation=implementation
    )
    np.testing.assert_array_equal(some, all_four[..., [3, 0, 2]])


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_source_at_the_phase_centre_has_the_visibility_of_its_flux(
    observation, implementation
):
    """With perfect pointing, for any beam, receptor angle and parallactic angle."""
    arguments, _ = observation
    arguments = {
        **arguments,
        "pointing_ra_dec": None,
        "point_source_flux": arguments["point_source_flux"][:1],
        "point_source_ra_dec": arguments["phase_center_ra_dec"][:, None],
    }
    visibility = calculate_visibilities(**arguments, implementation=implementation)
    flux = np.broadcast_to(arguments["point_source_flux"][0, 0, 0], visibility.shape)
    np.testing.assert_allclose(visibility, flux, rtol=0, atol=1e-14)


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_antenna_sees_nothing_outside_of_its_beam(observation, implementation):
    """Neither at the radius of its model nor behind it, where the direction cosines
    are small again. The disc without a radius limit sees all of the sky in front."""
    arguments, _ = observation
    linear = arguments["polarization"][0] == "XX"
    disc = {"func": "airy", "dish_diameter": 0.1, "max_rad_1GHz": None}
    models = [as_dataset(aperture_model(1), arguments["polarization"]), disc]
    frequency = np.array([1.2e9])
    offset = np.array([0.0499, 0.0501, 1.5, 1.6, np.pi - 1e-3])
    seen = {0: [True, False, False, False, False], 1: [True, True, True, False, False]}
    for model, expected in seen.items():
        visibility = [
            calculate_visibilities(
                uvw=np.zeros((1, 1, 3)),
                antenna1=np.array([0]),
                antenna2=np.array([1]),
                frequency=frequency,
                polarization=["XX", "YY"] if linear else ["RR", "LL"],
                point_source_flux=np.array([[[[1.0, 0.0, 0.0, 1.0]]]]),
                point_source_ra_dec=np.array([[[0.4, value - 0.5]]]),
                phase_center_ra_dec=np.array([[0.4, -0.5]]),
                pointing_ra_dec=None,
                beam_model_map=np.array([model, model]),
                packed_beam_models=pack_beam_models(models, frequency),
                zenith_direction=exact.unit_vector([[[0.3, 0.1], [0.3, 0.1]]]),
                mueller_selection=np.arange(16),
                implementation=implementation,
            )
            for value in offset
        ]
        np.testing.assert_array_equal(np.any(visibility, axis=(1, 2, 3, 4)), expected)


@needs_cpp_kernel
def test_cpp_kernel_is_the_numpy_reference_on_any_number_of_threads(observation):
    arguments, _ = observation
    numpy = calculate_visibilities(**arguments, implementation="numpy")
    one = calculate_visibilities(**arguments, implementation="cpp")
    np.testing.assert_allclose(one, numpy, rtol=0, atol=ROUNDING_OF_PHASES)
    for threads in (0, 7):  # below 1: one thread
        more = calculate_visibilities(
            **arguments, implementation="cpp", processing_function_threads=threads
        )
        np.testing.assert_array_equal(more, one)


@needs_cpp_kernel
@pytest.mark.parametrize("threads", [1, 3])
def test_cpp_kernel_adds_the_sources_of_all_its_blocks(observation, threads):
    """With 3000 channels a block of the kernel (16 MiB) holds 9 of the 80 pairs of
    a time and a source. The visibilities are the sum of those of each source."""
    arguments, _ = observation
    rng = np.random.default_rng(5)
    disc = {"func": "airy", "dish_diameter": 12.0, "max_rad_1GHz": 0.2}
    frequency = np.linspace(0.9e9, 1.6e9, 3000)
    arguments = {
        **arguments,
        "frequency": frequency,
        "packed_beam_models": pack_beam_models([disc], frequency),
        "beam_model_map": np.zeros(3, int),
        "processing_function_threads": threads,
        "implementation": "cpp",
    }
    flux = rng.standard_normal((40, 2, 1, 4))
    flux[..., 2] = flux[..., 1]  # real cross hands are equal
    ra_dec = arguments["phase_center_ra_dec"][:1] + rng.uniform(-0.02, 0.02, (2, 40, 2))
    together = calculate_visibilities(
        **{**arguments, "point_source_flux": flux, "point_source_ra_dec": ra_dec}
    )
    one_by_one = sum(
        calculate_visibilities(
            **{
                **arguments,
                "point_source_flux": flux[i : i + 1],
                "point_source_ra_dec": ra_dec[:, i : i + 1],
            }
        )
        for i in range(40)
    )
    assert np.abs(together).max() > 1.0
    np.testing.assert_allclose(together, one_by_one, rtol=0, atol=1e-12)


@needs_cpp_kernel
def test_directions_of_fixed_sources_are_held_once_for_all_times():
    """The pixels of a sky image can be a million sources."""
    n_time, n_source = 40, 20000
    phase_center = np.array([[0.4, -0.5]])
    arguments = dict(
        uvw=np.zeros((n_time, 1, 3)),
        antenna1=np.array([0]),
        antenna2=np.array([1]),
        frequency=np.array([1.2e9]),
        polarization=["XX", "YY"],
        point_source_flux=np.full((n_source, 1, 1, 4), 1.0 + 0j),
        point_source_ra_dec=np.tile(phase_center, (1, n_source, 1)),
        phase_center_ra_dec=phase_center,
        pointing_ra_dec=None,
        beam_model_map=np.zeros(2, int),
        packed_beam_models=pack_beam_models([NO_BEAM], np.array([1.2e9])),
        zenith_direction=np.tile([0.0, 0.0, 1.0], (n_time, 2, 1)),
        mueller_selection=np.arange(16),
    )
    tracemalloc.start()
    visibility = calculate_visibilities(**arguments)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    np.testing.assert_allclose(visibility, n_source)
    assert peak < 200 * n_source  # a direction for each time takes 24 n_time bytes


def test_unusable_arguments_are_refused(observation):
    arguments, _ = observation
    with pytest.raises(ValueError, match="implementation must be 'numpy' or 'cpp'"):
        calculate_visibilities(**arguments, implementation="fortran")
    other = CORRELATIONS[
        "linear" if arguments["polarization"][0] == "RR" else "circular"
    ]
    with pytest.raises(ValueError, match="receptors"):
        calculate_visibilities(**{**arguments, "polarization": other})
    with pytest.raises(ValueError, match="0 to 15"):
        calculate_visibilities(**{**arguments, "mueller_selection": [-1]})
    flux = arguments["point_source_flux"][:1]
    for implementation in IMPLEMENTATIONS:
        with pytest.raises((ValueError, RuntimeError), match="point_source_flux"):
            calculate_visibilities(
                **{**arguments, "point_source_flux": flux},
                implementation=implementation,
            )
    for name, value in [
        ("pointing_ra_dec", arguments["pointing_ra_dec"][0]),
        ("antenna_receptor_angle", np.zeros((2, 2))),
        ("zenith_direction", arguments["zenith_direction"][:1]),
        ("phase_center_ra_dec", np.zeros((9, 2))),
        ("point_source_ra_dec", arguments["point_source_ra_dec"][:, :1]),
    ]:
        with pytest.raises(ValueError, match=f"{name} must have shape"):
            calculate_visibilities(**{**arguments, name: value})


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
def test_antenna_without_a_pointing_has_no_visibilities(observation, implementation):
    """NaN, not zero, on the baselines of the antenna at that time."""
    arguments, terms = observation
    pointing = arguments["pointing_ra_dec"].copy()
    pointing[1, 0] = np.nan
    vis = calculate_visibilities(
        **{**arguments, "pointing_ra_dec": pointing}, implementation=implementation
    )
    of_antenna = arguments["antenna1"] == 0
    assert np.isnan(vis[1, of_antenna]).all()
    assert np.isfinite(vis[0]).all() and np.isfinite(vis[1, ~of_antenna]).all()


# ----------------------------------------------------------------------------
# SIRIUS
# ----------------------------------------------------------------------------
def run_legacy_scenario(name, implementation="numpy"):
    f = load_legacy(name)
    offset = direction_offset(
        f["phase_center_ra_dec"][:, None], f["point_source_ra_dec"]
    )
    n = 1.0 + offset[..., 2].T[:, :, None, None]
    vis = calculate_visibilities(
        f["uvw"],  # already in the archival (antenna1 - antenna2) convention
        f["antenna1"],
        f["antenna2"],
        f["frequency"],
        f["polarization"],
        f["point_source_flux"] / n,  # SIRIUS divides the flux density by n
        f["point_source_ra_dec"],
        f["phase_center_ra_dec"],
        None,
        f["beam_model_map"],
        pack_beam_models(f["beam_models"], f["frequency"]),
        calculate_zenith_directions(f["time"], f["antenna_position"], "fk5"),
        f["mueller_selection"],
        processing_function_threads=2,
        implementation=implementation,
    )
    return vis, f


@pytest.mark.parametrize("implementation", IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "name", ["vla_airy", "alma_het_mosaic_noise", "evla_polynomial_beam"]
)
def test_visibilities_of_symmetric_beams_match_sirius(name, implementation):
    vis, f = run_legacy_scenario(name, implementation)
    np.testing.assert_allclose(vis, f["visibility"], atol=1e-12)


def test_noise_model_matches_legacy_weights():
    f = load_legacy("alma_het_mosaic_noise")
    dish = np.where(f["beam_model_map"] == 0, 6.25, 10.7)
    sigma = calculate_noise_sigma(
        dish, f["antenna1"], f["antenna2"], 0.5e9, 2000.0, {"t_receiver": 50.0}
    )
    np.testing.assert_allclose(1 / sigma**2, f["noise_weight"][0, :, 0], rtol=1e-12)
    np.testing.assert_allclose(sigma, f["noise_sigma"][0, :, 0], rtol=1e-12)
    noise, weight, sig = calculate_noise(
        (4, 66, 3, 2),
        dish,
        f["antenna1"],
        f["antenna2"],
        0.5e9,
        2000.0,
        {},
        random_seed=3,
    )
    assert noise.shape == (4, 66, 3, 2) and noise.dtype == np.complex128
    np.testing.assert_allclose(weight, 1 / sig**2)
    # statistics: per-baseline std of a big realisation approaches sigma
    big, _, _ = calculate_noise(
        (2000, 66, 1, 1),
        dish,
        f["antenna1"],
        f["antenna2"],
        0.5e9,
        2000.0,
        {},
        random_seed=1,
    )
    np.testing.assert_allclose(big.real.std(axis=0)[:, 0, 0], sigma, rtol=0.1)
    np.testing.assert_allclose(big.imag.std(axis=0)[:, 0, 0], sigma, rtol=0.1)
    # reproducible with a seed, different without
    a, _, _ = calculate_noise(
        (1, 66, 1, 1),
        dish,
        f["antenna1"],
        f["antenna2"],
        0.5e9,
        2000.0,
        {},
        random_seed=5,
    )
    b, _, _ = calculate_noise(
        (1, 66, 1, 1),
        dish,
        f["antenna1"],
        f["antenna2"],
        0.5e9,
        2000.0,
        {},
        random_seed=5,
    )
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        resolve_noise_params({"mode": "simplenoise"})
    assert resolve_noise_params(None) is None
    # autocorrelations: real-only noise
    a1 = np.array([0, 0, 1])
    a2 = np.array([0, 1, 1])
    auto, _, _ = calculate_noise(
        (3, 3, 1, 1),
        [10.0, 10.0],
        a1,
        a2,
        1e6,
        10.0,
        {},
        auto_correlations=True,
        random_seed=0,
        polarization_index=[0],
    )
    np.testing.assert_array_equal(auto[:, [0, 2]].imag, 0.0)
    assert np.all(auto[:, 1].imag != 0.0)


def test_noise_of_a_block_is_that_block_of_the_whole():
    a1, a2 = np.triu_indices(6, 1)
    args = ([25.0] * 6, a1, a2, 1e6, 10.0, {})
    whole, _, _ = calculate_noise((6, 15, 4, 2), *args, random_seed=7)
    block, _, _ = calculate_noise(
        (2, 15, 3, 2),
        *args,
        random_seed=7,
        time_index_offset=3,
        frequency_index_offset=1,
    )
    np.testing.assert_array_equal(block, whole[3:5, :, 1:4])


def test_simulate_processing_set_processing_function_end_to_end():
    f = load_legacy("alma_het_mosaic_noise")
    vis, _ = run_legacy_scenario("alma_het_mosaic_noise")
    offset = direction_offset(
        f["phase_center_ra_dec"][:, None], f["point_source_ra_dec"]
    )
    arguments = dict(
        frequency=f["frequency"],
        antenna_position=f["antenna_position"],
        site_position=f["site_position"],
        point_source_flux=f["point_source_flux"]
        / (1.0 + offset[..., 2].T[:, :, None, None]),
        point_source_ra_dec=f["point_source_ra_dec"],
        phase_center_ra_dec=f["phase_center_ra_dec"],
        beam_models=f["beam_models"],
        beam_model_map=f["beam_model_map"],
    )
    noise = dict(
        noise_params={"t_receiver": 50.0, "random_seed": 1},
        channel_width=0.5e9,
        integration_time=2000.0,
    )
    xds, timing = simulate_processing_set(
        f["time"],
        polarization=["XX", "YY"],
        # SIRIUS took the collecting area from the diameters of the beam models
        antenna_dish_diameter=np.array([6.25, 10.7])[f["beam_model_map"]],
        **noise,
        **arguments,
    )
    assert set(timing) == {"T_uvw", "T_beams", "T_visibilities", "T_noise"}
    assert xds.VISIBILITY.dims == ("time", "baseline_id", "frequency", "polarization")
    assert list(xds.polarization.values) == ["XX", "YY"]
    np.testing.assert_allclose(xds.UVW.values, f["uvw"], atol=1e-9)
    np.testing.assert_allclose(
        xds.WEIGHT.values[:, :, 0, :], f["noise_weight"], rtol=1e-12
    )
    residual = xds.VISIBILITY.values - f["visibility"]
    sigma = f["noise_sigma"][0, :, 0]
    # the noise realisation differs (different RNG) but its level must match
    assert 0.7 < residual.real.std() / sigma.mean() < 1.3
    assert not xds.FLAG.values.any()
    # no noise: the values of the kernel, unit weights, and the casacore polarization codes
    xds0, _ = simulate_processing_set(f["time"], polarization=[9, 12], **arguments)
    np.testing.assert_allclose(xds0.VISIBILITY.values, vis, atol=1e-12)
    np.testing.assert_array_equal(xds0.WEIGHT.values, 1.0)
    # unix-second times are accepted (MSv4 time coordinate)
    from astropy.time import Time

    unix = Time(f["time"].astype(str), scale="utc").unix
    xds1, _ = simulate_processing_set(unix, polarization=["XX", "YY"], **arguments)
    np.testing.assert_allclose(xds1.VISIBILITY.values, vis, atol=1e-8)
    with pytest.raises(ValueError, match="antenna_dish_diameter"):
        simulate_processing_set(
            f["time"], polarization=["XX", "YY"], **noise, **arguments
        )


def test_parallactic_angles_of_the_output_are_those_of_the_pointings():
    """The angle from north through east to the direction of increasing elevation,
    where each antenna points at each time."""
    time = np.array(["2026-03-01T14:00:00.000", "2026-03-01T17:00:00.000"])
    antenna_position = read_telescope_layout("vlba").ANTENNA_POSITION.values[:3]
    phase_center = np.array([[5.2, 0.6]])
    pointing = phase_center[:, None] + np.array(
        [
            [[0.0, 0.0], [0.1, 0.05], [-0.1, 0.02]],
            [[0.03, -0.1], [0.0, 0.1], [0.2, 0.0]],
        ]
    )
    xds, _ = simulate_processing_set(
        time,
        np.array([1e9]),
        ["RR", "LL"],
        antenna_position,
        antenna_position[0],
        np.ones((1, 1, 1, 4)),
        phase_center[:, None],
        phase_center,
        [NO_BEAM],
        np.zeros(3, int),
        pointing_ra_dec=pointing,
    )
    zenith = calculate_zenith_directions(time, antenna_position)
    angle = np.empty((2, 3))
    for index in np.ndindex(angle.shape):
        direction = exact.unit_vector(pointing[index])
        north, east = exact.north_and_east(direction)
        _, up = exact.azimuth_and_elevation(direction, zenith[index])
        angle[index] = np.arctan2(up @ east, up @ north)
    assert xds.parallactic_angle.dims == ("time", "antenna_id")
    np.testing.assert_allclose(xds.parallactic_angle.values, angle, atol=1e-12)


def test_beam_at_the_nearest_frequency_of_the_model():
    """The visibilities at 1.3 GHz are those of a model that has only 1.2 GHz."""
    antenna_position = read_telescope_layout("vlba").ANTENNA_POSITION.values[:3]
    phase_center = np.array([[5.2, 0.6]])
    model = as_dataset(aperture_model(1), CORRELATIONS["circular"])
    nearest, only, linear = (
        simulate_processing_set(
            np.array(["2026-03-01T14:00:00.000"]),
            np.array([1.3e9]),
            ["RR", "LL"],
            antenna_position,
            antenna_position[0],
            np.ones((1, 1, 1, 4)),
            phase_center[:, None] + 0.005,
            phase_center,
            [of_antennas],
            np.zeros(3, int),
            beam_params=beam_params,
        )[0].VISIBILITY.values
        for of_antennas, beam_params in [
            (model, {"frequency_interpolation": "nearest"}),
            (model.isel(frequency=[1]), None),
            (model, None),
        ]
    )
    np.testing.assert_allclose(nearest, only, rtol=1e-13)
    assert np.abs(linear - only).min() > 1e-3


# ----------------------------------------------------------------------------
# the C++ kernel
# ----------------------------------------------------------------------------
def _one_baseline_visibilities(beam_model, frequency, offset, implementation):
    """One baseline, one unit point source ``offset`` radians north of the phase centre."""
    phase_center = np.array([[1.0, 0.5]])
    return calculate_visibilities(
        np.array([[[120.0, -40.0, 3.0]]]),
        np.array([0]),
        np.array([1]),
        frequency,
        ["RR", "LL"],
        np.array([[[[1.0, 0.0, 0.0, 1.0]]]]),
        phase_center[None] + [0.0, offset],
        phase_center,
        None,
        np.zeros(2, int),
        pack_beam_models([beam_model], frequency),
        exact.unit_vector([[[0.7, 0.6], [0.7, 0.6]]]),
        np.arange(16),
        implementation=implementation,
    )


@needs_cpp_kernel
@pytest.mark.parametrize(
    "name, frequency",
    [("alma", 100e9), ("aca", 230e9), ("ngvla", 30e9), ("vla_nvss", 3e9)],
)
def test_cpp_kernel_matches_numpy_for_the_uncut_airy_disk(name, frequency):
    """The textbook Airy disk, also in its first sidelobe beyond CASA's table
    radius, where it is not cut."""
    model = airy_disk_model(name)
    frequency = np.array([frequency, 1.1 * frequency])
    cut = airy_disk_model(name, func="casa_airy")["max_rad_1GHz"] / (frequency[0] / 1e9)
    first_sidelobe = 1.635 * SPEED_OF_LIGHT / frequency[0] / model["dish_diameter"]
    assert first_sidelobe > cut
    for offset in (0.0, 0.5 * cut, first_sidelobe):
        vis_numpy = _one_baseline_visibilities(model, frequency, offset, "numpy")
        np.testing.assert_allclose(
            _one_baseline_visibilities(model, frequency, offset, "cpp"),
            vis_numpy,
            atol=1e-12,
            rtol=0,
        )
    assert np.all(np.abs(vis_numpy) > 1e-3)


@needs_cpp_kernel
def test_cpp_kernel_matches_numpy_for_the_beam_polynomial():
    """The EVLA polynomial at the exact radius and with CASA's lookup, zero beyond
    its 58 arcmin table, in both kernels. The channels include the tie at 33 GHz and
    the end of the S band."""
    frequency = np.array([1.5e9, 2.01e9, 3e9, 33e9])
    exact_radius = read_beam_polynomial_coefficients("EVLA_")
    casa = read_beam_polynomial_coefficients("EVLA_", n_sample=10000)
    cut = exact_radius.attrs["max_rad_1GHz"] / (frequency / 1e9)
    for offset in (0.2 * cut[3], 0.5 * cut[2], 1.2 * cut[2]):
        vis = {
            (model, implementation): _one_baseline_visibilities(
                bpc, frequency, offset, implementation
            )
            for model, bpc in (("exact", exact_radius), ("casa", casa))
            for implementation in IMPLEMENTATIONS
        }
        for model in ("exact", "casa"):
            np.testing.assert_allclose(
                vis[model, "cpp"], vis[model, "numpy"], atol=1e-12, rtol=0
            )
            beyond = vis[model, "numpy"][:, :, offset >= cut]
            np.testing.assert_array_equal(beyond, 0.0)
        if offset < cut[2]:
            within = (slice(None), slice(None), offset < cut)
            assert not np.isclose(
                vis["exact", "numpy"][within], vis["casa", "numpy"][within], rtol=1e-9
            ).any()


@needs_cpp_kernel
@pytest.mark.parametrize("uvw_factor", [1.0, 2.0**50], ids=["vla", "beyond_2_51_turns"])
def test_cpp_kernel_phase_is_that_of_the_direct_fourier_transform(uvw_factor):
    """A unit source without a beam: the C++ kernel's visibility is cos_sin_turns(t) of
    the direct Fourier transform with t = (u l + v m + w (n - 1)) * (frequency / c). The
    uvw times 2^50 take 65 percent of the phases to 2^51 turns or more, where another
    order of the products would change them by whole turns."""
    from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp import (
        cos_sin_turns,
    )

    f = load_legacy("vla_airy")
    uvw = f["uvw"] * uvw_factor
    vis = calculate_visibilities(
        uvw,
        f["antenna1"],
        f["antenna2"],
        f["frequency"],
        ["RR"],
        np.array([[[[1.0, 0.0, 0.0, 1.0]]]]),
        f["point_source_ra_dec"],
        f["phase_center_ra_dec"],
        None,
        np.zeros(27, int),
        pack_beam_models([NO_BEAM], f["frequency"]),
        np.broadcast_to(exact.unit_vector([5.0, 0.6]), (3, 27, 3)),
        np.arange(16),
        implementation="cpp",
    )[..., 0]
    k = direction_offset(f["phase_center_ra_dec"][0], f["point_source_ra_dec"][0, 0])
    path = uvw[..., 0] * k[0] + uvw[..., 1] * k[1] + uvw[..., 2] * k[2]
    turns = path[..., None] * (f["frequency"] / SPEED_OF_LIGHT)
    cos, sin = cos_sin_turns(turns.ravel())
    expected = (cos + 1j * sin).reshape(turns.shape)
    np.testing.assert_allclose(vis, expected, rtol=0, atol=1e-15)


def _kernel_arguments():
    """The arguments of the C++ kernel for one visibility, one antenna of each kind."""
    integers = np.zeros(1, dtype=np.int64)
    of_antennas = np.full((1, 3), 0.3)
    frequency = np.array([1.1e9])
    models = [
        NO_BEAM,
        read_beam_polynomial_coefficients("EVLA_"),
        as_dataset(aperture_model(2, elevation=(0.5, 0.9)), CORRELATIONS["linear"]),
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


@needs_cpp_kernel
def test_cpp_kernel_refuses_what_it_cannot_use_in_place():
    """Never a copy: a wrong dtype, layout or shape and an index out of range raise."""
    from astroviper.processing_functions.simulation.visibility_kernel_cpp import (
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


@needs_cpp_kernel
def test_cpp_kernel_uses_unaligned_and_unpickled_buffers_in_place(unaligned_array):
    """Every buffer, also those of the beam models, at every offset from its alignment."""
    import copy
    import pickle

    from astroviper.processing_functions.simulation.visibility_kernel_cpp import (
        calculate_visibilities as kernel,
    )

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


# ----------------------------------------------------------------------------
# Gaussian sources
# ----------------------------------------------------------------------------
class TestGaussianSources:
    """Gaussian sources: point-source kernel times the shared restore uv taper."""

    def _pf_kwargs(self):
        time = np.array(["2019-10-03T19:00:00.000"])
        frequency = np.array([3.0e9])
        phase_center = np.array([[5.2337, 0.7109]])
        antenna_position = read_telescope_layout("vla.d").ANTENNA_POSITION.values[:8]
        return dict(
            time=time,
            frequency=frequency,
            polarization=["RR", "LL"],
            antenna_position=antenna_position,
            site_position=antenna_position.mean(axis=0),
            phase_center_ra_dec=phase_center,
            beam_models=[
                {
                    "func": "none",
                    "dish_diameter": 25.0,
                    "blockage_diameter": 0.0,
                    "max_rad_1GHz": 0.014946999714,
                }
            ],
            beam_model_map=np.zeros(len(antenna_position), dtype=int),
            uvw_params=None,
            noise_params=None,
        )

    def test_zero_size_gaussian_equals_point_source(self):
        kwargs = self._pf_kwargs()
        source = kwargs["phase_center_ra_dec"][:, None, :] + 1e-4
        flux = np.array([[[[2.0, 0.0, 0.0, 2.0]]]])
        point_xds, _ = simulate_processing_set(
            point_source_flux=flux, point_source_ra_dec=source, **kwargs
        )
        gaussian_xds, _ = simulate_processing_set(
            point_source_flux=np.zeros((1, 1, 1, 4)),
            point_source_ra_dec=source,
            gaussian_source_flux=flux,
            gaussian_source_ra_dec=source,
            gaussian_source_shape=np.zeros((1, 3)),
            **kwargs,
        )
        np.testing.assert_allclose(
            gaussian_xds.VISIBILITY.values, point_xds.VISIBILITY.values, rtol=1e-13
        )

    @needs_cpp_kernel
    def test_cpp_matches_numpy_and_taper_is_shared(self):
        arcsec = np.pi / (180 * 3600)
        kwargs = self._pf_kwargs()
        source = kwargs["phase_center_ra_dec"][:, None, :] + 2e-4
        flux = np.array([[[[3.0, 0.0, 0.0, 3.0]]]])
        shape = np.array([[8 * arcsec, 3 * arcsec, 0.7]])
        gaussian = dict(
            point_source_flux=np.zeros((1, 1, 1, 4)),
            point_source_ra_dec=source,
            gaussian_source_flux=flux,
            gaussian_source_ra_dec=source,
            gaussian_source_shape=shape,
        )
        cpp_xds, _ = simulate_processing_set(implementation="cpp", **gaussian, **kwargs)
        numpy_xds, _ = simulate_processing_set(
            implementation="numpy", **gaussian, **kwargs
        )
        np.testing.assert_allclose(
            cpp_xds.VISIBILITY.values, numpy_xds.VISIBILITY.values, rtol=1e-12
        )

        # The applied response is the Gaussian's analytic visibility including
        # the w term, evaluated at the uvw rotated into the source frame:
        # dividing a Gaussian source's visibilities by the point-source
        # visibilities of the same sky position recovers it; at w = 0 that
        # response is exactly the imaging restore module's taper (the single
        # source of truth for the Gaussian parametrisation).
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            elliptical_gaussian_uv_taper,
        )
        from astroviper.processing_functions.simulation.calculate_visibilities import (
            source_frame_uvw,
        )
        from astroviper.processing_functions.simulation.gaussian_source import (
            elliptical_gaussian_uv_response,
        )

        point_xds, _ = simulate_processing_set(
            point_source_flux=flux, point_source_ra_dec=source, **kwargs
        )
        ratio = cpp_xds.VISIBILITY.values[..., 0] / point_xds.VISIBILITY.values[..., 0]
        u, v, w = source_frame_uvw(
            cpp_xds.UVW.values,
            kwargs["frequency"],
            kwargs["phase_center_ra_dec"],
            source,
        )
        np.testing.assert_allclose(
            ratio, elliptical_gaussian_uv_response(u, v, *shape[0], w=w), rtol=1e-10
        )
        assert np.abs(ratio.imag).max() > 1e-6  # the w term is in play
        np.testing.assert_array_equal(
            elliptical_gaussian_uv_response(u, v, *shape[0]),
            elliptical_gaussian_uv_taper(u, v, *shape[0]),
        )
