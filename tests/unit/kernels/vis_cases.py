"""Calls of ``calculate_visibilities`` for the tests of its implementations (``kernels="vis=..."``).

:func:`make_call` gives the arguments of one call: seven antennas with six beam
models, random sources over their beams and special ones, small enough for the
reference. :data:`CASES` are the calls that every implementation is compared on, and
the functions ``check_...`` are tests of an implementation, given as its entry.
"""

from importlib import import_module

import numpy as np
import pytest

from astroviper._kernels import impl
from astroviper.processing_functions.antenna_beams.beam_models import (
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.antenna_beams.jones_beams_cpp import (
    packed_model_for_cpp,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    direction_offset,
)
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    INDEX,
    aperture_model,
    as_dataset,
)

N_TIME, N_ANTENNA = 3, 7
FREQUENCY = np.array([1.1e9, 1.4e9])  # Hz
FIELD = 0.045  # rad: 1.2 degrees at 3 GHz, for the higher of the frequencies

#: The arguments of a call that has all effects of a measurement.
EFFECTS = (
    "array_velocity",
    "frequency_factor",
    "channel_width",
    "uvw_rotation",
    "pointing_motion",
    "mean_antenna_weight",
    "mean_antenna_map",
)
MEAN_ANTENNAS = EFFECTS[-2:]
#: The same for smoothed channels.
SMOOTHED = (*EFFECTS, "hanning_smoothing")

#: name -> the changes of the arguments of :func:`make_call`
CASES = {
    "full axes": {},
    "axes of size 1, linear": {"full_axes": False, "circular": False},
    "sources that do not move": {
        "parts": {
            "point_source_ra_dec": np.s_[:1],
            "pointing_ra_dec": np.s_[:, :1],
            "point_source_flux": np.s_[:, :1],
        }
    },
    "sources and a phase centre that do not move": {
        "parts": {
            "point_source_ra_dec": np.s_[:1],
            "direction_offset": np.s_[:1],
            "point_source_flux": np.s_[:, :, :1],
        }
    },
    "aperture models without an end": {  # and without the source behind the antennas
        "beyond_valid_radius": "extrapolate",
        "parts": {
            "point_source_ra_dec": np.s_[:, 1:],
            "direction_offset": np.s_[:, 1:],
            "point_source_flux": np.s_[1:],
        },
    },
    "some elements and correlations": {
        "correlation_index": [3, 0, 2],
        "mueller_selection": [0, 3, 6, 9, 14],
        "circular": False,
    },
}


#: The same for calls with the effects of a measurement.
EFFECT_CASES = {
    "effects": {"effects": EFFECTS},
    "effects, axes of size 1, linear": {
        "effects": EFFECTS,
        "full_axes": False,
        "circular": False,
    },
    "effects, sources and pointings that do not move": {
        "effects": EFFECTS,
        "parts": {
            "point_source_ra_dec": np.s_[:1],
            "direction_offset": np.s_[:1],
            "pointing_ra_dec": np.s_[:, :1],
            "point_source_flux": np.s_[:, :1, :1],
        },
    },
    "effects, some elements and correlations": {
        "effects": EFFECTS,
        "correlation_index": [3, 0, 2],
        "mueller_selection": [0, 3, 6, 9, 14],
        "circular": False,
    },
    "aberration": {"effects": ("array_velocity",)},
    "aberration of converted frequencies": {
        "effects": ("array_velocity", "frequency_factor")
    },
    "channel width": {"effects": ("channel_width", *MEAN_ANTENNAS)},
    "channel width without mean antennas": {"effects": ("channel_width",)},
    "smoothed channels and all others": {"effects": SMOOTHED},
    "smoothed channels": {
        "effects": ("channel_width", "hanning_smoothing", *MEAN_ANTENNAS)
    },
    "smoothed channels without mean antennas": {
        "effects": ("channel_width", "hanning_smoothing")
    },
    "integration time": {"effects": ("uvw_rotation",)},
    "motion of the pointing": {"effects": ("pointing_motion", *MEAN_ANTENNAS)},
}


def _is_built():
    try:
        import_module("astroviper._kernels.fast.vis")
    except ModuleNotFoundError:  # another import error fails the tests
        return False
    return True


needs_fast_kernel = pytest.mark.skipif(
    not _is_built(), reason="the fast kernels are not built"
)


def beam_models(beyond_the_table=False, beyond_valid_radius="zero"):
    """Four aperture models, all with leakage and an elliptical disc, an Airy disk with a cut
    within the field and a beam polynomial.

    The first aperture model has three elevations and the second one a polynomial twice.
    The third one has a disc so wide that the argument k of the Bessel functions reaches
    251, and the last one the radial order 15: the table of ``vis=fast``, which the GPU
    has too, ends at 256 and 15. ``beyond_the_table``: they reach 293 and 16.
    ``beyond_valid_radius`` is that of ``pack_beam_models``.
    """
    radius, term = (35.0, 144) if beyond_the_table else (30.0, 135)
    wide = {"radius": np.full((1, 3), radius), "max_radius_1ghz": 0.4}
    airy = {"func": "airy", "dish_diameter": 12.0, "max_rad_1GHz": 0.03}
    models = [
        aperture_model(1, elevation=(0.4, 0.8, 1.2)),
        aperture_model(2),
        aperture_model(3) | wide,
        aperture_model(4) | {"index": np.append(INDEX[:-1], term)},
    ]
    datasets = [as_dataset(model, ["RR", "RL", "LR", "LL"]) for model in models]
    datasets += [airy, read_beam_polynomial_coefficients("EVLA_")]
    models = packed(datasets, beyond_valid_radius)
    for name in ("radial_order", "azimuthal_frequency"):
        models[1][name][-1] = models[1][name][-2]
    return models


def packed(models, beyond_valid_radius="zero"):
    """Beam models as the argument ``beam_models`` of a call."""
    models = pack_beam_models(
        models, FREQUENCY, beyond_valid_radius=beyond_valid_radius
    )
    return [packed_model_for_cpp(model) for model in models]


def make_call(
    *,
    dtype=np.complex128,
    full_axes=True,
    circular=True,
    correlation_index=(0, 1, 2, 3),
    mueller_selection=range(16),
    n_source=300,
    n_time=N_TIME,
    parts=(),
    beyond_the_table=False,
    beyond_valid_radius="zero",
    effects=(),
):
    """The arguments of a call, by name.

    ``full_axes``: the flux depends on the time and the channel, the sources and the
    phase centre move, and each antenna has its own pointing and angles; else these
    axes have the size 1 and all antennas the same angles. ``parts``: the parts of
    arguments, by their names, that take the place of them. ``beyond_the_table`` and
    ``beyond_valid_radius``: of :func:`beam_models`. The first source is behind the
    antennas, the next three are 0.28 rad from their pointings, the others within
    ``FIELD``. ``effects``: which ones of ``SMOOTHED`` the call has. Its phases turn by up
    to 4 over a channel and over an integration then.
    """
    rng = np.random.default_rng(7)
    times = n_time if full_axes else 1
    centre = np.array([1.0, 0.6]) + np.linspace(0, 0.002, times)[:, None]
    distance = FIELD * np.sqrt(rng.uniform(0, 1, n_source))
    distance[1:4] = 0.28
    angle = rng.uniform(0, 2 * np.pi, n_source)
    source = np.stack([distance * np.cos(angle) / np.cos(0.6), distance * np.sin(angle)], -1)  # fmt: skip
    source = centre[:, None] + source
    source[:, 0] = [1.0 + np.pi, -0.6]
    flux_shape = (n_source, times, FREQUENCY.size if full_axes else 1, 4)
    flux = rng.normal(size=flux_shape) + 1j * rng.normal(size=flux_shape)
    of_antennas = (times, N_ANTENNA if full_axes else 1, 2)

    antenna1, antenna2 = np.triu_indices(N_ANTENNA, 0)  # with the autocorrelations
    position = rng.uniform(-5000, 5000, (n_time, N_ANTENNA, 3)) * [1, 1, 0.3]
    uvw = position[:, antenna1] - position[:, antenna2]
    parallactic = rng.uniform(-3, 3, (n_time, N_ANTENNA))
    elevation = rng.uniform(0.3, 1.3, (n_time, N_ANTENNA))
    if not full_axes:
        parallactic[:], elevation[:] = parallactic[:, :1], elevation[:, :1]
    shape = (n_time, antenna1.size, FREQUENCY.size, len(correlation_index))
    call = {
        "visibility": np.full(shape, 1 - 2j, dtype),
        "uvw": np.ascontiguousarray(uvw),
        "antenna1": antenna1,
        "antenna2": antenna2,
        "frequency": FREQUENCY,
        "correlation_index": np.array(correlation_index),
        "point_source_flux": flux,
        "direction_offset": np.ascontiguousarray(
            direction_offset(centre[:, None], source)
        ),
        "point_source_ra_dec": source,
        "pointing_ra_dec": centre[:, None] + rng.normal(0, 0.002, of_antennas),
        "beam_model_map": np.arange(N_ANTENNA) % 6,
        "beam_models": beam_models(beyond_the_table, beyond_valid_radius),
        "parallactic_angle": parallactic,
        "elevation": elevation,
        "receptor_position_angle": parallactic + 0.4,
        "corrected_angle": parallactic + 0.41,
        "circular_receptors": circular,
        "mueller_selection": np.array(mueller_selection),
        "processing_function_threads": 1,
    }
    if effects:
        call |= _effects(call, centre, effects, rng)
    for name, part in dict(parts).items():
        call[name] = np.ascontiguousarray(call[name][part])
    return call


def _effects(call, centre, names, rng):
    """The arguments of a call that change with the effects ``names``: the speed is 0.01 c, and
    two mean antennas come after the others. The first and the last of these have the same beam
    model, but not the same mean antenna."""
    n_time = len(call["uvw"])
    velocity = 0.01 * np.array([0.6, -0.5, 0.6]) + rng.normal(0, 1e-4, (n_time, 3))
    values = {
        "array_velocity": velocity,
        "frequency_factor": 1 + rng.normal(0, 1e-3, n_time),
        "channel_width": 4e6,
        "hanning_smoothing": True,
        "uvw_rotation": rng.normal(0, 2e-3, (n_time, 3)),
        "pointing_motion": rng.normal(0, 1e-3, (n_time, 2)),
        "mean_antenna_weight": np.array([0.7, 0.3]),
        "mean_antenna_map": np.array([0, 1, 0, 1, 0, 1, 1]),
    }
    changed = {name: values[name] for name in names}
    if "array_velocity" in names:
        changed["direction_offset"] = centre.copy()
    if "mean_antenna_weight" in names:
        for name in ("pointing_ra_dec", "parallactic_angle", "elevation"):
            of_antennas = call[name]
            if of_antennas.shape[1] > 1:
                of_antennas = np.concatenate([of_antennas, of_antennas[:, :2]], axis=1)
            changed[name] = of_antennas
        for name in ("receptor_position_angle", "corrected_angle"):
            changed[name] = changed["parallactic_angle"] + 0.4
        changed["beam_model_map"] = np.append(call["beam_model_map"], [1, 4])
    return changed


def run(entry, call, **changes):
    """The visibilities after a call of ``entry``, which adds to a copy of those of ``call``."""
    call = call | changes
    call["visibility"] = call["visibility"].copy()
    assert entry(**call) is None
    return call["visibility"]


def reference(call):
    """The visibilities of the reference, which has double precision only."""
    entry = impl("vis", "calculate_visibilities", "ref")
    return run(entry, call, visibility=call["visibility"].astype(np.complex128))


def assert_agrees(visibility, expected, flux):
    """The errors of the contract, for sources with the flux ``[n_source, ..., 4]``.

    complex128: 1e-12 of the sum of the fluxes. complex64: a source of 1 Jy has an
    error of at most 1e-6 Jy and 2e-7 Jy rms, and those of many sources add up like
    independent ones.
    """
    of_source = np.abs(flux).max(axis=(1, 2, 3))
    error = np.abs(visibility - expected)
    if visibility.dtype == np.complex128:
        assert error.max() <= 1e-12 * of_source.sum()
    else:
        total = np.sqrt(np.sum(of_source**2))
        assert error.max() <= 1e-6 * total
        assert np.sqrt(np.mean(error**2)) <= 2e-7 * total


def check_sources_behind_and_far_from_the_antennas(entry, dtype, rtol, **shape):
    """The first source is behind all antennas and has no visibility, also exactly opposite to
    a pointing. Through the wide disc of antenna 2 the next three have small ones."""
    call = make_call(dtype=dtype, **shape)
    call["visibility"][:] = 0
    behind, far = (np.zeros_like(call["point_source_flux"]) for _ in range(2))
    behind[0], far[1:4] = 1.0, 1.0
    assert (run(entry, call, point_source_flux=behind) == 0).all()
    opposite = {"pointing_ra_dec": np.zeros((1, 1, 2)), "point_source_flux": behind}
    opposite["point_source_ra_dec"] = call["point_source_ra_dec"].copy()
    opposite["point_source_ra_dec"][:, 0] = [np.pi, 0.0]
    assert (run(entry, call, **opposite) == 0).all()
    call["point_source_flux"] = far
    wide = (call["antenna1"] == 2) & (call["antenna2"] == 2)
    visibility = run(entry, call)[:, wide]
    assert (visibility != 0).all()
    np.testing.assert_allclose(visibility, reference(call)[:, wide], rtol=rtol)


def call_near_the_pointing(arcmin, baseline, degrees=0):
    """A call in single precision with a source of 1 Jy at each distance ``arcmin`` from the
    direction in which all antennas point, and ``baseline`` times the uvw of :func:`make_call`.
    The phase centre is ``degrees`` from the pointing, on the other side than the sources."""
    call = make_call(dtype=np.complex64, correlation_index=[0, 3], n_source=4)
    pointing, away = np.array([1.0, 0.6]), np.array([0.6 / np.cos(0.6), 0.8])
    source = pointing + np.radians(np.atleast_1d(arcmin)[:, None] / 60) * away
    phase_center = pointing - np.radians(degrees) * away
    offset = np.ascontiguousarray(direction_offset(phase_center, source))
    flux = np.zeros((len(source), 1, 1, 4), complex)
    flux[..., [0, 3]] = 1.0
    return call | {
        "visibility": np.zeros_like(call["visibility"]),
        "uvw": call["uvw"] * baseline,
        "point_source_flux": flux,
        "direction_offset": offset[None],
        "point_source_ra_dec": source[None],
        "pointing_ra_dec": pointing[None, None],
    }


def check_errors_in_single_precision(entry, of_sum):
    """The bounds of the docstrings: for one source of 1 Jy, out to 1.2 degrees x 3 GHz /
    frequency from the pointing and on baselines of 40 km, also 10 degrees from the phase
    centre and with uvw that are almost too far from differences between antennas; for 5000
    independent sources, where one sum in single precision would have four times this error;
    and for 1000 sources whose visibilities add up: ``of_sum`` times the sum of the fluxes, or
    1e-6 times for sources at one place, which have the same errors. An error that all
    antennas have in common is the largest 1 to 2 arcmin from the pointing, where the angle
    at the source is not yet rounded otherwise."""
    miss = 0.99e-7 * 299792458.0 / FREQUENCY.max() * np.array([1, 1, -1])  # m
    for arcmin in (0.1, 1.2, 2, 5, 20, 50, 100, 150):
        for degrees, by in ((0, 0), (10, miss)):
            call = call_near_the_pointing(arcmin, 4, degrees)
            call["uvw"][:, 8] += by
            error = np.abs(run(entry, call) - reference(call))
            assert error.max() <= 1e-6 and np.sqrt(np.mean(error**2)) <= 2e-7

    call = make_call(dtype=np.complex64, n_source=5000, n_time=1)
    error = np.abs(run(entry, call) - reference(call))
    of_source = np.abs(call["point_source_flux"]).max(axis=(1, 2, 3))
    assert np.sqrt(np.mean(error**2)) <= 2e-8 * np.sqrt(np.sum(of_source**2))

    for arcmin, bound in (
        (np.linspace(1.2, 1.6, 1000), of_sum),
        (np.full(1000, 1.4), 1e-6),
    ):
        call = call_near_the_pointing(arcmin, 0.003)
        call["point_source_flux"] *= 0.7
        assert np.abs(run(entry, call) - reference(call)).max() <= bound * 700


def check_means_over_any_number_of_turns(entry):
    """A source of 1 Jy whose phase turns by almost nothing up to 100 times over a channel and
    over an integration has errors within the bounds of the docstrings, as without these means.
    The GPU promises this for up to 4 turns. Beyond them a few values can have larger errors,
    but none of these here."""
    turning = np.random.default_rng(1).normal(0, 1, (N_TIME, 3))
    for width, rotation in (
        (1e4, 1e-6), (1e5, 1e-5), (5e5, 1e-4), (4e6, 2e-3), (2e7, 1e-2), (1e8, 0.1),
    ):  # fmt: skip
        for arcmin in (0.1, 2, 20, 150):
            call = call_near_the_pointing(arcmin, 1)
            call["channel_width"] = width
            call["uvw_rotation"] = rotation * turning
            for smoothed in (False, True):
                call["hanning_smoothing"] = smoothed
                error = np.abs(run(entry, call) - reference(call))
                assert error.max() <= 1e-6 and np.sqrt(np.mean(error**2)) <= 2e-7


def call_with_other_uvw():
    """A call whose uvw are not differences between antennas, by 0.1 mm on one baseline at one
    time and by a NaN on another baseline at the next time."""
    call = make_call(dtype=np.complex64, **CASES["sources that do not move"])
    call["uvw"][1, 5] += 1e-4
    call["uvw"][2, 8, 0] = np.nan
    return call


def check_uvw_that_are_not_differences_between_antennas(entry):
    """Single precision uses the phases of the antennas only where the uvw allow it: the
    visibilities of :func:`call_with_other_uvw` are still those of the reference, also as means
    over a channel and an integration."""
    means = {"channel_width": 4e6, "uvw_rotation": np.full((N_TIME, 3), 1e-3)}
    for call in (call_with_other_uvw(), call_with_other_uvw() | means):
        visibility, expected = run(entry, call), reference(call)
        lost = np.isnan(expected)
        assert lost[2, 8].all() and lost.sum() == lost[2, 8].size
        np.testing.assert_array_equal(np.isnan(visibility), lost)
        assert_agrees(visibility[~lost], expected[~lost], call["point_source_flux"])


def check_pointing_that_is_nan(entry):
    """It loses the baselines of its antenna only, and for a mean antenna none."""
    call = make_call(dtype=np.complex64)
    call["pointing_ra_dec"][1, 4, 0] = np.nan
    lost = np.isnan(run(entry, call))
    expected = np.zeros_like(lost)
    expected[1, (call["antenna1"] == 4) | (call["antenna2"] == 4)] = True
    np.testing.assert_array_equal(lost, expected)

    call = make_call(dtype=np.complex64, effects=EFFECTS)
    call["pointing_ra_dec"][1, N_ANTENNA, 0] = np.nan
    assert_agrees(run(entry, call), reference(call), call["point_source_flux"])


#: The changes of a call that the reference refuses.
REFUSED = [
    lambda call: {"uvw": call["uvw"].astype(np.float32)},
    lambda call: {"point_source_flux": np.asfortranarray(call["point_source_flux"])},
    lambda call: {"visibility": call["visibility"][:, :, ::2]},
    lambda call: {"elevation": call["elevation"][:, :6]},
    lambda call: {"pointing_ra_dec": call["pointing_ra_dec"][:2]},
    lambda call: {"point_source_flux": np.ascontiguousarray(call["point_source_flux"][:, :2])},
    lambda call: {"antenna2": call["antenna2"] + 1},
    lambda call: {"correlation_index": call["correlation_index"] + 1},
    lambda call: {"mueller_selection": np.array([16])},
    lambda call: {"beam_models": call["beam_models"][:5]},
    lambda call: {"beam_models": tuple(call["beam_models"])},
    lambda call: {"beam_models": [m | {"max_rad_1GHz": "1"} for m in call["beam_models"]]},
    lambda call: {"array_velocity": np.zeros((N_TIME, 3))},  # with the offsets of the sources
    lambda call: {"array_velocity": np.zeros((1, 3)), "direction_offset": np.zeros((1, 2))},
    lambda call: {"frequency_factor": np.ones((N_TIME, 1))},
    lambda call: {"uvw_rotation": np.zeros((N_TIME, 3), np.float32)},
    lambda call: {"pointing_motion": np.zeros((N_TIME, 3))},
    lambda call: {"channel_width": "wide"},
    lambda call: {"mean_antenna_weight": np.ones(1)},
    lambda call: {"mean_antenna_map": np.zeros(N_ANTENNA, int)},
    lambda call: {"mean_antenna_weight": np.ones(N_ANTENNA), "mean_antenna_map": np.zeros(0, int)},
    # the last antenna has baselines
    lambda call: {"mean_antenna_weight": np.ones(1), "mean_antenna_map": np.zeros(N_ANTENNA - 1, int)},
    lambda call: _all_effects(call, mean_antenna_map=np.zeros(N_ANTENNA + 2, int)),
    lambda call: _all_effects(call, mean_antenna_map=np.zeros(N_ANTENNA, np.int32)),
    lambda call: _all_effects(call, mean_antenna_map=np.arange(N_ANTENNA) % 3),
    lambda call: _all_effects(call, mean_antenna_map=np.arange(N_ANTENNA) - 5),
]  # fmt: skip


def _all_effects(call, **changes):
    return make_call(dtype=call["visibility"].dtype, effects=EFFECTS) | changes


def check_refused_call(entry, change, dtype):
    """A call that the reference refuses has the error of the reference, which gets it with a
    complex128 ``visibility``, and nothing is written."""
    errors = []
    reference_entry = impl("vis", "calculate_visibilities", "ref")
    for function, its_dtype in ((reference_entry, np.complex128), (entry, dtype)):
        call = make_call(dtype=its_dtype)
        call |= change(call)
        before = call["visibility"].copy()
        with pytest.raises((RuntimeError, TypeError)) as error:
            function(**call)
        # pybind11 adds the arguments to its message for a wrong type.
        errors.append((error.type, str(error.value).split("Invoked with")[0]))
        np.testing.assert_array_equal(call["visibility"], before)
    assert errors[0] == errors[1]
