"""Tests of the fast visibilities of point sources (``kernels="vis=fast"``).

The oracle is the reference kernel, on the calls of ``vis_cases.py``; the table of
the aperture models is compared with SciPy.
"""

import numpy as np
import pytest
from scipy.special import jv

from astroviper._kernels import impl
from tests.unit.kernels import vis_cases as vis
from tests.unit.kernels.conftest import OPTIONS

ext = pytest.importorskip(
    "astroviper._kernels.fast.vis._vis_fast_ext",
    reason="the fast kernels are not built",
    exc_type=ModuleNotFoundError,
)
FAST = impl("vis", "calculate_visibilities", "fast", isa=OPTIONS["isa"])
BOTH_DTYPES = pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
CASES = (
    vis.CASES
    | vis.EFFECT_CASES
    | {"models beyond the table": {"beyond_the_table": True}}
)


@BOTH_DTYPES
@pytest.mark.parametrize("case", CASES)
def test_agrees_with_the_reference(case, dtype):
    call = vis.make_call(dtype=dtype, **CASES[case])
    vis.assert_agrees(vis.run(FAST, call), vis.reference(call), call["point_source_flux"])  # fmt: skip


def test_antennas_that_differ_in_one_value():
    """Antennas share their Jones matrices only if nothing of these differs."""
    call = vis.make_call()
    call["beam_model_map"][:] = 0
    values = [call["pointing_ra_dec"][..., 0], call["pointing_ra_dec"][..., 1]]
    names = "parallactic_angle elevation receptor_position_angle corrected_angle"
    values += [call[name] for name in names.split()]
    for antenna, value in enumerate(values, start=1):
        own = value[:, antenna].copy()
        value[:] = value[:, :1]
        value[:, antenna] = own
    vis.assert_agrees(vis.run(FAST, call), vis.reference(call), call["point_source_flux"])  # fmt: skip


def test_sources_behind_and_far_from_the_antennas():
    """The arguments of the Bessel functions are on both sides of the end of the table."""
    argument = 2 * np.pi * vis.FREQUENCY / 299792458.0 * 35.0 * 0.28
    assert argument[0] < ext.RADIAL_END < argument[1]
    vis.check_sources_behind_and_far_from_the_antennas(
        FAST, np.complex128, 1e-9, beyond_the_table=True
    )


def test_errors_in_single_precision():
    vis.check_errors_in_single_precision(FAST, of_sum=8e-8)
    vis.check_means_over_any_number_of_turns(FAST)


@BOTH_DTYPES
@pytest.mark.parametrize("effects", [(), vis.EFFECTS, vis.SMOOTHED])
@pytest.mark.parametrize("shape", [{}, {"n_time": 1, "n_source": 1300}])
def test_bits_do_not_depend_on_the_threads_or_the_instruction_set(
    shape, effects, dtype
):
    """The threads share the times and channels in the first call and the sources in the
    second one."""
    call = vis.make_call(dtype=dtype, effects=effects, **shape)
    generic = impl("vis", "calculate_visibilities", "fast", isa="generic")
    expected = vis.run(FAST, call)
    for threads in (0, 2, 3):
        many = vis.run(FAST, call, processing_function_threads=threads)
        np.testing.assert_array_equal(many, expected)
    np.testing.assert_array_equal(vis.run(generic, call), expected)


@BOTH_DTYPES
@pytest.mark.parametrize("effects", [(), vis.EFFECTS, vis.SMOOTHED])
def test_bits_do_not_depend_on_the_other_times_and_channels(effects, dtype):
    """An observation can come in one call or in several. The threads share the times and
    channels of the whole call here, but the sources of a call with one time. The uvw are near
    enough to differences between antennas at the lower frequency only, whatever the other
    one is."""
    call = vis.make_call(dtype=dtype, n_source=1300, effects=effects)
    call["processing_function_threads"] = 2
    low, high = call["frequency"]
    call["uvw"][:, 8] += 1.1 * ext.UVW_TOLERANCE * 299792458.0 / high
    expected = vis.run(FAST, call)
    n_time = vis.N_TIME
    names = [name for name, value in call.items() if np.shape(value)[:1] == (n_time,)]
    for time in range(n_time):
        now = np.s_[time : time + 1]
        its = {name: call[name][now] for name in names}
        its["point_source_flux"] = call["point_source_flux"][:, now].copy()
        np.testing.assert_array_equal(vis.run(FAST, call | its), expected[now])
    only_low = vis.run(FAST, call, frequency=np.array([low, low]))
    np.testing.assert_array_equal(only_low[:, :, 0], expected[:, :, 0])


@BOTH_DTYPES
@pytest.mark.parametrize("effects", [(), vis.EFFECTS, vis.SMOOTHED])
def test_more_channels_than_a_thread_takes_together(monkeypatch, effects, dtype):
    """The kernel shares between the channels of a time what does not depend on them. The bits
    are those of a call for each channel."""
    frequency = np.linspace(1.1e9, 1.4e9, 11)
    monkeypatch.setattr(vis, "FREQUENCY", frequency)
    call = vis.make_call(dtype=dtype, effects=effects)
    visibility = vis.run(FAST, call)
    vis.assert_agrees(visibility, vis.reference(call), call["point_source_flux"])
    for channel in range(len(frequency)):
        its = np.s_[channel : channel + 1]
        monkeypatch.setattr(vis, "FREQUENCY", frequency[its])
        alone = {
            "visibility": call["visibility"][:, :, its].copy(),
            "frequency": frequency[its],
            "point_source_flux": call["point_source_flux"][:, :, its].copy(),
            "beam_models": vis.beam_models(),
        }
        np.testing.assert_array_equal(
            vis.run(FAST, call | alone), visibility[:, :, its]
        )


def test_uvw_that_are_not_differences_between_antennas():
    vis.check_uvw_that_are_not_differences_between_antennas(FAST)
    call = vis.call_with_other_uvw()
    _, difference = ext.antenna_uvw(call["uvw"], call["antenna1"], call["antenna2"], 7)
    assert difference[0] < 1e-11 and difference[1] == pytest.approx(1e-4, rel=1e-6)
    assert np.isnan(difference[2])
    # A difference that the kernels allow changes a phase by less than single precision does.
    assert 2 * np.pi * ext.UVW_TOLERANCE * vis.FIELD < 6e-8


def test_antenna_uvw_of_two_arrays_without_a_common_baseline():
    """Antennas 1, 3, 4 and 0, 5 are connected, antenna 2 has no baseline."""
    antenna1, antenna2 = np.array([4, 5, 1, 1]), np.array([3, 0, 4, 3])
    position = np.random.default_rng(1).normal(0, 1e3, (2, 6, 3))
    uvw = position[:, antenna1] - position[:, antenna2]
    of_antennas, difference = ext.antenna_uvw(uvw, antenna1, antenna2, 6)
    for connected in ([1, 3, 4], [0, 5]):
        expected = position[:, connected] - position[:, connected[:1]]
        np.testing.assert_allclose(of_antennas[:, connected], expected, atol=1e-11)
    assert (of_antennas[:, 2] == 0).all() and (difference < 1e-11).all()


def test_pointing_that_is_nan():
    vis.check_pointing_that_is_nan(FAST)


def test_radial_table():
    """``J_(n+1)(k) / k`` from the powers of t, which goes from -1 to 1 in each interval."""
    table = ext.radial_table()  # [n_interval, n_power, n_order]
    k = np.random.default_rng(2).uniform(0, ext.RADIAL_END, 20000)
    k[0] = np.nextafter(ext.RADIAL_END, 0)
    position = k * ext.RADIAL_INTERVALS_PER_UNIT
    interval = position.astype(int)
    t = 2 * (position - interval) - 1
    values = np.einsum("kpn,kp->kn", table[interval], t[:, None] ** np.arange(10))
    expected = jv(np.arange(1, ext.RADIAL_ORDERS + 1), k[:, None]) / k[:, None]
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-15)
    at_zero = np.einsum("pn,p->n", table[0], (-1.0) ** np.arange(10))
    np.testing.assert_allclose(at_zero, [0.5] + 15 * [0], rtol=0, atol=1e-15)


@BOTH_DTYPES
@pytest.mark.parametrize("change", vis.REFUSED)
def test_the_reference_judges_a_call_that_the_kernel_does_not_take(change, dtype):
    vis.check_refused_call(FAST, change, dtype)


def test_the_reference_runs_a_call_whose_visibility_shares_memory_with_an_input():
    """The bits are those of the reference, rounded to complex64."""
    call = vis.make_call(dtype=np.complex64)
    call["visibility"][:] = 0
    angles = call["visibility"].view(np.float64).ravel()[-3 * vis.N_ANTENNA :]
    call["parallactic_angle"] = angles.reshape(3, vis.N_ANTENNA)
    expected = vis.reference(call)
    FAST(**call)
    np.testing.assert_array_equal(call["visibility"], expected.astype(np.complex64))


def test_calls_without_a_visibility_or_a_source():
    call = vis.make_call(dtype=np.complex64)
    none = {name: call[name][..., :0, :] for name in ("direction_offset", "point_source_ra_dec")}  # fmt: skip
    call |= none | {"point_source_flux": call["point_source_flux"][:0]}
    np.testing.assert_array_equal(vis.run(FAST, call), call["visibility"])
    empty = {"antenna1": np.zeros(0, int), "antenna2": np.zeros(0, int)}
    empty |= {"uvw": np.zeros((3, 0, 3)), "visibility": call["visibility"][:, :0]}
    assert vis.run(FAST, call | empty).size == 0


def test_bind_names_what_it_does_not_have():
    from astroviper._kernels.fast import vis as module

    with pytest.raises(ValueError, match="'visibilities' is not an entry"):
        module.bind("visibilities")
    with pytest.raises(ValueError, match="avx512"):
        module.bind("calculate_visibilities", isa="avx512")
