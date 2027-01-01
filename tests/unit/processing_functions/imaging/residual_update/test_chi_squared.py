"""Chi squared of the residual visibilities, and the end of a channel in which it grows: on
samples and numbers made by hand, and in imaging cycles with the exact interferometer."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.residual_update import (
    chi_squared,
    take_model_step,
)
from astroviper.processing_functions.imaging.residual_update.sky_model_pixels import (
    find_model_pixels,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    check_convergence,
    ensure_planes,
    get_per_cycle_limits,
    make_cycle_control_state,
    refinement_threshold_per_cycle,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import Key
from tests.unit.processing_functions.imaging import exact_small_field as field

DIMS = ("time", "frequency", "polarization", "l", "m")
# The arrays of a sky model with listed point sources, their roles and dimensions.
SKY_MODEL = {
    "SKY_MODEL": ("sky", DIMS),
    "POINT_SOURCE_FLUX": ("point_source_flux", (*DIMS[:3], "point_source")),
    "POINT_SOURCE_RA_DEC": (
        "point_source_ra_dec",
        (*DIMS[:2], "point_source", "sky_dir_label"),
    ),
}


def test_the_sum_over_the_samples_that_enter_the_image(monkeypatch):
    """Two Measurement Sets, the second with one of the two channels, in blocks of one or
    two times."""
    monkeypatch.setattr(chi_squared, "_BLOCK_SAMPLES", 600)
    rng = np.random.default_rng(3)
    channels = (3.0e9, 3.1e9)
    measurement_sets = {
        "a": field.observe(n_time=5, frequency=channels),
        "b": field.observe(n_time=3, frequency=channels[1:], seed=2),
    }
    expected = {frequency: [0.0, 0.0, 0.0] for frequency in channels}
    for name, ms_xdt in measurement_sets.items():
        ms_xdt["WEIGHT_IMAGING"] = ms_xdt.WEIGHT.copy(deep=True)
        if name == "a":
            ms_xdt.WEIGHT_IMAGING.values[:] *= rng.random(ms_xdt.WEIGHT.shape)
        ms_xdt.attrs["data_groups"]["base"]["weight_imaging"] = "WEIGHT_IMAGING"
        for name, values in (
            ("WEIGHT", (np.nan, 0.0, -1.0)),
            ("WEIGHT_IMAGING", (np.nan,)),
            ("FLAG", (True,)),
        ):
            for value in values:
                array = ms_xdt[name].values
                array[rng.random(array.shape) < 0.1] = value
        # The baseline 4 becomes an autocorrelation.
        names = ms_xdt.baseline_antenna1_name.values
        ms_xdt.baseline_antenna2_name.values[4] = names[4]
        for t, b, f, p in np.ndindex(ms_xdt.VISIBILITY.shape):
            weight = ms_xdt.WEIGHT.values[t, b, f, p]
            weight_imaging = ms_xdt.WEIGHT_IMAGING.values[t, b, f, p]
            is_flagged = ms_xdt.FLAG.values[t, b, f, p]
            if (
                weight > 0.0
                and np.isfinite(weight_imaging)
                and not (is_flagged or b == 4)
            ):
                sums = expected[ms_xdt.frequency.values[f]]
                squared = abs(ms_xdt.VISIBILITY.values[t, b, f, p]) ** 2
                sums[0] += weight * squared
                sums[1] += weight_imaging * squared
                sums[2] += 1

    img_xds = field.empty_image(field.CORRELATIONS["circular"], frequency=channels)
    img_xds.attrs["data_groups"] = {"residual": {}}
    with_the_same_groups = img_xds.copy()
    chi_squared.add_chi_squared(measurement_sets, img_xds, "base")

    assert with_the_same_groups.attrs["data_groups"] == {"residual": {}}
    group = img_xds.attrs["data_groups"]["residual"]
    for i, role in enumerate(("chi_squared", "chi_squared_imaging", "n_valid")):
        found = img_xds[group[role]]
        assert found.dims == ("time", "frequency") and found.dtype == np.float64
        np.testing.assert_allclose(
            found.values[0], [expected[f][i] for f in channels], rtol=1e-12
        )

    # The imaging weights of the second one are natural.
    chi_squared.add_chi_squared({"b": measurement_sets["b"]}, img_xds, "base")
    assert img_xds.CHI_SQUARED.values[0, 1] > 0.0
    np.testing.assert_array_equal(img_xds.CHI_SQUARED_IMAGING, img_xds.CHI_SQUARED)


# Chi squared of a channel after 0 to 5 model updates and one more residual update, and the stop
# codes of its two planes then. "9>5" stands for a change that is shortened, from 9 to 5, and
# "=5" for the same sky model as before. If a sky model comes back: the number of its updates,
# the update after which this happens and the stop code of the channel.
CHANNELS = (
    # Chi squared grows twice.
    ("100 5 4 4.1 4.2 1 =1", (9, 9), (2, 4, 5)),
    ("100 5 6 =6 7 1 =1", (9, 9), (1, 4, 5)),
    ("100 110 120 1 1 1 =1", (9, 9), (0, 2, 5)),
    ("100 9>5 9>4 9>4.1 9>4.2 1 =1", (9, 9), (2, 4, 5)),
    ("100 6 5>4 =4.2 4.3 4.4 =4.4", (9, 9), (2, 5, 5)),
    # It does not.
    ("100 5 6 9>5.5 9>5.6 5.5 =5.5", (2, 2), None),
    ("100 5>4.1 =4.2 4.15 =4.15 4.16 =4.16", (2, 2), None),
    ("100 5 5.000003 5.000006 5.000009 5 =5", (2, 2), None),
    ("100 1e-11 2e-11 3e-11 4e-11 5e-11 =5e-11", (9, 9), None),  # rounding
    # It is not the smallest one when the run ends.
    ("100 5 4 6 3 3.5 =3.5", (2, 9), (4, 6, 9)),
    ("100 5 4 6 9>3 9>3.5 =3.6", (1, 9), (4, 6, 9)),
    ("100 5 3 6 5 4.5 =4.5", (7, 4), (2, 6, 4)),
    ("100 5 4 6 3 3.5 =3.5", (2, 10), None),
    ("100 5 4 6 3 9>2.5 =3.5", (9, 9), None),
    ("100 5 4 6 3 3.000001 =3.000001", (9, 9), None),
)


def _add_sky_model(img_xds, sky_models):
    """Give an image the first one of ``sky_models``, whose arrays are ``[model, time, ...]``."""
    img_xds.attrs["data_groups"]["model"] = {}
    for name, (role, dims) in SKY_MODEL.items():
        img_xds[name] = dims, sky_models[name][0].copy()
        img_xds.attrs["data_groups"]["model"][role] = name


def test_a_channel_gets_its_best_sky_model_back():
    """Its pixels and its listed point sources, 1 to 3 of them."""
    rng = np.random.default_rng(8)
    n_channel = len(CHANNELS)
    models = rng.normal(size=(7, 1, n_channel, 2, 5, 4)).astype(np.float32)
    models *= rng.random(models.shape) < 0.3
    flux, ra_dec = rng.normal(size=(2, 7, 1, n_channel, 2, 3))
    is_used = np.arange(3) < rng.integers(1, 4, (7, 1, n_channel, 1, 1))
    flux[~np.broadcast_to(is_used, flux.shape)] = np.nan
    ra_dec[~np.broadcast_to(is_used, flux.shape)] = np.nan
    # In one channel only the values change, in another one only the second polarization, and
    # in the third one only the listed sources.
    models[1:, 0, 0] = rng.random((6, 1, 1, 1)) * models[1, 0, 0]
    models[1:, 0, 1, 0] = models[1, 0, 1, 0]
    models[2:, 0, 2] = models[1, 0, 2]
    for channel in (0, 1):
        flux[1:, 0, channel], ra_dec[1:, 0, channel] = (
            of_list[1, 0, channel] for of_list in (flux, ra_dec)
        )
    models[0], flux[0], ra_dec[0] = 0.0, np.nan, np.nan
    of_arrays = models, flux, np.swapaxes(ra_dec, -1, -2)
    sky_models = dict(zip(SKY_MODEL, of_arrays, strict=True))
    img_xds = xr.Dataset(
        {
            "CHI_SQUARED_IMAGING": (("time", "frequency"), np.zeros((1, n_channel))),
            "SKY_RESIDUAL": (DIMS, np.zeros_like(models[0])),
        },
        coords={"polarization": ["I", "V"]},
    )
    residual = {"sky": "SKY_RESIDUAL", "chi_squared_imaging": "CHI_SQUARED_IMAGING"}
    img_xds.attrs["data_groups"] = {"residual": residual}
    history, previous = {}, None
    going_on = np.ones(n_channel, dtype=bool)

    def check(n, has_returned, returns):
        """``returns`` are the channels that have to get their best sky model back now."""
        for name, values in sky_models.items():
            expected = values[n, 0].copy()
            for channel in returns:
                expected[channel] = values[CHANNELS[channel][2][0], 0, channel]
            found = img_xds[name].values[0]
            np.testing.assert_array_equal(found[going_on], expected[going_on], name)
        assert has_returned == (len(returns) > 0)
        going_on[returns] = False

    for n in range(7):
        excess = np.zeros((1, n_channel))
        for channel, (values, *_) in enumerate(CHANNELS):
            value = values.split()[n]
            if value.startswith("="):
                for of_updates in sky_models.values():
                    of_updates[n, 0, channel] = of_updates[n - 1, 0, channel]
            whole, _, left = value.strip("=").partition(">")
            img_xds.CHI_SQUARED_IMAGING.values[0, channel] = float(whole)
            excess[0, channel] = float(whole) - float(left or whole)
        if n == 1:
            _add_sky_model(img_xds, sky_models)
        pixels = {}
        if n > 0:
            for name, of_updates in sky_models.items():
                img_xds[name].values[0, going_on] = of_updates[n, 0, going_on]
            pixels = find_model_pixels(img_xds.SKY_MODEL)
        chi_squared.remember_best_model(
            img_xds, history, min(n, 5), excess, pixels, previous
        )
        has_returned = chi_squared.return_to_best_model(img_xds, history, pixels)
        if has_returned:
            for plane, found in find_model_pixels(img_xds.SKY_MODEL).items():
                assert pixels[plane].is_same(found)
        previous = None
        if n < 5:
            previous = take_model_step.remember_model_step(img_xds, pixels)
        if n > 0:
            grown = [c for c, (*_, r) in enumerate(CHANNELS) if r and r[1:] == (n, 5)]
            check(n, has_returned, grown)

    stop_codes = np.array([[codes for _, codes, _ in CHANNELS]])
    has_returned = chi_squared.return_to_best_model(
        img_xds, history, pixels, stop_codes
    )
    check(6, has_returned, [9, 10, 11])

    # The first plane of each channel is above its threshold now, and the second one below.
    state = make_cycle_control_state(threshold=0.1)
    record = {
        Key(0, pol, channel): {
            "peakres": peak,
            "masksum": 1,
            "max_psf_sidelobe": 0.2,
        }
        for channel in range(n_channel)
        for pol, peak in enumerate((1.0, 0.05))
    }
    ensure_planes(state, 1, n_channel, 2)
    chi_squared.record_best_model(state, record, history)
    check_convergence(state, record)
    n_iter, _ = get_per_cycle_limits(state, record)
    for channel, (_, _, returned) in enumerate(CHANNELS):
        best, _, stop_code = returned or (None, None, 0)
        planes = [record[Key(0, pol, channel)] for pol in range(2)]
        assert [f["stop_code"].imaging for f in planes] == [stop_code, 2], channel
        assert (n_iter[0, channel, 0] == 0) == (returned is not None)
        for fields in planes:
            assert fields.get("n_model_updates_kept") == best


@pytest.mark.parametrize("values, codes, returned", CHANNELS)
def test_a_continuum_image_gets_its_best_sky_model_back(
    values, codes, returned, monkeypatch
):
    """Each of the channels above as a continuum image with three image channels. Its sky
    model is an object that is given back as it is, ``None`` before the first model update. A
    warning names the update once, and only if the best one comes back."""
    warnings = []
    monkeypatch.setattr(chi_squared.logger, "warning", warnings.append)
    residual = {"chi_squared_imaging": "CHI_SQUARED_IMAGING"}
    img_xds = xr.Dataset(
        {"CHI_SQUARED_IMAGING": (("time", "image_channel"), np.zeros((1, 3)))},
        attrs={"data_groups": {"residual": residual}},
    )
    history, sky_xds, come_back = {}, None, []

    def return_to_best(n, stop_codes=None):
        found, has_returned = chi_squared.return_to_best_taylor_sky(
            sky_xds, history, stop_codes
        )
        if has_returned:
            come_back.append((n, found))
        else:
            assert found is sky_xds

    for n, value in enumerate(values.split()):
        whole, _, left = value.strip("=").partition(">")
        img_xds.CHI_SQUARED_IMAGING.values[0] = float(whole) * np.array([0.5, 0.2, 0.3])
        is_new = n > 0 and not value.startswith("=")
        if is_new:
            sky_xds = xr.Dataset(attrs={"update": n})
        chi_squared.remember_best_taylor_sky(
            img_xds,
            sky_xds,
            history,
            min(n, 5),
            float(whole) - float(left or whole),
            has_changed=is_new,
        )
        return_to_best(n)
    return_to_best(6, np.array([[codes]]))

    warning = chi_squared.warning_of_best_taylor_sky(history)
    if returned is None:
        assert come_back == [] and warnings == [] and warning is None
        return
    best, after, stop_code = returned
    ((n, found),) = come_back
    assert n == (after if stop_code == 5 else 6)
    assert found is None if best == 0 else found.attrs["update"] == best
    assert warnings == [warning]
    assert f"with the sky model of {best} model updates" in warning
    state = make_cycle_control_state(threshold=0.1)
    ensure_planes(state, 1, 1, 2)
    record = {Key(0, pol, 0): {} for pol in range(2)}
    chi_squared.record_best_model(state, record, history)
    assert np.all(state["stop_code_of_channel"] == stop_code)
    assert record[Key(0, 1, 0)] == {"n_model_updates_kept": best}


def test_a_channel_with_two_levels_goes_on_with_one_before_it_stops():
    """Chi squared of the first channel grows twice, and then twice again. That of the second
    one falls all the time. The sky models have pixels and listed point sources."""
    # The number of model updates and chi squared of both channels after a residual update. If
    # the number is the same as before, the first channel has got its best sky model back.
    updates = (
        (0, 100, 100),
        (1, 5, 5),
        (2, 6, 4),
        (3, 7, 3),
        (3, 5, 3),
        (4, 4, 2),
        (5, 4.5, 1),
        (6, 5, 0.9),
        (6, 4, 0.9),
    )
    rng = np.random.default_rng(3)
    sky_models = {
        "SKY_MODEL": rng.random((7, 1, 2, 1, 5, 4)).astype(np.float32),
        "POINT_SOURCE_FLUX": rng.random((7, 1, 2, 1, 3)),
        "POINT_SOURCE_RA_DEC": rng.random((7, 1, 2, 3, 2)),
    }
    for name, of_updates in sky_models.items():
        of_updates[0] = 0.0 if name == "SKY_MODEL" else np.nan
    img_xds = xr.Dataset(
        {
            "CHI_SQUARED_IMAGING": (("time", "frequency"), np.zeros((1, 2))),
            "SKY_RESIDUAL": (DIMS, np.zeros((1, 2, 1, 5, 4))),
        },
        coords={"polarization": ["I"]},
    )
    residual = {"sky": "SKY_RESIDUAL", "chi_squared_imaging": "CHI_SQUARED_IMAGING"}
    img_xds.attrs["data_groups"] = {"residual": residual}
    _add_sky_model(img_xds, sky_models)
    state = make_cycle_control_state(threshold=1e-3, refinement_fraction=0.1)
    ensure_planes(state, 1, 2, 1)
    record = {
        Key(0, 0, channel): {"peakres": 1.0, "masksum": 1, "max_psf_sidelobe": 0.2}
        for channel in range(2)
    }
    # What the state has followed until now, and the iterations that are left.
    state["max_entropy"][...] = 3.0
    state["zero_iter_model_updates"][...] = 1
    state["was_cleaned"][...] = True
    state["rejected_model_updates"][...] = 1
    state["max_iter_remaining"][...] = 700
    history, previous, best = {}, None, iter((1, 4))
    n_before = -1
    for n, *values in updates:
        if n > n_before:
            for name, of_updates in sky_models.items():
                img_xds[name].values[...] = of_updates[n]
        img_xds.CHI_SQUARED_IMAGING.values[0] = values
        pixels = find_model_pixels(img_xds.SKY_MODEL)
        chi_squared.remember_best_model(
            img_xds, history, n, np.zeros((1, 2)), pixels, previous
        )
        has_returned = chi_squared.return_to_best_model(
            img_xds, history, pixels, has_two_levels=True
        )
        assert has_returned == (n in (3, 6) and n > n_before), n
        previous, n_before = None, n
        if has_returned:
            n_best = next(best)
            for name, of_updates in sky_models.items():
                found = img_xds[name].values[0]
                np.testing.assert_array_equal(found[0], of_updates[n_best, 0, 0], name)
                np.testing.assert_array_equal(found[1], of_updates[n, 0, 1], name)
            continue
        previous = take_model_step.remember_model_step(img_xds, pixels)
        chi_squared.record_best_model(state, record, history)
        upper = get_per_cycle_limits(state, record)[1][0, :, 0]
        lower = refinement_threshold_per_cycle(state, record, upper[None, :, None])
        assert lower[0, 1, 0] < upper[1]
        assert (lower[0, 0, 0] == upper[0]) == (n >= 3), n
        assert np.isnan(state["max_entropy"][0, 0, 0]) == (n >= 3), n
    assert state["stop_code_of_channel"][0, :, 0].tolist() == [5, 0]
    assert state["zero_iter_model_updates"][0, :, 0].tolist() == [0, 1]
    assert state["was_cleaned"][0, :, 0].tolist() == [False, True]
    assert state["rejected_model_updates"][0, :, 0].tolist() == [0, 1]
    assert state["max_entropy"][0, 1, 0] == 3.0
    assert state["max_iter_remaining"][0, :, 0].tolist() == [700, 700]
    first, second = record.values()
    assert first["one_level_after"] == 3 and first["n_model_updates_kept"] == 4
    assert not {"one_level_after", "n_model_updates_kept"} & set(second)


@pytest.mark.parametrize("threshold, stop_code", [(0.0, 9), (1e-3, 2)])
def test_a_run_whose_last_model_update_is_worse(threshold, stop_code, monkeypatch):
    """Chi squared is made larger by hand after the last model update. The sky model of the
    one before comes back, but not if all planes have reached the threshold."""
    ms_xdt = field.observe()

    def image(max_cycles):
        cycle_controls = {"max_cycles": max_cycles, "threshold": threshold}
        return field.image([ms_xdt], cycle_controls=cycle_controls)

    n_kept = 3 if stop_code == 9 else 4
    expected, _, expected_record = image(n_kept)
    n_calls, add_chi_squared = [], chi_squared.add_chi_squared

    def with_a_worse_end(ps_xdt, img_xds, *args):
        add_chi_squared(ps_xdt, img_xds, *args)
        n_calls.append(1)
        if len(n_calls) == 5:
            img_xds.CHI_SQUARED_IMAGING[:] *= 1e6

    monkeypatch.setattr(chi_squared, "add_chi_squared", with_a_worse_end)
    img_xds, timing_df, record = image(4)
    assert timing_df.n_cycles.item() == 4
    for key, fields in record.items():
        assert fields["stop_code"].imaging == stop_code
        assert ("n_model_updates_kept" in fields) == (n_kept == 3)
        if n_kept == 3:
            assert fields["n_model_updates_kept"] == 3
            assert fields["chi_squared"][-1] == expected_record[key]["chi_squared"][-1]
    for name in ("SKY_MODEL", "SKY_RESIDUAL", "SKY_RESTORED"):
        np.testing.assert_array_equal(img_xds[name], expected[name])


@pytest.mark.parametrize(
    "refinement_fraction, max_point_sources, largest_part",
    [(None, 0, 0.02), (0.1, 0, 0.03), (None, 10, 0.02)],
)
def test_a_run_that_gets_worse_ends_with_its_best_model(
    refinement_fraction, max_point_sources, largest_part
):
    """Nine equal antennas follow a field through the zenith for 14 minutes. Their beams make
    half a turn there, and the uv coverage is thin. The images do not tell that the sky model
    gets worse. A run with two levels of the cleaning goes on with one before it stops, from
    its best sky model until then. A list of point sources comes back with the pixels."""
    center = (1.0, 0.6)
    ms_xdt = field.observe(
        beam_model_map=(0,) * 9,
        center=center,
        longest_hour_angle=0.03,
        pointing_error=0.0,
        vertical_spread=0.0,
    )

    def image(max_cycles):
        return field.image(
            [ms_xdt],
            center=center,
            gridder="w_projection",
            cycle_controls={
                "max_cycles": max_cycles,
                "refinement_fraction": refinement_fraction,
                "max_point_sources": max_point_sources,
            },
        )

    img_xds, timing_df, record = image(40)
    fields = record[0, 0, 0]
    n_best, n_cycles = fields["n_model_updates_kept"], timing_df.n_cycles.item()
    assert 5 < n_best <= n_cycles - 2 < 38
    assert ("one_level_after" in fields) == (refinement_fraction is not None)
    # One value for the residual update before each model update, and one for the last.
    values = fields["chi_squared"]
    assert fields["n_valid"] == [ms_xdt.VISIBILITY.size] * (n_cycles + 1)
    n_two = fields.get("one_level_after", 0)
    assert n_two + np.argmin(fields["chi_squared_kept"][n_two:-1]) == n_best
    assert values[-1] <= values[n_two] and values[-1] < largest_part * values[0]
    for key, of_plane in record.items():
        assert of_plane["stop_code"].imaging == 5, key
        assert of_plane["chi_squared"] == values
        if n_two > 0:
            upper, lower = (
                np.array(of_plane[name])
                for name in ("threshold_per_cycle", "refinement_threshold_per_cycle")
            )
            assert lower[0] < upper[0]
            np.testing.assert_array_equal(lower[n_two:], upper[n_two:])

    best_xds, _, best_record = image(n_best)
    assert "n_model_updates_kept" not in best_record[0, 0, 0]
    assert best_record[0, 0, 0]["chi_squared"][-1] == values[-1]
    names = ["SKY_MODEL", "SKY_RESIDUAL", "SKY_RESTORED"]
    if max_point_sources:
        names += ["POINT_SOURCE_FLUX", "POINT_SOURCE_RA_DEC"]
    for name in names:
        np.testing.assert_array_equal(img_xds[name], best_xds[name])


def image_with_four_antennas(factor, n_time, cycle_controls):
    """One source, seen by four antennas with two kinds of beams
    (:func:`exact_small_field.models_that_differ_much`)."""
    models = field.models_that_differ_much(factor)
    ms_xdt = field.observe(
        sources=[((9, 26), (1.0, 0.1, -0.06, 0.02))],
        models=models,
        beam_model_map=(0, 1, 0, 1),
        n_time=n_time,
        pointing_error=0.0,
    )
    return field.image(
        [ms_xdt],
        beam_models=[field.beam_dataset(model, "circular") for model in models],
        clean_mask=np.ones(field.IMAGE_SIZE, dtype=bool),
        cycle_controls=cycle_controls,
        restore=False,
    )


def test_a_long_change_does_not_count_as_growth_with_briggs_weights(monkeypatch):
    """The first change of the sky model is 6 times too long, and a sixth of it stays. The
    weights of the data tell nothing of what the images gained by it: with them, the sum for
    the whole change would seem to be left."""
    imager = IMAGERS["cube_single_field"]
    lengths, n_grown, kept = [6.0], [], []

    def too_long(img_xds, *args, **kwargs):
        before = img_xds.SKY_MODEL.values.copy() if "SKY_MODEL" in img_xds else 0.0
        result = imager.model_update(img_xds, *args, **kwargs)
        length = lengths.pop() if lengths else 1.0
        img_xds.SKY_MODEL.values[:] = before + length * (img_xds.SKY_MODEL - before)
        return result

    remember_best_model = chi_squared.remember_best_model

    def recorded(img_xds, history, *args, **kwargs):
        remember_best_model(img_xds, history, *args, **kwargs)
        n_grown.append(history[0, 0]["n_grown"])
        kept.append(history[0, 0]["last"])

    changed = type(imager)(
        "Changed", (imager,), {"model_update": staticmethod(too_long)}
    )
    monkeypatch.setitem(IMAGERS, "cube_single_field", changed)
    monkeypatch.setattr(chi_squared, "remember_best_model", recorded)
    _, _, record = field.image(
        [field.with_spread_weights(field.observe())],
        gridder="w_projection",
        weighting={"weighting": "briggs", "robust": -2.0},
        cycle_controls={"max_cycles": 4, "refinement_fraction": None},
    )
    assert record[0, 0, 0]["stop_description"] == "Reached max_cycles"
    assert n_grown == [0] * 5
    assert kept == sorted(kept, reverse=True) and kept[-1] < 1e-3 * kept[0]


def test_a_run_whose_shortened_changes_explode_ends_with_its_best_model():
    """Nearly every change of the sky model is shortened, so chi squared of the sky model is
    only estimated. The best one is that of the first model update. The run gets it back twice,
    and its chi squared is exact then."""
    controls = {"max_cycles": 12, "gain": 0.2, "min_psf_fraction": 0.33}
    _, timing_df, record = image_with_four_antennas(
        2.5, 4, {**controls, "max_point_sources": 0}
    )
    assert timing_df.n_cycles.item() < 12
    for key, of_plane in record.items():
        n_two, values = of_plane["one_level_after"], of_plane["chi_squared_kept"]
        assert of_plane["n_model_updates_kept"] == np.argmin(values[:n_two]) == 1
        assert values[n_two] == values[-1] == min(values) < 0.5 * values[1]
        assert of_plane["stop_code"].imaging == 5, key


def test_the_best_model_has_the_list_of_its_cycle(monkeypatch):
    """The listed source is too bright in the first model update, nearly right in the second
    one, and then worse and worse, also when the run goes on with one level after the fourth
    one. All changes are taken as a whole."""
    listed = [((25.4, 30.3), (2.0, -0.15, 0.1, -0.05))]
    ms_xdt = field.observe(n_time=6, sources=[*field.SOURCES, *listed])
    monkeypatch.setattr(
        take_model_step,
        "take_model_step",
        lambda *_: (np.ones((1, 1, 4)), np.zeros((2, 1, 1, 4))),
    )

    def image(max_cycles):
        with monkeypatch.context() as patch:
            factors = (1.2, 1.01, 1.1, 1.3, 1.4, 1.5)
            field.list_in_model_updates(patch, "cube_single_field", listed, factors)
            return field.image(
                [ms_xdt],
                gridder="w_projection",
                cycle_controls={"max_cycles": max_cycles},
            )

    img_xds, timing_df, record = image(8)
    assert timing_df.n_cycles.item() == 6
    for fields in record.values():
        assert fields["one_level_after"] == 4
        assert fields["n_model_updates_kept"] == 2
        assert fields["stop_code"].imaging == 5
    expected = np.multiply(listed[0][1], [1.01, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(img_xds.POINT_SOURCE_FLUX[0, 0, :, 0], expected)
    best_xds, _, best_record = image(2)
    assert "n_model_updates_kept" not in best_record[0, 0, 0]
    assert set(img_xds.data_vars) == set(best_xds.data_vars)
    for name in best_xds.data_vars:
        np.testing.assert_array_equal(img_xds[name], best_xds[name], name)
