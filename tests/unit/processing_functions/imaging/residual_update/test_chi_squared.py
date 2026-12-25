"""Chi squared of the residual visibilities, and the end of a channel in which it grows: on
samples and numbers made by hand, and at the zenith with the exact interferometer."""

import numpy as np
import xarray as xr

from astroviper.processing_functions.imaging.residual_update import chi_squared
from astroviper.processing_functions.imaging.utils.imaging_dict import Key
from tests.unit.processing_functions.imaging import exact_small_field as field

DIMS = ("time", "frequency", "polarization", "l", "m")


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
    expected = {frequency: [0.0, 0.0] for frequency in channels}
    for ms_xdt in measurement_sets.values():
        ms_xdt["WEIGHT_IMAGING"] = ms_xdt.WEIGHT.copy(deep=True)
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
            is_flagged = ms_xdt.FLAG.values[t, b, f, p]
            is_gridded = np.isfinite(ms_xdt.WEIGHT_IMAGING.values[t, b, f, p])
            if weight > 0.0 and is_gridded and not is_flagged and b != 4:
                sums = expected[ms_xdt.frequency.values[f]]
                sums[0] += weight * abs(ms_xdt.VISIBILITY.values[t, b, f, p]) ** 2
                sums[1] += 1

    img_xds = field.empty_image(field.CORRELATIONS["circular"], frequency=channels)
    img_xds.attrs["data_groups"] = {"residual": {}}
    chi_squared.add_chi_squared(measurement_sets, img_xds, "base")

    group = img_xds.attrs["data_groups"]["residual"]
    for i, role in enumerate(("chi_squared", "n_valid")):
        found = img_xds[group[role]]
        assert found.dims == ("time", "frequency") and found.dtype == np.float64
        np.testing.assert_allclose(
            found.values[0], [expected[f][i] for f in channels], rtol=1e-12
        )


# Chi squared of a channel after 0, 1, ... model updates, where None is a change that was
# shortened, and the number of the updates whose sky model comes back.
CHANNELS = (
    ([100, 5, 4, 4.1, 4.2, 4.3], 2),
    ([100, 5, 6, 6, 7, 1], 1),  # the sky model stayed the same once
    ([100, 5, 6, None, 7, 1], 1),
    ([100, 110, 120, 1, 1, 1], 0),
    ([100, 5, 6, 5.5, 5.6, 5.5], None),
    ([100, 5, 5 * (1 + 6e-7), 5 * (1 + 12e-7), 5 * (1 + 18e-7), 5], None),
    ([100, 1e-11, 2e-11, 3e-11, 4e-11, 5e-11], None),  # rounding
)


def test_a_channel_in_which_chi_squared_grows_twice_gets_its_best_model_back():
    rng = np.random.default_rng(8)
    n_channel = len(CHANNELS)
    models = rng.normal(size=(6, 1, n_channel, 2, 5, 4)).astype(np.float32)
    models *= rng.random(models.shape) < 0.3
    models[0] = 0.0
    img_xds = xr.Dataset({"CHI_SQUARED": (("time", "frequency"), np.ones((1, 7)))})
    data_groups = {"residual": {"chi_squared": "CHI_SQUARED"}}
    img_xds.attrs["data_groups"] = data_groups
    history, returned_after = {}, {}
    for n in range(6):
        values = [of_updates[n] for of_updates, _ in CHANNELS]
        is_exact = np.array([[value is not None for value in values]])
        img_xds.CHI_SQUARED.values[0] = [value or 1e9 for value in values]
        if n > 0:
            img_xds["SKY_MODEL"] = (DIMS, models[n].copy())
            data_groups["model"] = {"sky": "SKY_MODEL"}
        has_returned = chi_squared.return_to_best_model(img_xds, history, is_exact, n)
        for channel in range(n_channel * (n > 0)):
            found = img_xds.SKY_MODEL.values[0, channel]
            if not np.array_equal(found, models[n][0, channel]):
                returned_after[channel] = n
                best = CHANNELS[channel][1]
                np.testing.assert_array_equal(found, models[best][0, channel])
        assert has_returned == (n in returned_after.values())
    assert returned_after == {0: 4, 1: 4, 2: 4, 3: 2}

    state = {"divergence_stopped": np.zeros((1, n_channel, 2), dtype=bool)}
    record = {Key(0, p, c): {} for c in range(n_channel) for p in range(2)}
    chi_squared.record_best_model(state, record, history)
    for key, fields in record.items():
        best = CHANNELS[key.chan][1]
        assert fields.get("n_model_updates_kept") == best
        assert state["divergence_stopped"][0, key.chan, key.pol] == (best is not None)


def test_a_run_that_gets_worse_ends_with_its_best_model():
    """Nine equal antennas follow a field through the zenith for 14 minutes. Their beams make
    half a turn there, and the uv coverage is thin. The images do not tell that the sky model
    gets worse: every change of it is taken as a whole."""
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
            cycle_controls={"max_cycles": max_cycles},
        )

    img_xds, timing_df, record = image(40)
    fields = record[0, 0, 0]
    n_best = fields["n_model_updates_kept"]
    assert 10 < n_best and timing_df.n_cycles.item() == n_best + 2
    # One value for the residual update before each model update, and one for the last.
    values = fields["chi_squared"]
    assert fields["n_valid"] == [ms_xdt.VISIBILITY.size] * (n_best + 3)
    assert np.argmin(values[:-1]) == n_best and values[-1] == values[n_best]
    assert values[n_best] < 0.02 * values[0]
    for key, of_plane in record.items():
        assert of_plane["model_step"] == 1.0
        assert of_plane["stop_code"].imaging == 5, key
        assert of_plane["chi_squared"] == values

    best_xds, _, best_record = image(n_best)
    assert "n_model_updates_kept" not in best_record[0, 0, 0]
    for name in ("SKY_MODEL", "SKY_RESIDUAL", "SKY_RESTORED"):
        np.testing.assert_array_equal(img_xds[name], best_xds[name])
