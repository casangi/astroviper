"""The degridder for the faint pixels of a sky with Taylor terms against the direct sum.

The direct sum itself is tested in ``test_predict_taylor_sky.py``, and the choice of the
tables of the beams in ``test_aw_term.py``."""

import numpy as np
import pytest
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.imaging.gridders.aw_projection.pixel_images import (
    PixelImages,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions import (
    aw_term,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
)
from astroviper.processing_functions.imaging.residual_update import (
    degrid_sky_model,
    degrid_taylor_sky,
)
from astroviper.processing_functions.imaging.residual_update.predict_taylor_sky import (
    make_sky_xds,
    predict_taylor_sky,
)
from tests.unit.processing_functions.imaging import mosaic_test_data as data
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

TANGENT_POINT = np.array([0.4, 1.1])
REFERENCE_FREQUENCY = 1.2e9
# The beam models have a bend at 1.2 GHz.
FREQUENCY = {
    "first": 1.15e9 + 1e7 * np.arange(9),
    "second": 1.165e9 + 1e7 * np.arange(4),
}
SIZE, N_TAYLOR_TERMS = (72, 78), 3
MODELS = [aperture_model(1), aperture_model(2)]


@pytest.fixture
def observe():
    """Two phase centres, two Measurement Sets with different channels, and antennas with one
    or two beam models that do not end."""

    def make(frequency=FREQUENCY, beam_model_map=(0, 1, 1, 0, 1, 0), largest_w=30.0):
        img_xds = data.make_image(TANGENT_POINT, *SIZE, 1e-3, (REFERENCE_FREQUENCY,))
        ps_xdt, responses = {}, {}
        for seed, (ms_name, of_ms) in enumerate(frequency.items()):
            mosaic = data.make_mosaic(
                "circular",
                TANGENT_POINT,
                [(0.0, 0.0), (0.012, 0.004)],
                beam_model_map=beam_model_map,
                frequency=of_ms,
                pointing_error=0.0,
                baseline_length=np.array([60.0, 60.0, largest_w]),
                models=MODELS,
                zenith_step=0.0,
                seed=seed,
            )
            ps_xdt[ms_name], responses[ms_name] = mosaic.ms_xdt, mosaic.response
            mosaic.response["beam_models"] = pack_beam_models(
                [as_dataset(model, data.CORRELATIONS["circular"]) for model in MODELS],
                of_ms,
                beyond_valid_radius="extrapolate",
            )
        add_tangent_plane_data_group(ps_xdt, img_xds)
        axes = {f"{axis}_raster": np.linspace(-0.05, 0.05, 31) for axis in ("l", "m")}
        distance = axes["l_raster"][:, None] ** 2 + axes["m_raster"] ** 2
        normalization_xds = xr.Dataset(
            {
                "PRIMARY_BEAM": (
                    ("time", "frequency", *axes),
                    np.exp(-distance / 0.03**2)[None, None],
                ),
                "TAYLOR_VARIABLE": ("image_channel", [-0.2, 0.0, 0.3]),
            },
            coords=axes,
        )
        products = {
            "antenna_responses": responses,
            "taylor_normalization_xds": normalization_xds,
        }
        return ps_xdt, img_xds, products

    return make


def make_sky(img_xds, n_pixel=4000):
    """Pixels all over the image. Each has other terms, and the sum of them has other faint
    pixels at each frequency."""
    rng = np.random.default_rng(1)
    pixels = rng.choice(np.prod(SIZE), n_pixel, replace=False)
    flux = rng.lognormal(sigma=1.0, size=(n_pixel, 1, 1)) * [1.0, 0.3, 0.3, 0.1]
    flux = flux * rng.normal(size=(n_pixel, N_TAYLOR_TERMS, 4)) * [[1.0], [3.0], [9.0]]
    return make_sky_xds(img_xds, *np.unravel_index(pixels, SIZE), flux)


def predict(observation, sky_xds, tolerance=1e-3, **params):
    """``{ms_name: visibilities}`` of a prediction with all pixels in the degridder."""
    ps_xdt, _, products = observation
    timing = predict_taylor_sky(
        ps_xdt,
        sky_xds,
        products,
        REFERENCE_FREQUENCY,
        "tangent_plane",
        processing_function_threads=4,
        complex_dtype=np.complex128,
        taylor_variable="frequency",
        visibility_prediction_params={
            "n_dft_pixels": 0,
            "convolution_function_tolerance": tolerance,
            **params,
        },
    )
    assert timing["T_degrid"] >= timing["T_direct_sum"] + timing["T_degridder"]
    return {
        ms_name: ms_xdt.VISIBILITY_CYCLE_MODEL.values
        for ms_name, ms_xdt in ps_xdt.items()
    }


def errors(found, exact):
    """``{ms_name: [n_frequency]}``, rms of the difference over the rms of the exact values."""
    return {
        ms_name: np.sqrt(
            np.mean(np.abs(found[ms_name] - of_ms) ** 2, axis=(0, 1, 3))
            / np.mean(np.abs(of_ms) ** 2, axis=(0, 1, 3))
        )
        for ms_name, of_ms in exact.items()
    }


@pytest.fixture
def tables(monkeypatch):
    """A list of the frequencies and the size of the tables that are made."""
    calls = []

    def record(*args, table_frequency, **options):
        gcf_xds = aw_term.make_aw_term(
            *args, table_frequency=table_frequency, **options
        )
        calls.append((table_frequency.tolist(), gcf_xds.A_TERM.nbytes))
        return gcf_xds

    monkeypatch.setattr(degrid_sky_model, "make_aw_term", record)
    return calls


def test_each_channel_has_its_own_sky_and_its_beams(observe, tables, monkeypatch):
    """A channel between two tables takes both. If not all tables fit into the memory, each
    channel finds its two in one group."""
    ps_xdt, img_xds, products = observation = observe(largest_w=300.0)
    # A channel without valid samples is not predicted.
    ps_xdt["first"].FLAG[:, :, 1] = True
    sky_xds = make_sky(img_xds)
    exact = predict(observation, sky_xds, predict="dft")
    assert "gridded_prediction" not in products and not tables

    def error_of_channels():
        tables.clear()
        of_sets = errors(predict(observation, sky_xds), exact)
        assert np.flatnonzero(np.isnan(of_sets["first"])).tolist() == [1]
        largest = max(np.nanmax(of_ms) for of_ms in of_sets.values())
        assert largest < 1.7e-3, of_sets
        recorded = products["gridded_prediction"]
        assert 0.2 * largest < recorded["error"] < 1.7e-3 and not recorded["warning"]
        return [frequency for frequency, _ in tables]

    (together,) = error_of_channels()
    all_channels = np.unique(np.concatenate(list(FREQUENCY.values())))
    assert 2 < len(together) < all_channels.size
    assert [together[0], together[-1]] == all_channels[[0, -1]].tolist()

    size = tables[0][1] / len(together)
    monkeypatch.setattr(aw_term, "MAX_TABLE_SIZE", int(2.2 * size))
    pairs = error_of_channels()
    assert pairs == [list(pair) for pair in zip(together, together[1:], strict=False)]


@pytest.mark.parametrize("n_dft_pixels, error", [(4000, 1e-12), (1000, 1e-3)])
def test_flagged_data_are_not_predicted(observe, n_dft_pixels, error):
    """Integrations, baselines and channels without valid samples are NaN. The others have
    the same visibilities as without flags, to the tolerance of the degridder."""
    ps_xdt, img_xds, products = observation = observe()
    sky_xds = make_sky(img_xds)
    expected = predict(observation, sky_xds, n_dft_pixels=n_dft_pixels)
    assert all(np.isfinite(of_ms).all() for of_ms in expected.values())
    flag = ps_xdt["first"].FLAG
    flag[1], flag[:, 3], flag[:, :, [0, 4, 5]] = True, True, True
    # A single sample is predicted with the others of its integration.
    flag[0, 0, 2] = True
    ps_xdt["second"].FLAG[:] = True
    visibilities = {name: ms_xdt.VISIBILITY for name, ms_xdt in ps_xdt.items()}

    found = predict(observation, sky_xds, n_dft_pixels=n_dft_pixels)
    assert np.isnan(found["second"]).all()
    is_left_out = flag.values.copy()
    is_left_out[0, 0, 2] = False
    np.testing.assert_array_equal(np.isnan(found["first"]), is_left_out)
    largest = np.abs(expected["first"]).max()
    np.testing.assert_allclose(
        found["first"][~is_left_out],
        expected["first"][~is_left_out],
        rtol=0.0,
        atol=error * largest,
    )
    for name, ms_xdt in ps_xdt.items():
        assert ms_xdt.VISIBILITY.identical(visibilities[name])
        assert ms_xdt.attrs["data_groups"]["cycle_model"]["flag"] == "FLAG"

    # Nothing is left to predict.
    flag[:] = True
    found = predict(observation, sky_xds, n_dft_pixels=n_dft_pixels)
    assert all(np.isnan(of_ms).all() for of_ms in found.values())


def test_channels_at_once_or_one_after_the_other(observe, monkeypatch):
    """Channels share the images of the Taylor terms, as many as fit into the memory of the
    images of four correlations. A channel alone has one image."""
    numbers, degrid = [], degrid_taylor_sky.degrid_correlations

    def record(parts, image, gcf_xds, planes, *args, **options):
        if isinstance(planes, PixelImages):  # not those that measure the error
            n_channel = max(of_ms.sizes["frequency"] for of_ms in parts.values())
            numbers.append((planes.shape[1], n_channel))
        return degrid(parts, image, gcf_xds, planes, *args, **options)

    monkeypatch.setattr(degrid_taylor_sky, "degrid_correlations", record)
    observation = observe()
    sky_xds = make_sky(observation[1])
    monkeypatch.setattr(degrid_taylor_sky, "_BYTES_OF_PIXEL", 10**6)
    at_once = predict(observation, sky_xds)
    # A channel is there for each of the two tables beside it.
    assert numbers == [(N_TAYLOR_TERMS, 2 * 9)]
    numbers.clear()
    monkeypatch.setattr(degrid_taylor_sky, "_BYTES_OF_PIXEL", 0)
    one_by_one = predict(observation, sky_xds)
    n_channel = np.unique(np.concatenate(list(FREQUENCY.values()))).size
    assert len(numbers) == n_channel and {n_plane for n_plane, _ in numbers} == {1}
    for ms_name, of_channels in errors(at_once, one_by_one).items():
        assert of_channels.max() < 3e-6, ms_name


def test_one_channel_needs_one_table(observe, tables):
    """As in a task with one channel of the data."""
    observation = observe({"first": np.array([1.19e9])})
    sky_xds = make_sky(observation[1])
    exact = predict(observation, sky_xds, predict="dft")
    of_channel = errors(predict(observation, sky_xds), exact)["first"]
    assert of_channel < 1e-3
    assert [frequency for frequency, _ in tables] == [[1.19e9]]


def test_the_brightest_pixels_are_the_same_for_each_part_of_the_data(
    observe, monkeypatch
):
    """The direct sum gets the pixels that are the brightest ones in the image, at any of its
    frequencies, not those with the largest flux in the channels of a task."""
    chosen, released = [], []

    class Recorder:
        def release(self):
            released.append(self)

        def error_of_pixels(self):
            return None

        def add_pixels(self, visibilities, pixels):
            chosen.append(~pixels)
            return {"error": np.array([np.nan]), "frequency": np.array([1.2e9])}, {}

        def warning_of_error(self, *_):
            return None

    monkeypatch.setattr(
        degrid_taylor_sky, "make_taylor_degridder", lambda *_, **__: Recorder()
    )
    ps_xdt, img_xds, products = observe()
    sky_xds = make_sky(img_xds)
    predicted = predict((ps_xdt, img_xds, products), sky_xds, n_dft_pixels=50)
    part = {"second": ps_xdt["second"].isel(frequency=[1])}
    response = {
        **products["antenna_responses"]["second"],
        "beam_models": pack_beam_models(
            [as_dataset(model, data.CORRELATIONS["circular"]) for model in MODELS],
            part["second"].frequency.values,
            beyond_valid_radius="extrapolate",
        ),
    }
    of_part = predict(
        (part, img_xds, {**products, "antenna_responses": {"second": response}}),
        sky_xds,
        n_dft_pixels=50,
    )
    np.testing.assert_allclose(
        of_part["second"][:, :, 0], predicted["second"][:, :, 1], rtol=1e-9
    )

    l, m = (sky_xds[axis].values[sky_xds[f"{axis.upper()}_INDEX"]] for axis in "lm")  # noqa: E741
    primary_beam = np.exp(-(l**2 + m**2) / 0.03**2)
    x = products["taylor_normalization_xds"].TAYLOR_VARIABLE.values
    flux = np.einsum("pts,ct->cps", sky_xds.SKY.values, x[:, None] ** np.arange(3))
    brightness = primary_beam * np.abs(flux).max(axis=(0, 2))
    expected = brightness > np.sort(brightness)[-51]
    assert len(released) == len(chosen) == 2
    for pixels in chosen:
        np.testing.assert_array_equal(pixels, expected)
    # What the degridder predicts: the first term as it is in the image.
    np.testing.assert_allclose(
        products["gridded_prediction"]["model_flux"],
        primary_beam[~expected] @ sky_xds.SKY.values[~expected, 0],
        rtol=1e-3,
    )
    # The sky alone does not say how bright a pixel is in the image.
    del products["taylor_normalization_xds"]
    with pytest.raises(KeyError, match="4000 pixels .*taylor_normalization_xds"):
        predict((ps_xdt, img_xds, products), sky_xds, n_dft_pixels=50)
    predict((ps_xdt, img_xds, products), sky_xds, n_dft_pixels=4000)


EFFECTS = {
    "channel_width": {"channel_width": 2e7},
    "hanning_smoothing": {"channel_width": 2e7, "hanning_smoothing": True},
    "uvw_rotation": {"uvw_rotation": [1e-3, 2e-2, 1e-2]},
}


@pytest.fixture(params=list(EFFECTS))
def observe_with_effect(observe, request):
    """An observation with wide channels or long integrations, and with about the primary beam
    of its antennas."""

    def make():
        ps_xdt, _, products = observation = observe()
        for ms_name, response in products["antenna_responses"].items():
            effects = {k: np.array(v) for k, v in EFFECTS[request.param].items()}
            if "uvw_rotation" in effects:
                n_time = ps_xdt[ms_name].sizes["time"]
                effects["uvw_rotation"] = np.tile(effects["uvw_rotation"], (n_time, 1))
            response.update(effects)
        normalization_xds = products["taylor_normalization_xds"]
        l, m = np.meshgrid(  # noqa: E741
            normalization_xds.l_raster, normalization_xds.m_raster, indexing="ij"
        )
        normalization_xds.PRIMARY_BEAM[:] = sum(
            0.5 * np.exp(-((l - of_l) ** 2 + (m - of_m) ** 2) / 0.0155**2)
            for of_l, of_m in ((0.0, 0.0), (0.012, 0.004))
        )
        return observation

    return make


def test_the_direct_sum_gets_the_pixels_with_the_largest_error(
    observe_with_effect, monkeypatch
):
    """The degridder leaves out the mean over a wide channel or a long integration. This error
    grows with the distance from the phase centre: some faint pixels there have more of it than
    brighter ones at the centre."""
    observation = observe_with_effect()
    sky_xds = make_sky(observation[1])
    exact = predict(observation, sky_xds, predict="dft")

    def error():
        found = predict(observation, sky_xds, n_dft_pixels=2000)
        return max(of_ms.max() for of_ms in errors(found, exact).values())

    by_error = error()
    monkeypatch.setattr(
        degrid_taylor_sky.TaylorDegridder, "error_of_pixels", lambda self: None
    )
    by_brightness = error()
    assert by_error < 0.8 * by_brightness


def test_the_error_in_a_pixel(observe, observe_with_effect, monkeypatch):
    """What an effect takes of a source, from exact sums with it and without it."""
    l_index, m_index = np.array([[36, 20, 36, 5, 60, 70], [50, 39, 70, 39, 70, 5]])
    found, error_of_pixels = (
        [],
        degrid_taylor_sky.TaylorDegridder.error_of_pixels,
    )
    monkeypatch.setattr(
        degrid_taylor_sky.TaylorDegridder,
        "error_of_pixels",
        lambda self: found.append(error_of_pixels(self)),
    )

    def make_sources(img_xds, pixels):
        flux = np.zeros((l_index[pixels].size, N_TAYLOR_TERMS, 4))
        flux[:, 0, 0] = 1.0
        return make_sky_xds(img_xds, l_index[pixels], m_index[pixels], flux)

    with_effect, without = observe_with_effect(), observe()
    predict(with_effect, make_sources(with_effect[1], slice(None)), n_dft_pixels=1)
    for pixel, error in enumerate(found[0]):
        sky_xds = make_sources(without[1], slice(pixel, pixel + 1))
        exact, expected = (
            np.concatenate([of_ms[:, :, :4] for of_ms in of_sets.values()])
            for of_sets in (
                predict(observation, sky_xds, predict="dft")
                for observation in (without, with_effect)
            )
        )
        loss = np.sqrt(
            np.mean(np.abs(expected - exact) ** 2) / np.mean(np.abs(exact) ** 2)
        )
        # For the nearest phase centre and the mean of all directions.
        assert 0.4 * loss < error < 3.5 * np.hypot(loss, 1e-3), (pixel, loss, error)


def test_the_direct_sum_where_there_can_be_no_table(observe, monkeypatch):
    """The tables of four pairs of beam models at two frequencies do not fit into the memory,
    those of one pair do."""
    messages = []
    monkeypatch.setattr(logger, "debug", messages.append)
    monkeypatch.setattr(aw_term, "MAX_TABLE_SIZE", 40 << 20)
    ps_xdt, img_xds, products = observation = observe()
    sky_xds = make_sky(img_xds)
    exact = predict(observation, sky_xds, predict="dft")
    for ms_name, found in predict(observation, sky_xds).items():
        np.testing.assert_array_equal(found, exact[ms_name])
    assert "gridded_prediction" not in products
    (message,) = (text for text in messages if "has no tables" in text)
    assert "The direct sum predicts all 4000 pixels" in message

    before = ps_xdt["first"].VISIBILITY_CYCLE_MODEL
    with pytest.raises(ValueError, match="at two frequencies near 1.15 GHz .* 4 pair"):
        predict(observation, make_sky(img_xds, 100), predict="gridded")
    assert ps_xdt["first"].VISIBILITY_CYCLE_MODEL.identical(before)

    of_one_model = observe(beam_model_map=6 * (0,))
    predict(of_one_model, sky_xds, predict="gridded")
    assert of_one_model[-1]["gridded_prediction"]["error"] < 1.7e-3
