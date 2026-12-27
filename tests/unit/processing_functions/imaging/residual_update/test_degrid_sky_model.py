"""The degridder for the faint pixels: how its error is measured, and its memory.

The visibilities of polarized emission in mosaics are tested in
``test_predict_sky_model.py``."""

import numpy as np
import pytest
import toolviper.utils.logger as logger

from astroviper.processing_functions.antenna_beams.jones_beams import (
    pack_beam_models,
    packed_model_at_channels,
)
from astroviper.processing_functions.imaging.gridders.aw_projection import (
    aw_projection_image,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions import (
    aw_term,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
)
from astroviper.processing_functions.imaging.residual_update import degrid_sky_model
from astroviper.processing_functions.imaging.residual_update.predict_sky_model import (
    predict_sky_model_visibilities,
)
from tests.unit.processing_functions.imaging import mosaic_test_data as data
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

DIMS = ("time", "frequency", "polarization", "l", "m")
TANGENT_POINT = np.array([0.4, 1.1])
WAVELENGTH_OVER_DIAMETER = 299792458.0 / 1.1e9 / 25.0


@pytest.fixture
def observe():
    """Two phase centres, eight antennas with two beam models that do not end, and an image
    with emission in 72 x 78 pixels, which are as wide as a twelfth of a beam."""
    models = [aperture_model(1), aperture_model(2)]

    def make(frequency=(1.1e9,), image_frequency=(1.1e9,), largest_w=30.0):
        mosaic = data.make_mosaic(
            "circular",
            TANGENT_POINT,
            [(0.0, 0.0), (0.012, 0.004)],
            beam_model_map=[0, 1, 1, 0, 1, 0, 0, 1],
            frequency=frequency,
            pointing_error=0.0,
            baseline_length=np.array([60.0, 60.0, largest_w]),
            models=models,
            zenith_step=0.0,
        )
        mosaic.response["beam_models"] = pack_beam_models(
            [as_dataset(model, data.CORRELATIONS["circular"]) for model in models],
            frequency,
            beyond_valid_radius="extrapolate",
        )
        img_xds = data.make_image(TANGENT_POINT, 72, 78, 1e-3, image_frequency)
        shape = (1, len(image_frequency), 4, 72, 78)
        img_xds["PRIMARY_BEAM"] = (DIMS, np.full(shape, 0.5))
        sky = np.random.default_rng(1).normal(size=shape)
        img_xds["SKY_MODEL"] = (DIMS, sky, {"type": "sky"})
        img_xds.attrs["data_groups"]["model"] = {
            "sky": "SKY_MODEL",
            "primary_beam": "PRIMARY_BEAM",
        }
        ps_xdt = {"ms_0": mosaic.ms_xdt}
        add_tangent_plane_data_group(ps_xdt, img_xds)
        return ps_xdt, img_xds, {"antenna_responses": {"ms_0": mosaic.response}}

    return make


def predict(observation, tolerance=1e-3, **params):
    ps_xdt, img_xds, products = observation
    predict_sky_model_visibilities(
        ps_xdt,
        img_xds.copy(),
        products,
        "tangent_plane",
        instrument_polarization_basis="circular",
        processing_function_threads=4,
        complex_dtype=np.complex128,
        visibility_prediction_params={
            "n_dft_pixels": 0,
            "convolution_function_tolerance": tolerance,
            **params,
        },
    )
    return ps_xdt["ms_0"].VISIBILITY_CYCLE_MODEL.values


def relative_error(found, exact, **selection):
    """Rms of the difference over the rms of the exact values, without NaN."""
    squares = [np.nanmean(np.abs(x) ** 2, **selection) for x in (found - exact, exact)]
    return np.sqrt(np.divide(*squares))


@pytest.mark.parametrize("n_lattice", [256, 24])
def test_the_error_is_that_of_the_data_that_are_imaged(observe, n_lattice, monkeypatch):
    """One antenna points an eighth of a beam elsewhere: the error is the one of all data. If
    it has no valid data, its pointing changes nothing. The lattice has the pixels of the
    image, or groups of them."""
    monkeypatch.setattr(degrid_sky_model, "_N_LATTICE", n_lattice)
    warnings = []
    monkeypatch.setattr(logger, "warning", warnings.append)

    def measure(offset, has_data):
        ps_xdt, _, products = observation = observe()
        ms_xdt, response = ps_xdt["ms_0"], products["antenna_responses"]["ms_0"]
        response["pointing_ra_dec"][:, 2, 1] += offset
        of_antenna = (ms_xdt.baseline_antenna1_name == "ea02") | (
            ms_xdt.baseline_antenna2_name == "ea02"
        )
        ms_xdt.FLAG[:, of_antenna.values] = not has_data
        exact = predict(observation, predict="dft")
        found = predict(observation, tolerance=3e-4)
        used = ~ms_xdt.FLAG.values
        error = relative_error(found[used], exact[used])
        return products["gridded_prediction_error"].item(), error

    recorded, error = measure(WAVELENGTH_OVER_DIAMETER / 8, has_data=True)
    assert error > 5e-3 and 1 / 1.5 < recorded / error < 1.5
    assert "mean of the pointings" in warnings.pop()
    recorded, error = measure(WAVELENGTH_OVER_DIAMETER / 8, has_data=False)
    assert error < 1e-3 and 1 / 2.5 < recorded / error < 2.5 and not warnings
    assert measure(0.0, has_data=False) == (recorded, error)


@pytest.mark.parametrize(
    "effect",
    [{"channel_width": 5e7}, {"channel_width": 2e7, "hanning_smoothing": True}],
)
def test_the_error_has_the_means_that_the_degridder_leaves_out(
    observe, monkeypatch, effect
):
    """The direct sum, with which the degridder compares itself, has channels of 50 MHz, or
    smoothed ones of 20 MHz."""
    warnings = []
    monkeypatch.setattr(logger, "warning", warnings.append)
    observation = observe()
    products = observation[-1]
    products["antenna_responses"]["ms_0"].update(effect)
    exact = predict(observation, predict="dft")
    error = relative_error(predict(observation, tolerance=3e-4), exact)
    recorded = products["gridded_prediction_error"].item()
    assert error > 5e-3 and 1 / 1.5 < recorded / error < 1.5
    assert "leaves out the mean over a channel or its smoothing" in warnings.pop()


def test_measurement_sets_share_the_ffts(observe, monkeypatch):
    """The gridder gets both sets at once, and each has the visibilities it has alone."""
    names_of_sets = []
    degrid = degrid_sky_model.degrid_measurement_sets

    def spy(gridder, ps_xdt, *args, **kwargs):
        names_of_sets.append(list(ps_xdt))
        degrid(gridder, ps_xdt, *args, **kwargs)

    monkeypatch.setattr(degrid_sky_model, "degrid_measurement_sets", spy)
    ps_xdt, _, products = observation = observe()
    expected = predict(observation)
    assert names_of_sets.pop(0) == ["ms_0"]
    names_of_sets.clear()
    ps_xdt["ms_1"] = ps_xdt["ms_0"].copy()
    responses = products["antenna_responses"]
    responses["ms_1"] = responses["ms_0"]
    for found in (
        predict(observation),
        ps_xdt["ms_1"].VISIBILITY_CYCLE_MODEL.values,
    ):
        np.testing.assert_allclose(found, expected, rtol=1e-12)
    # The other calls measure the error with a small part of the data.
    assert names_of_sets[0] == ["ms_0", "ms_1"]


def test_tables_that_do_not_fit_into_the_memory_together(observe, monkeypatch):
    """The three channels of the data belong to one of the image, and each has its table."""
    frequency = [1.02e9, 1.1e9, 1.18e9]
    observation = observe(frequency, image_frequency=(1.1e9, 1.3e9))
    exact = predict(observation, predict="dft")
    calls = []

    def record(*args, table_frequency, **options):
        gcf_xds = aw_term.make_aw_term(
            *args, table_frequency=table_frequency, **options
        )
        calls.append((table_frequency.tolist(), gcf_xds.A_TERM.nbytes))
        return gcf_xds

    monkeypatch.setattr(degrid_sky_model, "make_aw_term", record)

    def groups():
        calls.clear()
        products = observation[-1]
        products.pop("degridder_tables", None)
        error = relative_error(predict(observation), exact, axis=(0, 1, 3))
        assert error.max() < 1e-3, error
        assert products["gridded_prediction_error"][0] < 1e-3
        return [frequency for frequency, _ in calls]

    assert groups() == [frequency]
    monkeypatch.setattr(aw_term, "MAX_TABLE_SIZE", int(0.7 * calls[0][1]))
    assert groups() == [frequency[:2], frequency[2:]]


@pytest.mark.parametrize(
    "tolerance, reason",
    [
        (1e-4, "ends at 0.01818 rad"),
        (1e-2, "pixels of the image must be smaller than .* got 0.001 rad"),
    ],
)
def test_a_beam_without_a_table_goes_through_the_direct_sum(
    observe, tolerance, reason, monkeypatch
):
    """The beam ends with an edge. There is one warning in a run."""
    warnings = []
    monkeypatch.setattr(logger, "warning", warnings.append)
    observation = observe()
    products = observation[-1]
    products["antenna_responses"]["ms_0"]["beam_models"] = pack_beam_models(
        2 * [{"func": "airy", "dish_diameter": 25.0, "max_rad_1GHz": 0.02}], [1.1e9]
    )
    exact = predict(observation, predict="dft")
    for _ in range(2):
        found = predict(observation, tolerance=tolerance)
        np.testing.assert_array_equal(found, exact)
        assert not products["gridded_model_flux"].any()
        assert products["degridder_tables"] == {tolerance: None}
    assert len(warnings) == 1
    with pytest.raises(ValueError, match=reason):
        predict(observation, tolerance=tolerance, predict="gridded")


@pytest.mark.parametrize("limit", [aw_term.MAX_TABLE_SIZE, 2_400_000])
def test_the_memory_is_known_before_the_data(observe, limit, monkeypatch):
    """The largest arrays: uv planes, tables, images of the correlations and visibilities.
    The tables are for any ``w``, and these data have a large one. 9 MB are for a thread and
    the plans of the FFTs. With the second limit for the tables one alone is 1.6 times as
    large, because ``w`` widens its support."""
    for module in (aw_term, degrid_sky_model):
        monkeypatch.setattr(module, "MAX_TABLE_SIZE", limit)
    ps_xdt, img_xds, products = observation = observe(largest_w=3000.0)
    allocated = {}

    def record(module, name, size):
        function = getattr(module, name)

        def call(*args, **options):
            result = function(*args, **options)
            allocated[name] = max(allocated.get(name, 0), size(result))
            return result

        monkeypatch.setattr(module, name, call)

    record(aw_projection_image, "_allocate_uv_planes", lambda planes: planes.nbytes)
    record(degrid_sky_model, "make_aw_term", lambda gcf_xds: gcf_xds.A_TERM.nbytes)
    record(degrid_sky_model, "_correlation_planes", lambda planes: planes.nbytes)
    predicted = predict(observation, tolerance=1e-2)
    allocated["visibilities"] = predicted.nbytes
    n_time, n_baseline, *n_visibility = predicted.shape
    models = products["antenna_responses"]["ms_0"]["beam_models"]
    known = degrid_sky_model.degridder_bytes(
        img_xds,
        np.array([(0.0, 0.0), (0.012, 0.004)]),
        [packed_model_at_channels(model, [0]) for model in models],
        1e-2,
        (n_time * n_baseline, *n_visibility),
    )
    assert len(allocated) == 4
    assert (allocated["make_aw_term"] > 1.5 * limit) == (limit == 2_400_000)
    size = sum(allocated.values())
    assert size <= known - 9e6 <= 5 * size, allocated
