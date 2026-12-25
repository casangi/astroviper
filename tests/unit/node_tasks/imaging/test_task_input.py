"""What an imaging task loads: enough for the exact visibilities of a sky model."""

import numpy as np
import pytest

from astroviper.node_tasks.imaging.image_cube_single_field import (
    select_processing_set_channel,
    visibility_to_image_frequency_maps,
)
from astroviper.node_tasks.imaging.task_input import (
    load_task_visibilities,
    make_task_image,
)
from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.coordinates.observation_geometry import (
    add_observation_geometry,
    baseline_antennas,
)
from astroviper.processing_functions.imaging.utils import drop_auto_correlations
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    make_antenna_response,
)
from astroviper.processing_functions.visibility_prediction.point_source_visibilities import (
    add_point_source_visibilities,
)
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

POLARIZATION = ["XX", "XY", "YX", "YY"]
FREQUENCY = 1.05e9 + 0.1e9 * np.arange(4)
PHASE_CENTER = np.array([[4.97, 0.3]])
SOURCE = np.array([[4.972, 0.301], [4.974, 0.303]])
FLUX = np.array([[1.2, 0.1 + 0.2j, 0.1 - 0.2j, 0.8], [1.9, -0.3j, 0.3j, 2.1]])
BEAM_MODELS = [
    as_dataset(aperture_model(1), POLARIZATION),
    as_dataset(aperture_model(2, (0.3, 0.9, 1.5)), POLARIZATION),
]
# The antennas (numbers in the layout), the beam model of each, and the number of times
OBSERVATIONS = {
    "first": ([0, 3, 7, 12], [0, 1, 1, 0], 3),
    "second": ([9, 3, 1], [0, 1, 1], 2),
}


def pointing_ra_dec(ms_name):
    """Of each antenna at each time, up to 10 arcmin from the phase centre."""
    antennas, _, n_time = OBSERVATIONS[ms_name]
    offset = np.random.default_rng(n_time).uniform(
        -3e-3, 3e-3, (n_time, len(antennas), 2)
    )
    return PHASE_CENTER + offset


@pytest.fixture(scope="module")
def processing_set_store(tmp_path_factory):
    """Two simulated observations with different antennas and with autocorrelations."""
    from astroviper.distributed_applications.simulation import simulate_processing_set

    store = str(tmp_path_factory.mktemp("task_input") / "two_arrays.ps.zarr")
    for ms_name, (antennas, beam_model_map, n_time) in OBSERVATIONS.items():
        simulate_processing_set(
            ps_store=store,
            ms_name=ms_name,
            antenna_xds=read_telescope_layout(
                "vla.d",
                antenna_selection=antennas,
                polarization_type=["X", "Y"],
                antenna_receptor_angle=0.7,
            ),
            time_params={
                "time_start": "2026-03-01T14:00:00",
                "time_delta": 1800.0,
                "n_samples": n_time,
            },
            frequency_params={
                "freq_start": FREQUENCY[0],
                "freq_delta": 0.1e9,
                "n_channels": FREQUENCY.size,
            },
            polarization=POLARIZATION,
            point_source_flux=FLUX[:, None, None],
            point_source_ra_dec=SOURCE[None],
            phase_center_ra_dec=PHASE_CENTER,
            pointing_ra_dec=pointing_ra_dec(ms_name),
            beam_models=BEAM_MODELS,
            beam_model_map=beam_model_map,
            uvw_params={"auto_correlations": True},
            n_time_chunks=1,
            n_frequency_chunks=1,
        )
    return store


@pytest.mark.parametrize("io_engine", ["chunk", "xradio"])
def test_the_visibilities_follow_from_what_a_task_loads(
    io_engine, processing_set_store
):
    """The geometry that stays with the data is that of the simulator. It gives the
    simulated visibilities of one channel without the autocorrelations."""
    image_params = {
        "phase_direction": PHASE_CENTER[0],
        "image_size": [4, 4],
        "cell_size": np.array([-1e-4, 1e-4]),
        "time_coords": [0],
        "polarization_coords": ["I", "Q", "U", "V"],
    }
    task_coords = {"frequency": {"data": FREQUENCY}}
    img_xds = make_task_image(image_params, task_coords, "linear")
    ps_xdt = load_task_visibilities(
        img_xds,
        None,
        io_engine,
        processing_set_store,
        {ms_name: {"frequency": slice(0, 4)} for ms_name in OBSERVATIONS},
        task_coords,
        "base",
        "linear",
        None,
        load_sub_datasets=True,
    )
    model_of_antenna = {
        str(name): model
        for ms_name, (_, beam_model_map, _) in OBSERVATIONS.items()
        for name, model in zip(
            ps_xdt[ms_name]["antenna_xds"].antenna_name.values,
            beam_model_map,
            strict=True,
        )
    }
    add_observation_geometry(ps_xdt, "base", "icrs", 2, model_of_antenna)
    channel = select_processing_set_channel(
        ps_xdt, visibility_to_image_frequency_maps(ps_xdt, img_xds), 2
    )
    assert set(channel) == set(OBSERVATIONS)
    for ms_name, ms_xdt in channel.items():
        drop_auto_correlations(ms_xdt)
        _, beam_model_map, n_time = OBSERVATIONS[ms_name]
        n_antenna = len(beam_model_map)
        n_baseline = n_antenna * (n_antenna - 1) // 2
        assert ms_xdt.VISIBILITY.shape == (n_time, n_baseline, 1, 4)

        geometry_xds = ms_xdt["observation_geometry_xds"].dataset
        for name, expected in [
            ("PHASE_CENTER_RA_DEC", np.tile(PHASE_CENTER, (n_time, 1))),
            ("POINTING_RA_DEC", pointing_ra_dec(ms_name)),
            ("ANTENNA_RECEPTOR_ANGLE", np.full(n_antenna, 0.7)),
            ("BEAM_MODEL_MAP", beam_model_map),
        ]:
            np.testing.assert_array_equal(geometry_xds[name], expected, err_msg=name)

        frequency = ms_xdt.frequency.values
        np.testing.assert_array_equal(frequency, FREQUENCY[2:3])
        antenna_response = make_antenna_response(
            ms_xdt.polarization.values.tolist(),
            geometry_xds.PHASE_CENTER_RA_DEC.values,
            geometry_xds.POINTING_RA_DEC.values,
            geometry_xds.ZENITH_DIRECTION.values,
            geometry_xds.BEAM_MODEL_MAP.values,
            pack_beam_models(BEAM_MODELS, frequency),
            np.arange(16),
            geometry_xds.ANTENNA_RECEPTOR_ANGLE.values,
        )
        visibility = np.zeros(ms_xdt.VISIBILITY.shape, np.complex128)
        add_point_source_visibilities(
            visibility,
            ms_xdt.UVW.values,
            *baseline_antennas(ms_xdt),
            frequency,
            FLUX[:, None, None],
            SOURCE[None],
            antenna_response,
        )
        np.testing.assert_allclose(
            visibility, ms_xdt.VISIBILITY.values, rtol=0, atol=1e-10
        )
