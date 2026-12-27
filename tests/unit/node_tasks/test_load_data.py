"""Unit tests for :mod:`astroviper.node_tasks.load_data`."""

import os
import pickle
import shutil

import numpy as np
import pytest
import xarray as xr
import zarr

from astroviper.node_tasks import load_data
from astroviper.processing_functions.coordinates import observation_geometry
from astroviper.processing_functions.coordinates.observation_geometry import (
    calculate_observation_geometry,
)
from astroviper.utils.io.measurement_set_v2_input import (
    add_lazy_input_data,
    msv2_engine_available,
    open_processing_set_msv2,
)

_ENGINE_AVAILABLE, _ENGINE_REASON = msv2_engine_available()
requires_msv2_engine = pytest.mark.skipif(
    not _ENGINE_AVAILABLE, reason=_ENGINE_REASON or "needs XRADIO with open_msv2"
)


@pytest.fixture
def image_store(tmp_path):
    from tests.unit.processing_functions.image_analysis.moments_test_utils import (
        make_test_image_xds,
        write_test_image,
    )

    path = str(tmp_path / "image.img.zarr")
    write_test_image(make_test_image_xds(n_frequency=5, n_l=12, n_m=10), path)
    return path


def test_open_image_engines_agree(image_store):
    chunk = load_data.open_image("chunk", image_store)
    xradio = load_data.open_image("xradio", image_store)
    xr.testing.assert_identical(chunk.load(), xradio.load())


def test_load_image_engines_agree(image_store):
    selection = {"frequency": slice(1, 4), "m": 3}
    chunk = load_data.load_image("chunk", image_store, selection)
    xradio = load_data.load_image("xradio", image_store, selection)
    xr.testing.assert_identical(chunk.load(), xradio.load())


def test_load_image_reads_fits(tmp_path):
    from xradio.image import write_image

    from tests.unit.processing_functions.image_analysis.moments_test_utils import (
        make_test_image_xds,
    )

    image = make_test_image_xds(n_l=12, n_m=10, with_mask=False)
    path = str(tmp_path / "image.fits")
    write_image(image, path, out_format="fits")
    for i_channel in (2, np.int64(2)):
        selection = {"frequency": i_channel, "m": slice(1, 4)}
        channel = load_data.load_image("chunk", path, selection)
        np.testing.assert_allclose(
            channel.SKY.values, image.SKY.isel(frequency=[2], m=slice(1, 4)).values
        )


def test_refuses_unknown_engine(image_store):
    with pytest.raises(ValueError, match="io_engine must be"):
        load_data.open_image("zarr", image_store)


def test_stored_data_group(tmp_path):
    import json
    import os

    ms = tmp_path / "ps.zarr" / "ms0"
    os.makedirs(ms)
    group = {"correlated_data": "VISIBILITY", "uvw": "UVW"}
    (ms / "zarr.json").write_text(
        json.dumps({"attributes": {"data_groups": {"base": group}}})
    )
    assert (
        load_data.stored_data_group(str(tmp_path / "ps.zarr"), "ms0", "base") == group
    )


def test_load_processing_set_engines_agree(tmp_path):
    from xradio.measurement_set import open_processing_set

    from tests.unit.distributed_applications.imaging.test_image_cube_single_field import (
        _simulate_point_source,
    )

    store = _simulate_point_source(tmp_path)
    ps = open_processing_set(store)
    ms_name = next(iter(ps))
    frequencies = ps[ms_name].frequency.values
    selection = {ms_name: {"frequency": slice(0, frequencies.size)}}
    common = dict(frequency_coords=frequencies, processing_function_threads=1)
    chunk = load_data.load_processing_set("chunk", store, selection, "base", **common)
    xradio = load_data.load_processing_set("xradio", store, selection, "base", **common)
    group = ps[ms_name].attrs["data_groups"]["base"]
    for role in ("correlated_data", "weight", "flag", "uvw"):
        ours, reference = chunk[ms_name][group[role]], xradio[ms_name][group[role]]
        assert ours.dtype == reference.dtype, role
        np.testing.assert_array_equal(ours.values, reference.values)
    without = load_data.load_processing_set(
        "xradio", store, selection, "base", load_correlated_data=False, **common
    )
    assert group["correlated_data"] not in without[ms_name]


# --------------------------------------------------------------------------- #
# The sub-datasets that describe the observation
# --------------------------------------------------------------------------- #
PHASE_CENTER = np.repeat([[4.97, 0.3], [4.975, 0.304]], 3, axis=0)  # of 6 times
POINTING = PHASE_CENTER[:, None] + np.random.default_rng(1).uniform(
    -3e-3, 3e-3, (6, 4, 2)
)
FREQUENCY = 1.05e9 + 0.1e9 * np.arange(3)
SKY = {  # two sources with I, Q, U and V, as XX, XY, YX, YY
    "point_source_flux": np.array(
        [[1.2, 0.1 + 0.2j, 0.1 - 0.2j, 0.8], [1.9, -0.3j, 0.3j, 2.1]]
    )[:, None, None],
    "point_source_ra_dec": np.array([[[4.972, 0.301], [4.974, 0.303]]]),
}


def _aperture_beams():
    """Two aperture models without symmetry, and the model of each of the 4 antennas.
    The second one changes with the elevation."""
    from tests.unit.processing_functions.simulation.synthetic_beam_models import (
        aperture_model,
        as_dataset,
    )

    return [
        as_dataset(model, ["XX", "XY", "YX", "YY"])
        for model in (aperture_model(1), aperture_model(2, (0.3, 0.9, 1.5)))
    ], np.array([0, 1, 1, 0])


@pytest.fixture(scope="module")
def mosaic_store(tmp_path_factory):
    """A simulated observation of 2 fields; each of the 4 antennas has its own pointing."""
    from astroviper.distributed_applications.simulation import simulate_processing_set
    from astroviper.processing_functions.simulation.telescope_layout import (
        read_telescope_layout,
    )

    beam_models, beam_model_map = _aperture_beams()

    return simulate_processing_set(
        ps_store=str(tmp_path_factory.mktemp("mosaic") / "mosaic.ps.zarr"),
        antenna_xds=read_telescope_layout(
            "vla.d",
            antenna_selection=[0, 3, 7, 12],
            polarization_type=["X", "Y"],
            antenna_receptor_angle=0.7,
        ),
        direction_frame="fk5",  # that of the Measurement Set v2, too
        time_params={
            "time_start": "2026-03-01T14:00:00",
            "time_delta": 600.0,
            "n_samples": 6,
        },
        frequency_params={
            "freq_start": FREQUENCY[0],
            "freq_delta": 0.1e9,
            "n_channels": 3,
            "channel_width": 1e6,
        },
        polarization=["XX", "XY", "YX", "YY"],
        phase_center_ra_dec=PHASE_CENTER,
        pointing_ra_dec=POINTING,
        beam_models=beam_models,
        beam_model_map=beam_model_map,
        n_time_chunks=2,
        n_frequency_chunks=1,
        **SKY,
    )["ps_store"]


@pytest.fixture(scope="module")
def mosaic_msv2(mosaic_store, tmp_path_factory):
    """The Measurement Set v2 of the same observation, opened with its pointings."""
    pytest.importorskip("arcae", reason="arcae not installed")
    from astroviper.utils.io.measurement_set_v2 import write_measurement_set_v2

    path = str(tmp_path_factory.mktemp("mosaic_msv2") / "mosaic.ms")
    write_measurement_set_v2(mosaic_store, path)
    return open_processing_set_msv2(path, msv2_open_options={"with_pointing": True})


def _load_ms(io_engine, store, selection, **options):
    """The only MSv4 of a processing set, or of a lazily opened Measurement Set v2."""
    lazy_input_data = None
    if isinstance(store, xr.DataTree):
        (ms_name,) = store.children
        task = {"data_selection": {ms_name: selection}}
        add_lazy_input_data(store, {0: task}, "base", **options)
        lazy_input_data = pickle.loads(pickle.dumps(task["lazy_input_data"]))
    else:
        (ms_name,) = (entry.name for entry in os.scandir(store) if entry.is_dir())
    ps_xdt = load_data.load_processing_set(
        io_engine,
        store,
        {ms_name: selection},
        "base",
        frequency_coords=FREQUENCY[selection.get("frequency", slice(None))],
        lazy_input_data=lazy_input_data,
        **options,
    )
    return ps_xdt[ms_name]


@pytest.mark.parametrize(
    "selection",
    [
        {"frequency": slice(1, 3), "polarization": [0, 3]},
        {"time": slice(2, 5), "baseline_id": [4, 1]},
        {
            "time": [slice(0, 2), slice(4, 5)],
            "pointing_xds": {
                "time": [slice(0, 2), slice(3, 5)],
                "sample_step": 600.0,
            },
        },
    ],
    ids=["channels", "times_and_baselines", "parts_of_the_times"],
)
@pytest.mark.parametrize(
    "io_engine, store",
    [
        ("chunk", "mosaic_store"),
        ("xradio", "mosaic_store"),
        pytest.param("chunk", "mosaic_msv2", marks=requires_msv2_engine),
    ],
    ids=["chunk", "xradio", "msv2"],
)
def test_sub_datasets_give_the_geometry_of_the_observation(
    io_engine, store, selection, request
):
    """The sub-datasets are whole, but for the pointings that the task leaves out; the
    geometry is that of the task's times and baselines, as it was given to the simulator.
    The visibilities follow from it."""
    from astroviper.processing_functions.antenna_beams.jones_beams import (
        pack_beam_models,
    )
    from astroviper.processing_functions.simulation.calculate_visibilities import (
        calculate_visibilities,
    )

    store = request.getfixturevalue(store)
    ms_xdt = _load_ms(io_engine, store, selection, load_sub_datasets=True)
    assert set(ms_xdt.children) == {
        "antenna_xds",
        "field_and_source_base_xds",
        "pointing_xds",
    }
    options = {"load_sub_datasets": True, "load_pointing_table": False}
    without_table = _load_ms(io_engine, store, selection, **options)
    assert set(ms_xdt.children) - set(without_table.children) == {"pointing_xds"}
    assert ms_xdt["field_and_source_base_xds"].sizes["field_name"] == 2
    pointing_xds = ms_xdt["pointing_xds"]
    assert list(pointing_xds.data_vars) == ["POINTING_BEAM"]
    n_sample = 4 if "pointing_xds" in selection else 6
    assert pointing_xds.POINTING_BEAM.shape == (n_sample, *POINTING.shape[1:])
    of_channels = ms_xdt.frequency.attrs
    assert of_channels["observer"] == "lsrk"
    assert of_channels["channel_width"]["data"] == 1e6

    times = selection.get("time", slice(None))
    if isinstance(times, list):
        times = np.r_[tuple(times)]
    np.testing.assert_allclose(np.diff(ms_xdt.time), 600 * np.diff(np.arange(6)[times]))
    baselines = selection.get("baseline_id", slice(None))
    geometry = calculate_observation_geometry(ms_xdt, "base", "fk5")
    antenna1, antenna2 = np.triu_indices(4, 1)
    for name, expected in [
        ("phase_center_ra_dec", PHASE_CENTER[times]),
        ("pointing_ra_dec", POINTING[times]),
        ("antenna_receptor_angle", np.full(4, 0.7)),
        ("antenna1", antenna1[baselines]),
        ("antenna2", antenna2[baselines]),
    ]:
        np.testing.assert_array_equal(geometry[name], expected, err_msg=name)

    beam_models, beam_model_map = _aperture_beams()
    frequency = ms_xdt.frequency.values
    visibility = calculate_visibilities(
        uvw=ms_xdt.UVW.values,
        frequency=frequency,
        polarization=ms_xdt.polarization.values.tolist(),
        beam_model_map=beam_model_map,
        packed_beam_models=pack_beam_models(beam_models, frequency),
        mueller_selection=np.arange(16),
        **SKY,
        **geometry,
    )
    # The Measurement Set v2 stores complex64.
    tolerance = 5e-7 if isinstance(store, xr.DataTree) else 1e-12
    np.testing.assert_allclose(ms_xdt.VISIBILITY, visibility, rtol=0, atol=tolerance)


@requires_msv2_engine
def test_the_pointings_of_a_measurement_set_v2_are_read_in_blocks(
    mosaic_msv2, monkeypatch
):
    """The whole table of a survey can be larger than the image."""
    n_read = []
    read_angles = observation_geometry._read_angles

    def spy(direction, *args):
        n_read.append(direction.sizes.get("time_pointing"))
        return read_angles(direction, *args)

    monkeypatch.setattr(observation_geometry, "_ANGLES_PER_BLOCK", 16)
    monkeypatch.setattr(observation_geometry, "_read_angles", spy)
    (ms_xdt,) = mosaic_msv2.children.values()
    geometry = calculate_observation_geometry(ms_xdt, "base", "fk5")
    np.testing.assert_array_equal(geometry["pointing_ra_dec"], POINTING)
    # None: the phase centres. 0: the units and the frame.
    assert n_read == [None, 0, 2, 2, 2]


@pytest.mark.parametrize(
    "io_engine, store",
    [
        ("chunk", "mosaic_store"),
        ("xradio", "mosaic_store"),
        pytest.param("chunk", "mosaic_msv2", marks=requires_msv2_engine),
    ],
    ids=["chunk", "xradio", "msv2"],
)
def test_the_integration_times_of_the_samples(io_engine, store, request, tmp_path):
    """They come on request, cut as the visibilities, where the data have them."""
    selection = {"time": slice(2, 5), "baseline_id": [4, 1], "frequency": slice(0, 2)}
    store = request.getfixturevalue(store)
    expected = np.full((6, 6), 600.0)
    if isinstance(store, str):
        ms_xdt = _load_ms(io_engine, store, selection, load_integration_times=True)
        assert "EFFECTIVE_INTEGRATION_TIME" not in ms_xdt.data_vars
        with_times = str(tmp_path / "with_times.ps.zarr")
        store = shutil.copytree(store, with_times)
        (ms_name,) = (entry.name for entry in os.scandir(store) if entry.is_dir())
        expected -= np.arange(36.0).reshape(6, 6)
        zarr.open_group(f"{store}/{ms_name}", mode="r+").create_array(
            "EFFECTIVE_INTEGRATION_TIME",
            data=expected,
            dimension_names=("time", "baseline_id"),
        )
        zarr.consolidate_metadata(store)
    ms_xdt = _load_ms(io_engine, store, selection, load_integration_times=True)
    assert ms_xdt.EFFECTIVE_INTEGRATION_TIME.dims == ("time", "baseline_id")
    np.testing.assert_array_equal(
        ms_xdt.EFFECTIVE_INTEGRATION_TIME, expected[2:5][:, [4, 1]]
    )
    if io_engine == "chunk":
        without = _load_ms(io_engine, store, selection)
        assert "EFFECTIVE_INTEGRATION_TIME" not in without.data_vars


def test_selected_times_and_baselines_of_the_main_dataset(mosaic_store):
    """Every array is cut on its own axes. No sub-dataset comes without a request."""
    from xradio.measurement_set import open_processing_set

    selection = {
        "time": slice(2, 5),
        "baseline_id": [4, 1],
        "frequency": slice(0, 2),
    }
    (whole,) = open_processing_set(mosaic_store).children.values()
    expected = whole.to_dataset(inherit=False).isel(selection)
    for io_engine in ("chunk", "xradio"):
        ms_xdt = _load_ms(io_engine, mosaic_store, selection)
        assert not ms_xdt.children
        for name in (
            *("VISIBILITY", "WEIGHT", "FLAG", "UVW", "time", "frequency"),
            *("baseline_antenna1_name", "baseline_antenna2_name"),
        ):
            assert ms_xdt[name].dims == expected[name].dims
            np.testing.assert_array_equal(ms_xdt[name], expected[name], err_msg=name)


@pytest.mark.parametrize("io_engine", ["chunk", "xradio"])
def test_an_observation_without_a_pointing_table_loads(
    io_engine, mosaic_store, tmp_path
):
    store = str(tmp_path / "without.ps.zarr")
    shutil.copytree(mosaic_store, store, ignore=shutil.ignore_patterns("pointing_xds"))
    ms_xdt = _load_ms(io_engine, store, {}, load_sub_datasets=True)
    shutil.rmtree(store)  # all is in memory
    assert set(ms_xdt.children) == {"antenna_xds", "field_and_source_base_xds"}
    geometry = calculate_observation_geometry(
        ms_xdt, "base", "fk5", pointing="phase_center"
    )
    np.testing.assert_array_equal(
        geometry["pointing_ra_dec"], np.repeat(PHASE_CENTER[:, None], 4, axis=1)
    )
