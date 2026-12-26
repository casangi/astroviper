"""Full-stack tests of the simulate_processing_set distributed application."""

import contextlib
import functools
import re
import sys

import numpy as np
import pandas as pd
import pytest
import toolviper.utils.logger
import xarray as xr
from astropy.coordinates import SkyCoord
from xradio.measurement_set import load_processing_set, open_processing_set
from xradio.schema.check import check_datatree

import astroviper.distributed_applications as distributed_applications
import astroviper.node_tasks as node_tasks
from astroviper.distributed_applications.simulation.simulate_processing_set import (
    _KERNEL_BLOCK_BYTES,
    DISTRIBUTED_APPLICATION_TIMING_PHASES,
)
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    calculate_zenith_directions,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
)
from astroviper.processing_functions.coordinates.observatories import (
    observatory_position,
)
from astroviper.processing_functions.simulation import (
    simulate_processing_set as simulate_processing_set_pf,
)
from astroviper.processing_functions.simulation.calculate_noise import (
    DEFAULT_NOISE_PARAMS,
)
from astroviper.processing_functions.simulation.measured_visibilities import (
    resolve_data_effects_params,
)
from astroviper.processing_functions.simulation.sky_components import (
    normalize_sky_components,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    make_antenna_xds,
    read_telescope_layout,
)
from astroviper.processing_functions.visibility_prediction import visibility_kernel_cpp
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    pixels_hold_point_sources,
    point_sources_of_channel,
)
from astroviper.utils.data_partitioning import check_compute_resources
from astroviper.utils.polarization_labels import polarization_basis
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

PHASE_CENTER = SkyCoord(ra="19h59m28.5s", dec="+40d44m01.5s", frame="fk5")
SOURCE = SkyCoord(ra="19h59m50.51793355s", dec="+40d48m11.3694551s", frame="fk5")
PC = np.array([[PHASE_CENTER.ra.rad, PHASE_CENTER.dec.rad]])
SRC = np.array([[[SOURCE.ra.rad, SOURCE.dec.rad]]])
TIME_PARAMS = {
    "time_start": "2019-10-03T19:00:00.000",
    "time_delta": 1800.0,
    "n_samples": 4,
}
FREQ_PARAMS = {
    "freq_start": 3e9,
    "freq_delta": 0.2e9,
    "n_channels": 3,
    "channel_width": 1e7,
    "spectral_window_name": "SBand",
}


def run(tmp_path, **overrides):
    polarization = overrides.get("polarization", ["RR", "LL"])
    ant = read_telescope_layout(
        "vla.d",
        antenna_selection=list(range(8)),
        polarization_type=polarization_basis(polarization),
    )
    kwargs = dict(
        ps_store=str(tmp_path / "vla_sim.ps.zarr"),
        antenna_xds=ant,
        time_params=TIME_PARAMS,
        frequency_params=FREQ_PARAMS,
        polarization=polarization,
        point_source_flux=np.array([1.0, 0, 0, 1.0])[None, None, None, :],
        point_source_ra_dec=SRC,
        phase_center_ra_dec=PC,
        beam_models=[airy_disk_model("vla_nvss")],
        beam_model_map=np.zeros(8, int),
        n_time_chunks=2,
        n_frequency_chunks=3,
        overwrite=True,
    )
    kwargs.update(overrides)
    return distributed_applications.simulation.simulate_processing_set(**kwargs), kwargs


def test_full_stack_matches_processing_function(tmp_path):
    result, kwargs = run(tmp_path)
    assert isinstance(result["timing_node_tasks"], pd.DataFrame)
    assert len(result["timing_node_tasks"]) == 6
    assert list(result["timing_node_tasks"]["task_id"]) == list(range(6))
    assert result["ms_name"] == "VLA_SBand"
    assert result["timing_distributed_application"]["T_total"] > 0
    driver_keys = [
        key for _, _, steps in DISTRIBUTED_APPLICATION_TIMING_PHASES for _, key in steps
    ]
    assert {
        key for key in result["timing_distributed_application"] if key.startswith("T_")
    } - {"T_total"} <= set(driver_keys)
    assert result["timing_distributed_application"]["T_get_compute_resources"] >= 0
    assert result["compute_resources"]["compute_backend"] == "dask"
    assert result["compute_resources"]["n_hosts"] == 1

    ps_xdt = open_processing_set(result["ps_store"])
    issues = check_datatree(ps_xdt)  # XRADIO MSv4 schema checker
    assert str(issues) == "No schema issues found", str(issues)
    ms = load_processing_set(result["ps_store"])["VLA_SBand"].dataset
    assert ms.sizes == {
        "time": 4,
        "baseline_id": 28,
        "frequency": 3,
        "polarization": 2,
        "uvw_label": 3,
    }
    assert not np.isnan(ms.VISIBILITY.values).any()
    assert list(ms.polarization.values) == ["RR", "LL"]
    assert ms.frequency.attrs["spectral_window_name"] == "SBand"
    assert ms.frequency.attrs["channel_width"]["data"] == 1e7
    assert ms.time.attrs["integration_time"]["data"] == 1800.0
    assert ms.field_name.values[0] == "field_0"
    np.testing.assert_array_equal(ms.WEIGHT.values, 1.0)
    assert not ms.FLAG.values.any()

    # identical to the processing function on the full axes
    ant = kwargs["antenna_xds"]
    ref, _ = simulate_processing_set_pf(
        ms.time.values, ms.frequency.values, ["RR", "LL"], ant.ANTENNA_POSITION.values,
        observatory_position("VLA"), kwargs["point_source_flux"], SRC, PC, [airy_disk_model("vla_nvss")], np.zeros(8, int),
    )  # fmt: skip
    np.testing.assert_allclose(ms.VISIBILITY.values, ref.VISIBILITY.values, atol=1e-12)
    np.testing.assert_allclose(ms.UVW.values, ref.UVW.values, atol=1e-9)
    # antenna and field sub-datasets
    field = ps_xdt["VLA_SBand"]["field_and_source_base_xds"].dataset
    np.testing.assert_allclose(field.FIELD_PHASE_CENTER_DIRECTION.values, PC)
    assert field.FIELD_PHASE_CENTER_DIRECTION.attrs["frame"] == "icrs"
    assert ps_xdt["VLA_SBand"]["antenna_xds"].dataset.sizes["antenna_name"] == 8


def test_mosaic_fields_and_noise(tmp_path):
    pc2 = PC + np.array([[0.0, 2e-4]])
    phase_centers = np.concatenate([PC, PC, pc2, pc2])
    datasets = []
    for name in ("first", "again"):
        result, _ = run(
            tmp_path,
            ps_store=str(tmp_path / f"{name}.ps.zarr"),
            phase_center_ra_dec=phase_centers,
            field_name=["A", "A", "B", "B"],
            polarization=["RR", "RL", "LR", "LL"],
            noise_params={"t_receiver": 50.0, "random_seed": 3},
            n_time_chunks=2,
            n_frequency_chunks=1,
            ms_name="mosaic",
        )
        ps_xdt = open_processing_set(result["ps_store"])
        datasets.append(load_processing_set(result["ps_store"])["mosaic"].dataset)
    issues = check_datatree(ps_xdt)  # XRADIO MSv4 schema checker
    assert str(issues) == "No schema issues found", str(issues)
    ms, again = datasets
    assert list(ms.field_name.values) == ["A", "A", "B", "B"]
    field = ps_xdt["mosaic"]["field_and_source_base_xds"].dataset
    assert list(field.field_name.values) == ["A", "B"]
    np.testing.assert_allclose(
        field.FIELD_PHASE_CENTER_DIRECTION.values, np.concatenate([PC, pc2])
    )
    assert ms.sizes["polarization"] == 4
    assert np.all(ms.WEIGHT.values > 0) and np.all(ms.WEIGHT.values < 1e6)
    assert not np.isnan(ms.VISIBILITY.values).any()
    # noise is reproducible for a fixed seed
    np.testing.assert_array_equal(ms.VISIBILITY.values, again.VISIBILITY.values)


# ----------------------------------------------------------------------------
# aperture models of a store
# ----------------------------------------------------------------------------
APERTURE_MODELS = {
    "every_elevation": aperture_model(1),
    "three_elevations": aperture_model(2, elevation=(0.5, 0.9, 1.3)),
}


def write_model_store(tmp_path, polarization):
    """An ``.arm.zarr`` store of the aperture models; the default is ``three_elevations``."""
    path = str(tmp_path / "synthetic.arm.zarr")
    models = {
        name: as_dataset(model, polarization) for name, model in APERTURE_MODELS.items()
    }
    root = xr.Dataset(attrs={"default_node": "three_elevations"})
    xr.DataTree.from_dict({"/": root, **models}).to_zarr(path, mode="w")
    return path


@pytest.mark.parametrize(
    "basis, parallactic_angle_site, direction_frame, mueller_selection",
    [
        ("linear", "antenna", "icrs", None),
        ("circular", None, "fk5", [0, 2, 5, 7, 8, 11, 14, 15]),
    ],
)
def test_visibilities_with_stored_models_are_exact(
    tmp_path, basis, parallactic_angle_site, direction_frame, mueller_selection
):
    """Two models of a store and an Airy disc on antennas over 36 km, each with a
    receptor angle of its own and a pointing that is new at every time, two fields,
    and polarized sources: the data equal the sum over the exact antennas, one
    channel in a task or all of them, for all elements of the Mueller matrix or a
    selection. The mounts of the VLA are parallel, unless each antenna is put on its
    own horizon. The antenna with the Airy disc turns about the axis of the Earth."""
    circular = basis == "circular"
    polarization = ["RR", "RL", "LR", "LL"] if circular else ["XX", "XY", "YX", "YY"]
    store = write_model_store(tmp_path, polarization)
    layout = read_telescope_layout("vla.a", antenna_selection=[8, 17, 26, 0])
    receptor_angle = np.array([0.3, -1.2, 2.0, 0.0])
    antenna_xds = make_antenna_xds(
        layout.antenna_name.values,
        layout.ANTENNA_POSITION.values,
        25.0,
        "VLA",
        mount=["ALT-AZ", "ALT-AZ", "EQUATORIAL", "ALT-AZ"],
        polarization_type=["R", "L"] if circular else ["X", "Y"],
        antenna_receptor_angle=receptor_angle,
    )
    phase_centers = np.repeat(np.concatenate([PC, PC + [[2e-3, -3e-3]]]), 2, axis=0)
    rng = np.random.default_rng(7)
    pointing = phase_centers[:, None] + rng.uniform(-4e-3, 4e-3, (4, 4, 2))
    source = PC[0] + np.array([[0.006, -0.004], [-0.009, 0.011]])
    i, q, u, v = np.array([[1.0, 0.3, -0.2, 0.1], [0.7, -0.1, 0.25, -0.05]]).T
    flux = [i + v, q + 1j * u, q - 1j * u, i - v]
    if not circular:
        flux = [i + q, u + 1j * v, u - 1j * v, i - q]
    flux = np.stack(flux, axis=-1)
    data = []
    for n_time_chunks, n_frequency_chunks in [(1, 1), (2, 3)]:
        result, _ = run(
            tmp_path,
            antenna_xds=antenna_xds,
            frequency_params={
                "freq_start": 0.95e9,
                "freq_delta": 0.3e9,
                "n_channels": 3,
                "channel_width": 1e6,
            },
            polarization=polarization,
            point_source_flux=flux[:, None, None],
            point_source_ra_dec=source[None],
            phase_center_ra_dec=phase_centers,
            pointing_ra_dec=pointing,
            parallactic_angle_site=parallactic_angle_site,
            direction_frame=direction_frame,
            beam_models=[
                store + "/every_elevation",
                store,
                {"func": "airy", "dish_diameter": 12.0, "blockage_diameter": 3.0,
                 "max_rad_1GHz": 0.2},
            ],
            beam_model_map=np.array([0, 1, 2, 1]),
            beam_params=mueller_selection and {"mueller_selection": mueller_selection},
            n_time_chunks=n_time_chunks,
            n_frequency_chunks=n_frequency_chunks,
        )  # fmt: skip
        tree = load_processing_set(result["ps_store"])[result["ms_name"]]
        data.append(tree.dataset)
    ms = data[0]
    np.testing.assert_allclose(
        data[1].VISIBILITY.values, ms.VISIBILITY.values, rtol=0, atol=1e-14
    )
    names = list(antenna_xds.antenna_name.values)
    vertical_at = antenna_xds.ANTENNA_POSITION.values
    if parallactic_angle_site is None:
        vertical_at = np.tile(observatory_position("VLA"), (4, 1))
    vertical_at[2] = [0.0, 0.0, 6356752.3]  # the north pole
    terms = exact.mueller_terms(
        ms.UVW.values,
        [names.index(name) for name in ms.baseline_antenna1_name.values],
        [names.index(name) for name in ms.baseline_antenna2_name.values],
        ms.frequency.values,
        circular,
        flux,
        source,
        phase_centers,
        pointing,
        calculate_zenith_directions(ms.time.values, vertical_at, direction_frame),
        receptor_angle,
        [
            *APERTURE_MODELS.values(),
            {"dish_diameter": 12.0, "blockage_diameter": 3.0, "max_radius_1ghz": 0.2},
        ],
        np.array([0, 1, 2, 1]),
    )
    if mueller_selection is not None:
        terms[..., ~np.isin(np.arange(16).reshape(4, 4), mueller_selection)] = 0.0
    # The directions are rounded by 1 to 3e-16 rad, a phase of up to 4e-10 rad on the
    # longest baseline (1.9e5 wavelengths), for 1.7 Jy.
    np.testing.assert_allclose(
        ms.VISIBILITY.values, terms.sum(axis=-1), rtol=0, atol=1e-9
    )
    # the metadata of the antennas are in the data
    assert str(check_datatree(open_processing_set(result["ps_store"]))) == (
        "No schema issues found"
    )
    pointing_xds = tree["pointing_xds"].dataset
    np.testing.assert_array_equal(pointing_xds.POINTING_BEAM.values, pointing)
    assert pointing_xds.POINTING_BEAM.attrs["frame"] == direction_frame
    np.testing.assert_array_equal(
        tree["antenna_xds"].dataset.ANTENNA_RECEPTOR_ANGLE.values[:, 0], receptor_angle
    )


def test_unusable_beam_models_are_refused_before_anything_is_written(tmp_path):
    store = write_model_store(tmp_path, ["RR", "RL", "LR", "LL"])
    antennas = read_telescope_layout("vla.d", antenna_selection=list(range(8)))
    antennas["mount"] = antennas.mount.astype("U10")  # as long as EQUATORIAL
    equatorial, x_y = antennas.copy(deep=True), antennas.copy(deep=True)
    equatorial.mount.values[2] = "EQUATORIAL"
    x_y.mount.values[2] = "X-Y"
    linear = read_telescope_layout(
        "vla.d", antenna_selection=list(range(8)), polarization_type=["X", "Y"]
    )
    for error, match, overrides in [
        (FileNotFoundError, "no_such", {"beam_models": ["no_such.arm.zarr"]}),
        (FileNotFoundError, "no_model", {"beam_models": [store + "/no_model"]}),
        (
            ValueError,
            "'EQUATORIAL'",
            {"beam_models": [store], "antenna_xds": equatorial},
        ),
        (ValueError, "'X-Y'", {"pointing_ra_dec": PC[None], "antenna_xds": x_y}),
        (ValueError, "need antennas with the receptors", {"antenna_xds": linear}),
        (
            ValueError,
            "receptors",
            {
                "beam_models": [store],
                "antenna_xds": linear,
                "polarization": ["XX", "YY"],
            },
        ),
        (ValueError, "image_size", {"beam_params": {"image_size": [64, 64]}}),
    ]:
        with pytest.raises(error, match=match):
            run(tmp_path, **overrides)
        assert not (tmp_path / "vla_sim.ps.zarr").exists()
    # an analytic beam at the phase centre is the same for every mount
    run(tmp_path, antenna_xds=x_y)


def test_antennas_of_a_model_are_reported(tmp_path, monkeypatch):
    """The default model of a store may describe only one type of antenna."""
    messages = []
    monkeypatch.setattr(toolviper.utils.logger, "info", messages.append)
    store = write_model_store(tmp_path, ["RR", "RL", "LR", "LL"])
    of_one_type = xr.load_dataset(
        store + "/three_elevations", engine="zarr", consolidated=False
    ).assign_attrs(telescope_name="ALMA", antenna_type="DA")
    antennas = read_telescope_layout("vla.d", antenna_selection=list(range(8)))
    names = [str(name) for name in antennas.antenna_name.values]
    run(
        tmp_path,
        beam_models=[airy_disk_model("vla_nvss"), of_one_type],
        beam_model_map=np.array([0] * 6 + [1] * 2),
    )
    assert [message for message in messages if "describes" in message] == [
        "Beam model 1 describes the antennas ALMA DA; it is used for "
        f"{names[6]}, {names[7]}."
    ]


def test_channels_and_elevations_outside_of_a_model_are_reported(tmp_path, monkeypatch):
    """Once, by the application, for all tasks. The phase centre culminates at 83
    degrees about 2:30 UTC and sets about 11 UTC. Seven antennas have the model of
    the store, and the last one a disc. An antenna that points to the declination
    -23 degrees between 23 and 24 UTC has an elevation of 14 to 23 degrees."""
    messages = []
    monkeypatch.setattr(toolviper.utils.logger, "warning", messages.append)
    store = write_model_store(tmp_path, ["RR", "RL", "LR", "LL"])
    in_range = {**FREQ_PARAMS, "freq_start": 1.0e9, "freq_delta": 0.25e9}
    below = {**FREQ_PARAMS, "freq_start": 0.8e9}
    of_frequency = "Beam model 0 is for 1 to 1.5 GHz and the channels span"
    of_elevation = "Beam model 0 is for elevations of 28.6 to 74.5 deg"
    pointing = np.tile(PC, (1001, 8, 1))
    of_the_store, of_the_disc, at_the_end = (pointing.copy() for _ in range(3))
    of_the_store[:, 0, 1] = of_the_disc[:, 7, 1] = at_the_end[-1, 0, 1] = -0.4
    for start, frequency_params, pointing_ra_dec, expected in [
        ("2019-10-03T23:00:00.000", in_range, None, []),
        ("2019-10-04T02:00:00.000", in_range, None, [of_elevation]),
        (
            "2019-10-04T10:30:00.000",
            in_range,
            None,
            ["below the horizon", of_elevation],
        ),
        (
            "2019-10-03T23:00:00.000",
            FREQ_PARAMS,
            None,
            [of_frequency + " 3 to 3.4 GHz"],
        ),
        ("2019-10-03T23:00:00.000", below, None, [of_frequency + " 0.8 to 1.2 GHz"]),
        ("2019-10-03T23:00:00.000", in_range, of_the_store[:4], [of_elevation]),
        ("2019-10-03T23:00:00.000", in_range, of_the_disc[:4], []),
        ("2019-10-03T23:00:00.000", in_range, at_the_end, [of_elevation]),
    ]:
        messages.clear()
        n_time = 4 if pointing_ra_dec is None else len(pointing_ra_dec)
        run(
            tmp_path,
            time_params={
                "time_start": start,
                "time_delta": 3600.0 / n_time,
                "n_samples": n_time,
            },
            frequency_params=frequency_params,
            pointing_ra_dec=pointing_ra_dec,
            beam_models=[store, airy_disk_model("vla_nvss")],
            beam_model_map=np.array([0] * 7 + [1]),
        )
        assert len(messages) == len(expected), messages
        for message, text in zip(messages, expected, strict=True):
            assert text in message


def test_effects_of_measured_data_do_not_depend_on_the_chunking(tmp_path):
    """Two phase centres, and antennas that move over the first one and stand still at the
    second one. The chunks cut the scan, whose motion comes from the neighbours in time."""
    names = ["aberration", "hanning_smoothing", "integration_time", "beam_motion"]
    phase_centers = np.repeat(np.concatenate([PC, PC + [[2e-3, 5e-3]]]), 3, axis=0)
    pointing = phase_centers[:, None].copy()
    pointing[:3, 0, 0] += [-2e-3, 0.0, 2e-3]
    data = {}
    for case, n_time_chunks, n_frequency_chunks, data_effects in [
        ("whole", 1, 1, names),
        ("cut", 3, 3, names[::-1]),
        ("automatic", None, None, names),
        ("without", 1, 1, None),
    ]:
        result, kwargs = run(
            tmp_path,
            time_params={**TIME_PARAMS, "time_delta": 10.0, "n_samples": 6},
            phase_center_ra_dec=phase_centers,
            pointing_ra_dec=pointing,
            data_effects=data_effects,
            n_time_chunks=n_time_chunks,
            n_frequency_chunks=n_frequency_chunks,
        )
        data[case] = load_processing_set(result["ps_store"])[result["ms_name"]].dataset
    whole = data["whole"]
    for case in ("cut", "automatic"):
        np.testing.assert_allclose(
            data[case].VISIBILITY, whole.VISIBILITY, rtol=0, atol=1e-14
        )
        np.testing.assert_array_equal(data[case].UVW, whole.UVW)
    assert np.abs(data["without"].VISIBILITY - whole.VISIBILITY).max() > 1e-3
    description = (
        "as measured: aberration, hanning_smoothing, integration_time, beam_motion"
    )
    assert description in whole.attrs["data_groups"]["base"]["description"]

    params = resolve_data_effects_params(
        names,
        whole.time.values,
        whole.frequency.values,
        1e7,
        10.0,
        "lsrk",
        kwargs["antenna_xds"].ANTENNA_POSITION.values,
        np.tile(observatory_position("VLA"), (8, 1)),
        pack_beam_models(kwargs["beam_models"], whole.frequency.values),
        phase_centers,
        pointing,
        "icrs",
        normalize_sky_components(
            [{"kind": "point", "flux": [1.0, 0, 0, 1.0], "ra_dec": SRC[0, 0]}]
        ),
    )
    way = np.array([[2e-3 * np.cos(PC[0, 1]), 0.0]] * 3 + [[0.0, 0.0]] * 3)
    np.testing.assert_allclose(params["pointing_motion"], way, rtol=0, atol=3e-6)
    expected, _ = simulate_processing_set_pf(
        whole.time.values,
        whole.frequency.values,
        ["RR", "LL"],
        kwargs["antenna_xds"].ANTENNA_POSITION.values,
        observatory_position("VLA"),
        kwargs["point_source_flux"],
        SRC,
        phase_centers,
        kwargs["beam_models"],
        kwargs["beam_model_map"],
        pointing_ra_dec=pointing,
        azimuth_axis_position=np.tile(observatory_position("VLA"), (8, 1)),
        channel_width=1e7,
        integration_time=10.0,
        data_effects_params=params,
    )
    np.testing.assert_allclose(
        whole.VISIBILITY, expected.VISIBILITY, rtol=0, atol=1e-14
    )


def test_noise_collecting_area_is_the_antenna_dish_diameter(tmp_path):
    """ALMA 7 m and 12 m antennas with the 10.7 m effective diameter beam model: the
    weights follow the radiometer equation with each baseline's physical apertures."""
    alma_all = read_telescope_layout("alma.all")
    dish = alma_all.ANTENNA_DISH_DIAMETER.values
    i7, i12 = np.flatnonzero(dish == 7.0), np.flatnonzero(dish == 12.0)
    ant = alma_all.isel(antenna_name=[i7[0], i12[0], i7[1], i12[1]])
    assert airy_disk_model("alma")["dish_diameter"] == 10.7
    result, kwargs = run(
        tmp_path,
        antenna_xds=ant,
        polarization=["XX", "YY"],
        beam_models=[airy_disk_model("alma")],
        beam_model_map=np.zeros(4, int),
        noise_params={"random_seed": 5},
        n_time_chunks=2,
        n_frequency_chunks=1,
    )
    ms = load_processing_set(result["ps_store"])[result["ms_name"]].dataset
    diameter = ant.ANTENNA_DISH_DIAMETER
    d1 = diameter.sel(antenna_name=ms.baseline_antenna1_name.values).values
    d2 = diameter.sel(antenna_name=ms.baseline_antenna2_name.values).values
    assert {*(d1 * d2)} == {49.0, 84.0, 144.0}
    p = DEFAULT_NOISE_PARAMS
    t_sys = p["t_receiver"] + p["t_atmos"] * (1 - p["spill_efficiency"]) + p["t_cmb"]
    effective_area = p["ant_efficiency"] * np.pi * d1 * d2 / 4
    sigma = (
        np.sqrt(2)
        * 1.380649e-23
        * t_sys
        * 1e26
        / (
            p["corr_efficiency"]
            * p["quantization_efficiency"]
            * effective_area
            * np.sqrt(FREQ_PARAMS["channel_width"] * TIME_PARAMS["time_delta"])
        )
    )
    np.testing.assert_allclose(
        ms.WEIGHT.values,
        np.broadcast_to(1 / sigma[None, :, None, None] ** 2, ms.WEIGHT.shape),
        rtol=1e-12,
    )
    with pytest.raises(ValueError, match="ANTENNA_DISH_DIAMETER"):
        run(
            tmp_path,
            **{**kwargs, "antenna_xds": ant.drop_vars("ANTENNA_DISH_DIAMETER")},
        )


def simulated_noise(tmp_path, name, **overrides):
    """VISIBILITY of a sky without flux, which is the noise alone."""
    result, _ = run(
        tmp_path,
        ps_store=str(tmp_path / f"{name}.ps.zarr"),
        point_source_flux=np.zeros((1, 1, 1, 4)),
        **overrides,
    )
    ms = load_processing_set(result["ps_store"])[result["ms_name"]].dataset
    return ms.VISIBILITY.values


def test_noise_of_autocorrelations_knows_the_correlations(tmp_path):
    """A receiver with itself has real noise of twice the variance (``calculate_noise``)."""
    result, _ = run(
        tmp_path,
        polarization=["YY", "XX", "XY"],
        uvw_params={"auto_correlations": True},
        noise_params={"random_seed": 2},
    )
    ms = load_processing_set(result["ps_store"])["VLA_SBand"].dataset
    is_auto = ms.baseline_antenna1_name.values == ms.baseline_antenna2_name.values
    assert is_auto.sum() == 8
    imaginary = np.abs(ms.VISIBILITY.values.imag[:, is_auto])
    assert imaginary[..., :2].max() < 1e-12 < imaginary[..., 2].min()
    weight = ms.WEIGHT.values / ms.WEIGHT.values[..., 2:]
    np.testing.assert_allclose(weight[:, is_auto, :, :2], 0.5)
    np.testing.assert_allclose(weight[:, ~is_auto, :, :2], 1.0)


def test_noise_does_not_depend_on_the_chunking(tmp_path):
    """One seed gives the same noise for any chunking (which, when not given,
    follows the CPU count)."""
    noise = [
        simulated_noise(
            tmp_path,
            f"chunks_{n_time_chunks}x{n_frequency_chunks}",
            noise_params={"random_seed": 7},
            n_time_chunks=n_time_chunks,
            n_frequency_chunks=n_frequency_chunks,
        )
        for n_time_chunks, n_frequency_chunks in [(1, 1), (4, 1), (2, 3)]
    ]
    assert np.all(noise[0] != 0)
    np.testing.assert_array_equal(noise[1], noise[0])
    np.testing.assert_array_equal(noise[2], noise[0])


def test_noise_of_nearby_seeds_is_independent(tmp_path):
    """With one time per task, seeds 1 and 2 share no noise value (no row of
    one is a shifted row of the other) and no row of one correlates with any
    row of the other."""
    noise = [
        simulated_noise(
            tmp_path,
            f"seed_{seed}",
            noise_params={"random_seed": seed},
            n_time_chunks=4,
            n_frequency_chunks=1,
        )
        for seed in (1, 2)
    ]
    assert not np.isin(noise[1], noise[0]).any()
    rows = [np.concatenate([r.real.ravel(), r.imag.ravel()]) for n in noise for r in n]
    cross = np.corrcoef(rows)[:4, 4:]
    assert np.abs(cross).max() < 4 / np.sqrt(rows[0].size)


def test_automatic_chunking_and_validation_errors(tmp_path):
    result, _ = run(
        tmp_path,
        n_time_chunks=None,
        n_frequency_chunks=None,
        thread_info={"n_threads": 2, "memory_per_thread": 4.0},
    )
    assert len(result["timing_node_tasks"]) >= 1
    with pytest.raises(ValueError):
        run(tmp_path, beam_model_map=np.zeros(3, int))
    for index in (0.9, -1, 1, np.nan):
        with pytest.raises(ValueError, match="must have an index 0 .. 0 of a beam"):
            run(tmp_path, beam_model_map=np.full(8, index))
    with pytest.raises(ValueError):
        run(tmp_path, point_source_flux=np.ones((1, 2, 1, 4)))  # time axis 2 != 1 or 4
    with pytest.raises(ValueError):
        run(tmp_path, polarization=["RR", "XX"])
    for name, shape in [
        ("phase_center_ra_dec", (1, 2)),
        ("pointing_ra_dec", (1, 1, 2)),
        ("point_source_ra_dec", (1, 1, 2)),
    ]:
        with pytest.raises(ValueError, match=f"{name} has values that are not finite"):
            run(tmp_path, **{name: np.full(shape, np.nan)})
        with pytest.raises(ValueError, match=f"{name} has declinations beyond"):
            run(tmp_path, **{name: np.full(shape, 2.0)})
    antenna_xds = read_telescope_layout("vla.d", antenna_selection=list(range(8)))
    antenna_xds.ANTENNA_POSITION[2, 1] = np.nan
    with pytest.raises(ValueError, match="ANTENNA_POSITION has values that are not"):
        run(tmp_path, antenna_xds=antenna_xds)
    with pytest.raises(FileExistsError):
        run(tmp_path, overwrite=False)
    with pytest.raises(AssertionError):  # toolviper schema: unknown implementation
        run(tmp_path, implementation="fortran")


def test_memory_of_a_task_holds_the_blocks_of_the_kernel_and_of_the_sources(tmp_path):
    """16 MiB for the matrices of the antennas, 32 MiB for the pixels of a sky image as
    point sources, which a pointing outside its centre needs, and as much for the sources
    that smoothed channels do not have."""
    assert _KERNEL_BLOCK_BYTES == visibility_kernel_cpp.BLOCK_BYTES == 16 << 20
    image = {
        "sky_model_image": _gridded_sky_model_image(tmp_path),
        "pointing_ra_dec": PC[None] + 1e-5,
    }
    smoothed = {"data_effects": ["hanning_smoothing"]}
    for memory_per_thread, options, enough in [
        (0.015, {}, False),
        (0.03, {}, True),
        (0.045, image, False),
        (0.06, image, True),
        (0.045, smoothed, False),
        (0.06, smoothed, True),
    ]:
        outcome = (
            contextlib.nullcontext()
            if enough
            else pytest.raises(AssertionError, match="Not enough cluster memory")
        )
        with outcome:
            run(
                tmp_path,
                n_time_chunks=None,
                n_frequency_chunks=None,
                thread_info={"n_threads": 1, "memory_per_thread": memory_per_thread},
                **options,
            )


def test_a_task_gets_only_the_fluxes_of_its_times_and_channels(tmp_path, monkeypatch):
    """The graph holds the fluxes once, and the memory of a task includes them."""
    node_task = node_tasks.simulation.simulate_processing_set
    tasks = []

    @functools.wraps(node_task)
    def recorded(**inputs):
        tasks.append(inputs)
        return node_task(**inputs)

    monkeypatch.setattr(node_tasks.simulation, "simulate_processing_set", recorded)
    n_tasks = {}
    for of_time_and_frequency in [(1, 1), (4, 3)]:
        tasks.clear()
        flux = np.ones((1000, *of_time_and_frequency, 4))
        run(
            tmp_path,
            point_source_flux=flux,
            point_source_ra_dec=np.repeat(SRC, 1000, axis=1),
            sky_components=[{"kind": "point", "flux": flux[0], "ra_dec": PC[0]}],
            n_time_chunks=None,
            n_frequency_chunks=None,
            thread_info={
                "n_threads": 1,
                "memory_per_thread": (_KERNEL_BLOCK_BYTES + 5e5) / 1024**3,
            },
        )
        n_tasks[of_time_and_frequency] = len(tasks)
    # 64 bytes for a flux, times 1.5: 12 times and channels of 1000 sources need 1.2 MB
    assert n_tasks[1, 1] == 2 and n_tasks[4, 3] > 2
    assert sum(task["point_source_flux"].nbytes for task in tasks) == flux.nbytes
    of_component = [task["sky_components"][0]["flux"] for task in tasks]
    assert sum(part.nbytes for part in of_component) == flux[0].nbytes


def test_bulk_sources_do_not_depend_on_the_chunking(tmp_path):
    """Each task gets the fluxes and the positions of its own times and channels."""
    rng = np.random.default_rng(5)
    sources = {}
    for kind, shape in [
        ("point", None),
        ("gaussian", [1e-4, 5e-5, 0.3]),
        ("disk", [1e-4, 5e-5, 0.3]),
        ("gaussian_ring", [1e-4, 5e-5, 0.3, 0.3]),
    ]:
        flux = rng.uniform(1.0, 2.0, (1, 4, 3, 1)) * [1.0, 0.0, 0.0, 1.0]
        sources[f"{kind}_source_flux"] = flux
        sources[f"{kind}_source_ra_dec"] = SRC + rng.normal(0.0, 1e-4, (4, 1, 2))
        if shape is not None:
            sources[f"{kind}_source_shape"] = [shape]
    visibility = []
    for n_time_chunks, n_frequency_chunks in [(1, 1), (2, 3)]:
        result, _ = run(
            tmp_path,
            n_time_chunks=n_time_chunks,
            n_frequency_chunks=n_frequency_chunks,
            **sources,
        )
        ms = load_processing_set(result["ps_store"])["VLA_SBand"].dataset
        visibility.append(ms.VISIBILITY.values)
    np.testing.assert_allclose(visibility[1], visibility[0], rtol=1e-12)


def test_spectral_windows_share_a_processing_set(tmp_path):
    c_band = {**FREQ_PARAMS, "freq_start": 5e9, "spectral_window_name": "CBand"}
    run(tmp_path)
    run(tmp_path, frequency_params=c_band, overwrite=False)
    run(tmp_path)  # replaces VLA_SBand and keeps VLA_CBand
    ps = open_processing_set(str(tmp_path / "vla_sim.ps.zarr"))
    assert set(ps.children) == {"VLA_SBand", "VLA_CBand"}
    assert ps["VLA_SBand"].dataset.frequency.values[0] == FREQ_PARAMS["freq_start"]
    assert ps["VLA_CBand"].dataset.frequency.values[0] == c_band["freq_start"]
    assert str(check_datatree(ps)) == "No schema issues found"


def test_disk_sources_through_the_driver_match_the_processing_function(tmp_path):
    """Limb-darkened disks are sliced per chunk and reach the processing function unchanged."""
    from astroviper.processing_functions.simulation import (
        limb_darkened_disk_uv_response,
    )

    arcsec = np.pi / (180 * 3600)
    disk_flux = np.array([[[[2.0, 0, 0, 2.0]]], [[[0.5, 0, 0, 0.5]]]])
    disk_ra_dec = np.concatenate([SRC, SRC + 1e-4], axis=1)  # [1, 2, 2]
    disk_shape = np.array(
        [[300 * arcsec, 200 * arcsec, 0.4], [120 * arcsec, 120 * arcsec, 0.0]]
    )
    limb_darkening = [1.0, -1.0]
    result, kwargs = run(
        tmp_path,
        point_source_flux=np.zeros((1, 1, 1, 4)),
        disk_source_flux=disk_flux,
        disk_source_ra_dec=disk_ra_dec,
        disk_source_shape=disk_shape,
        disk_source_limb_darkening=limb_darkening,
    )
    ms = load_processing_set(result["ps_store"])["VLA_SBand"].dataset
    assert (
        "2 limb-darkened disk source(s)"
        in ms.attrs["data_groups"]["base"]["description"]
    )
    ant = kwargs["antenna_xds"]
    ref, _ = simulate_processing_set_pf(
        ms.time.values, ms.frequency.values, ["RR", "LL"], ant.ANTENNA_POSITION.values,
        observatory_position("VLA"), np.zeros((1, 1, 1, 4)), SRC, PC, [airy_disk_model("vla_nvss")], np.zeros(8, int),
        disk_source_flux=disk_flux, disk_source_ra_dec=disk_ra_dec, disk_source_shape=disk_shape,
        disk_source_limb_darkening=np.array(limb_darkening),
    )  # fmt: skip
    np.testing.assert_allclose(ms.VISIBILITY.values, ref.VISIBILITY.values, atol=1e-12)
    # the disks are resolved: the response departs from unity on the longer baselines
    u = ms.UVW.values[..., 0, None] * ms.frequency.values / 299792458.0
    v = ms.UVW.values[..., 1, None] * ms.frequency.values / 299792458.0
    assert limb_darkened_disk_uv_response(u, v, *disk_shape[0], 1.0).min() < 0.9

    with pytest.raises(ValueError, match="disk_source_shape"):
        run(tmp_path, disk_source_flux=disk_flux, disk_source_ra_dec=disk_ra_dec,
            disk_source_shape=disk_shape[:1])  # fmt: skip
    with pytest.raises(ValueError, match="limb_darkening"):
        run(tmp_path, disk_source_flux=disk_flux, disk_source_ra_dec=disk_ra_dec,
            disk_source_shape=disk_shape, disk_source_limb_darkening=[0.0, -3.0])  # fmt: skip
    with pytest.raises(ValueError, match="given together"):
        run(tmp_path, disk_source_flux=disk_flux)


def test_sky_components_through_the_driver(tmp_path):
    """The unified component list is validated once, sliced per chunk and reaches the kernel intact."""
    from astroviper.processing_functions.simulation import (
        normalize_sky_components,
        sky_components_from_arrays,
    )

    arcsec = np.pi / (180 * 3600)
    n_time, n_frequency = TIME_PARAMS["n_samples"], FREQ_PARAMS["n_channels"]
    # a time- and frequency-dependent point source, a SkyCoord-positioned annulus and
    # an m-ring given through the list; the bulk point-source arrays stay usable alongside
    spectrum = (
        np.ones((n_time, n_frequency, 4)) * np.arange(1, n_time + 1)[:, None, None]
    )
    spectrum[..., 1:3] = 0.0
    components = [
        {"kind": "point", "flux": spectrum, "ra_dec": SRC[0, 0]},
        {"kind": "annulus", "flux": 2.0, "ra_dec": SOURCE, "radius": 200 * arcsec,
         "inner_radius": 120 * arcsec, "inclination": 0.4, "pa": 1.0, "fwhm": 20 * arcsec},
        {"kind": "m_ring", "flux": [1.0, 0.0, 0.0, 0.8], "ra_dec": SRC[0, 0] + 1e-4,
         "radius": 150 * arcsec, "beta": [0.3j], "fwhm": 40 * arcsec},
    ]  # fmt: skip
    result, kwargs = run(
        tmp_path,
        point_source_flux=np.array([0.5, 0, 0, 0.5])[None, None, None, :],
        point_source_ra_dec=SRC + 2e-4,
        sky_components=components,
    )
    ms = load_processing_set(result["ps_store"])["VLA_SBand"].dataset
    description = ms.attrs["data_groups"]["base"]["description"]
    assert "2 point source(s), 1 annulus source(s), 1 m-ring source(s)" in description
    ant = kwargs["antenna_xds"]
    all_components = sky_components_from_arrays(
        "point", kwargs["point_source_flux"], kwargs["point_source_ra_dec"]
    ) + normalize_sky_components(components, n_time, n_frequency, "icrs")
    ref, _ = simulate_processing_set_pf(
        ms.time.values, ms.frequency.values, ["RR", "LL"], ant.ANTENNA_POSITION.values,
        observatory_position("VLA"), None, None, PC, [airy_disk_model("vla_nvss")], np.zeros(8, int),
        sky_components=all_components,
    )  # fmt: skip
    np.testing.assert_allclose(ms.VISIBILITY.values, ref.VISIBILITY.values, atol=1e-12)
    assert np.abs(ms.VISIBILITY.values).max() > 3.0  # the sources are there
    # the chunks saw different times: the point-source spectrum ramps with time
    first = np.abs(ms.VISIBILITY.values[0, :, 0, 0]).mean()
    last = np.abs(ms.VISIBILITY.values[-1, :, 0, 0]).mean()
    assert last > first

    with pytest.raises(ValueError, match="no sources"):
        run(tmp_path, point_source_flux=None, point_source_ra_dec=None)
    with pytest.raises(ValueError, match="unknown sky component kind"):
        run(
            tmp_path,
            sky_components=[{"kind": "blob", "flux": 1.0, "ra_dec": SRC[0, 0]}],
        )
    with pytest.raises(ValueError, match="frequency axis"):
        run(
            tmp_path,
            sky_components=[
                {"kind": "point", "flux": np.ones((5, 4)), "ra_dec": SRC[0, 0]}
            ],
        )


def test_sky_image_output(tmp_path):
    """sky_image_params writes the simulated sky on the imager's grid as Stokes planes in Jy/pixel."""
    from xradio.image import load_image

    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        celestial_coord_to_sin_pixel,
    )

    arcsec = np.pi / (180 * 3600)
    image_size = [96, 96]
    cell_size = [-10 * arcsec, 10 * arcsec]
    second = PC[0]  # at the phase centre, far from the point source
    components = [
        # circular basis [RR, RL, LR, LL]: I = 2, Q = 0.4, U = 0, V = 1
        {"kind": "point", "flux": [3.0, 0.4, 0.4, 1.0], "ra_dec": SRC[0, 0]},
        {"kind": "gaussian", "flux": 2.0, "ra_dec": second, "major": 60 * arcsec,
         "minor": 40 * arcsec, "pa": 0.3},
    ]  # fmt: skip
    store = str(tmp_path / "sky.img.zarr")
    sky_image_params = {
        "image_store": store,
        "image_size": image_size,
        "cell_size": cell_size,
        "polarization_coords": ["I", "Q", "U", "V"],
    }
    result, _ = run(
        tmp_path,
        point_source_flux=None,
        point_source_ra_dec=None,
        sky_components=components,
        sky_image_params=sky_image_params,
    )
    assert result["sky_image_store"] == store
    assert result["timing_distributed_application"]["T_write_sky_image"] >= 0.0
    assert ("write sky image", "T_write_sky_image") in (
        DISTRIBUTED_APPLICATION_TIMING_PHASES[0][2]
    )
    img = load_image(store)
    assert img.SKY.dims == ("time", "frequency", "polarization", "l", "m")
    assert img.SKY.attrs["units"] == "Jy/pixel"
    assert img.SKY.attrs["pixels_hold_integrals"] is True
    assert list(img.polarization.values) == ["I", "Q", "U", "V"]
    assert img.sizes["frequency"] == FREQ_PARAMS["n_channels"]
    assert (img.sizes["l"], img.sizes["m"]) == tuple(image_size)
    assert img.attrs["data_groups"]["base"]["sky"] == "SKY"
    sky = img.SKY.values[0]  # [frequency, polarization, l, m]
    # the point source sits on the pixel the imaging convention predicts, with its Stokes fluxes
    i, j = np.round(
        celestial_coord_to_sin_pixel(PC[0], image_size, cell_size, SRC[0, 0])
    ).astype(int)
    np.testing.assert_allclose(sky[:, :, i, j], [[2.0, 0.4, 0.0, 1.0]] * 3, atol=1e-12)
    # its exact place is listed beside the pixels, and that of the Gaussian is not
    assert pixels_hold_point_sources(img, "base")
    for channel in range(3):
        flux, ra_dec = point_sources_of_channel(img, (0, channel), "base")
        np.testing.assert_array_equal(ra_dec, SRC[0])
        np.testing.assert_allclose(flux, [[2.0, 0.4, 0.0, 1.0]], atol=1e-12)
    # the (unpolarised) Gaussian integrates to its flux in Stokes I only
    rest = sky.copy()
    rest[:, :, i, j] = 0.0
    np.testing.assert_allclose(
        rest.sum(axis=(2, 3)), [[2.0, 0.0, 0.0, 0.0]] * 3, atol=1e-3
    )
    # the store is a readable XRADIO image with the simulated frequency axis
    ms = load_processing_set(result["ps_store"])["VLA_SBand"].dataset
    np.testing.assert_allclose(img.frequency.values, ms.frequency.values)
    with pytest.raises(ValueError, match="polarization_coords"):
        run(
            tmp_path,
            sky_image_params={**sky_image_params, "polarization_coords": ["XX"]},
        )
    with pytest.raises(ValueError, match="unknown keys"):
        run(tmp_path, sky_image_params={**sky_image_params, "cellsize": 1.0})
    with pytest.raises(ValueError, match="time_index"):
        run(tmp_path, sky_image_params={**sky_image_params, "time_index": 99})


def test_a_written_sky_image_simulates_the_same_point_sources(tmp_path):
    """Between its pixels, two of them in the same one, in the frame of the simulation."""
    cell = np.pi / (180 * 360)
    offsets = np.array([[3.5, -2.5], [-7.2, 4.4], [-6.8, 4.3]])
    spectra = np.random.default_rng(7).normal(size=(3, 3, 4))
    spectra[..., 2] = spectra[..., 1]
    components = [
        {"kind": "point", "flux": flux, "ra_dec": inverse_sin_project(PC[0], offset)}
        for flux, offset in zip(spectra, offsets * cell, strict=True)
    ]
    nothing = {"point_source_flux": None, "point_source_ra_dec": None}
    options = {"polarization": ["RR", "RL", "LR", "LL"], "direction_frame": "fk5"}
    store = str(tmp_path / "sky.img.zarr")
    sky_image_params = {
        "image_store": store,
        "image_size": [32, 24],
        "cell_size": [-cell, cell],
    }
    result, _ = run(
        tmp_path,
        **nothing,
        **options,
        sky_components=components,
        sky_image_params=sky_image_params,
    )
    visibilities = load_processing_set(result["ps_store"])["VLA_SBand"].VISIBILITY
    expected = visibilities.values
    result, _ = run(tmp_path, **nothing, **options, sky_model_image=store)
    visibilities = load_processing_set(result["ps_store"])["VLA_SBand"].VISIBILITY
    np.testing.assert_allclose(visibilities.values, expected, rtol=0, atol=1e-10)
    assert np.abs(expected).max() > 1.0


def test_sky_image_and_report_of_a_moving_source(tmp_path, report_figures):
    """Both show the time of ``time_index``, about a centre beside the phase centre."""
    from xradio.image import load_image

    centre, cell = PC[0] + [0.01, -0.004], 1e-5
    pixels = np.array([[5, 5], [20, 9], [7, 15], [10, 3]])  # of the four times
    stokes_i = 1.0 + np.arange(4)[:, None] + 10 * np.arange(3)  # [time, channel]
    moving = {
        "kind": "point",
        "flux": stokes_i[..., None] * [1.0, 0.0, 0.0, 1.0],
        "ra_dec": inverse_sin_project(centre, (pixels - [16, 12]) * [-cell, cell]),
    }
    outside_of_the_image = {"kind": "point", "flux": 3.0, "ra_dec": PC[0]}
    result, _ = run(
        tmp_path,
        point_source_flux=None,
        point_source_ra_dec=None,
        sky_components=[moving, outside_of_the_image],
        sky_image_params={
            "image_store": str(tmp_path / "sky.img.zarr"),
            "image_size": [32, 24],
            "cell_size": [-cell, cell],
            "phase_direction": centre,
            "time_index": 1,
        },
        report="html",
    )
    truth = np.zeros((3, 32, 24))
    truth[:, 20, 9] = [2.0, 12.0, 22.0]
    sky = load_image(result["sky_image_store"]).SKY
    np.testing.assert_allclose(sky.values[0, :, 0], truth, atol=1e-12)
    text = _report_text(result["report"])
    assert '<td class="number">12</td>' in text and "<td>(20, 9)</td>" in text
    time = "2019-10-03T19:45:00.000 UTC"
    assert f"The sky components at channel 1 at {time}" in text
    for name in ("sky_components", "flux_of_the_sky_components"):
        assert f"at {time}" in report_figures[name][1]
    assert "The image holds 12 Jy of the 15 Jy" in text


def test_sky_image_store_is_the_store_written(tmp_path):
    """A ``.zarr`` sky image name is written as given by earlier XRADIO versions
    and as ``.img.zarr`` by later ones; ``sky_image_store`` names that store."""
    from xradio.image import load_image

    arcsec = np.pi / (180 * 3600)
    result, _ = run(
        tmp_path,
        sky_image_params={
            "image_store": str(tmp_path / "sky.zarr"),
            "image_size": [16, 16],
            # 640 arcsec field: holds the point source ~250 arcsec off centre
            "cell_size": [-40 * arcsec, 40 * arcsec],
        },
    )
    assert result["sky_image_store"] in (
        str(tmp_path / "sky.zarr"),
        str(tmp_path / "sky.img.zarr"),
    )
    img = load_image(result["sky_image_store"])
    assert list(img.polarization.values) == ["I", "V"]
    # RR = LL = 1 Jy: Stokes I = 1 Jy and V = 0 in every channel
    np.testing.assert_allclose(img.SKY.values.sum(axis=(3, 4)), [[[1.0, 0.0]] * 3])


def test_sky_model_image_through_the_driver(tmp_path):
    """A sky image, a Zarr store or a FITS file, simulates through the node tasks
    as a point source at its one non-zero pixel."""
    from xradio.image import make_empty_sky_image, write_image

    arcsec = np.pi / (180 * 3600)
    image = make_empty_sky_image(
        phase_center=PC[0],
        image_size=[64, 64],
        cell_size=[-10 * arcsec, 10 * arcsec],
        frequency_coords=[3.2e9],
        pol_coords=["I"],
        time_coords=[0],
        direction_reference="icrs",
    )
    sky = np.zeros((1, 1, 1, 64, 64))
    sky[0, 0, 0, 40, 20] = 2.0
    image["SKY"] = (("time", "frequency", "polarization", "l", "m"), sky)
    image.attrs["data_groups"] = {"base": {"sky": "SKY"}}
    store = str(tmp_path / "model.img.zarr")
    write_image(image, store, out_format="zarr", overwrite=True)
    lm = np.array([[image.l.values[40], image.m.values[20]]])
    point, _ = run(
        tmp_path,
        point_source_flux=np.array([2.0, 0, 0, 2.0])[None, None, None, :],
        point_source_ra_dec=inverse_sin_project(PC[0], lm)[None],
        noise_params=None,
    )
    pixel, _ = run(
        tmp_path,
        ps_store=str(tmp_path / "model.ps.zarr"),
        point_source_flux=None,
        point_source_ra_dec=None,
        sky_model_image=store,
        noise_params=None,
    )
    point_ms = load_processing_set(point["ps_store"])["VLA_SBand"].dataset
    pixel_ms = load_processing_set(pixel["ps_store"])["VLA_SBand"].dataset
    np.testing.assert_allclose(
        pixel_ms.VISIBILITY.values, point_ms.VISIBILITY.values, rtol=0, atol=1e-9
    )
    write_image(image, str(tmp_path / "sky.fits"), out_format="fits")
    fits, _ = run(
        tmp_path,
        point_source_flux=None,
        point_source_ra_dec=None,
        sky_model_image=str(tmp_path / "sky.fits"),
        noise_params=None,
    )
    fits_ms = load_processing_set(fits["ps_store"])["VLA_SBand"].dataset
    np.testing.assert_allclose(
        fits_ms.VISIBILITY.values, point_ms.VISIBILITY.values, rtol=0, atol=1e-9
    )
    assert pixel_ms.attrs["data_groups"]["base"]["description"].startswith(
        "Simulated visibilities of a sky image with"
    )
    with pytest.raises(ValueError, match="no w term"):
        run(
            tmp_path,
            sky_model_image=store,
            sky_model_image_predict={"predict": "gridded"},
        )


def test_unusable_input_leaves_the_old_output(tmp_path, monkeypatch):
    from xradio.image import load_image, write_image

    result, _ = run(tmp_path)
    before = load_processing_set(result["ps_store"])["VLA_SBand"].VISIBILITY.values
    image = load_image(_gridded_sky_model_image(tmp_path))
    of_the_sphere = image.assign(SKY=image.SKY + 1.0).assign_coords(
        l=image.l * 600.0, m=image.m * 600.0
    )
    blank = image.copy(deep=True)
    blank["SKY"][..., 3, 5] = np.nan
    # Only samples of the last time, which the driver has in a block of its own, are
    # beyond the uv grid.
    coarse = image.assign_coords(l=image.l * 5.0, m=image.m * 5.0)
    application = distributed_applications.simulation.simulate_processing_set
    monkeypatch.setattr(sys.modules[application.__module__], "_UVW_BLOCK_ROWS", 1)

    def gridded(**options):
        return {
            "sky_model_image_predict": {"predict": "gridded", **options},
            "uvw_params": {"w_term": False},
        }

    # Here every sample is on the uv grid with the default kernel, but not with this one.
    less_coarse = image.assign_coords(l=image.l * 4.0, m=image.m * 4.0)
    wide_kernel = gridded(gridding_kernel_params={"support": 21})
    casa_kernel = {"type": "prolate_spheroidal_casa"}
    monkeypatch.setenv("HOME", str(tmp_path))
    replaced = {"image_store": "~/same.ZARR", "image_size": [8, 8]}
    replaced["cell_size"] = [-1e-5, 1e-5]
    for name, unusable, kwargs, match in [
        ("blank", blank, {}, "not finite"),
        ("sphere", of_the_sphere, {}, "outside the sky"),
        ("coarse", coarse, gridded(), "beyond the uv grid"),
        ("kernel", less_coarse, wide_kernel, "beyond the uv grid"),
        ("padding", image, gridded(fft_padding=1.0), "requires fft_padding >= 1.05"),
        (
            "casa padding",
            image,
            gridded(fft_padding=0.9, gridding_kernel_params=casa_kernel),
            "requires fft_padding >= 1.05",
        ),
        ("noise", image, {"noise_params": {"mode": "simplenoise"}}, "tsys-manual"),
        ("w term", image, {"uvw_params": {"wterm": False}}, "unknown keys"),
        ("no w term", image, {"uvw_params": {"w_term": "no"}}, "must be a bool"),
        ("same", image, {"sky_image_params": replaced}, "would replace"),
    ]:
        store = str(tmp_path / f"{name}.img.zarr")
        write_image(unusable, store, out_format="zarr", overwrite=True)
        with pytest.raises((TypeError, ValueError), match=match):
            run(tmp_path, sky_model_image=store, **kwargs)
        load_image(store)
    after = load_processing_set(result["ps_store"])["VLA_SBand"].VISIBILITY.values
    np.testing.assert_array_equal(after, before)


def test_a_refused_call_writes_nothing(tmp_path):
    ant = read_telescope_layout("vla.d", antenna_selection=list(range(8)))
    no_dish = ant.assign(ANTENNA_DISH_DIAMETER=0.0 * ant.ANTENNA_DISH_DIAMETER)
    image = {"image_size": [8, 6], "cell_size": [-1e-5, 1e-5]}
    new_ps, new_image = tmp_path / "vla_sim.ps.zarr", tmp_path / "sky.img.zarr"
    old_ps, old_ms_v2 = tmp_path / "old.ps.zarr", tmp_path / "old.ms"
    (old_ps / "VLA_SBand").mkdir(parents=True)
    old_ms_v2.mkdir()
    before = set(tmp_path.rglob("*"))
    for kwargs, error, match in [
        ({"antenna_xds": no_dish}, ValueError, "dish_diameter"),
        ({"frequency_params": {**FREQ_PARAMS, "channel_width": np.nan}}, ValueError,
         "channel_width"),
        ({"time_params": {**TIME_PARAMS, "time_delta": 0.0}}, ValueError,
         "integration_time"),
        ({"noise_params": {"spill_efficiency": 85.0}}, ValueError, "above 1: 85.0"),
        ({"polarization": ["RR", "LL", "RR"]}, ValueError, "more than once"),
        ({"ps_store": str(old_ps)}, FileExistsError, "VLA_SBand exists"),
        ({"ms_v2_path": str(old_ms_v2)}, FileExistsError, "old.ms exists"),
        ({"sky_image_params": {"image_store": str(new_ps / "sky.img.zarr"), **image},
          "overwrite": True}, ValueError, "inside the processing set"),
        ({"ms_v2_path": str(new_ps), "overwrite": True}, ValueError, "another output"),
        ({"ms_v2_path": str(new_image), "overwrite": True}, ValueError, "another output"),
        ({"data_effects": ["aberation"]}, ValueError, "aberation"),
        ({"data_effects": ["hanning_smoothing", "channel_width"]}, ValueError, "not both"),
        ({"data_effects": ["channel_width"], "uvw_params": {"w_term": False}}, ValueError,
         "w_term"),
        ({"data_effects": ["integration_time"], "time_params": {**TIME_PARAMS,
         "time_delta": 0.0}, "noise_params": None}, ValueError, "above 0, got 0.0"),
        ({"data_effects": ["aberration"], "frequency_params": {**FREQ_PARAMS, "observer":
         "GALACTO"}}, ValueError, "GALACTO"),
        ({"data_effects": ["beam_motion"]}, ValueError, "pointing_ra_dec"),
        ({"data_effects": ["beam_motion"], "pointing_ra_dec": PC[None]}, ValueError,
         "at each time"),
        ({"data_effects": ["beam_motion"], "pointing_ra_dec": PC[None],
          "time_params": {**TIME_PARAMS, "n_samples": 1}}, ValueError, "without a gap"),
    ]:  # fmt: skip
        with pytest.raises(error, match=match):
            run(
                tmp_path,
                **{
                    "noise_params": {},
                    "sky_image_params": {
                        "image_store": str(new_image),
                        **image,
                    },
                    "overwrite": False,
                    **kwargs,
                },
            )
        assert set(tmp_path.rglob("*")) == before


def _report_text(path):
    with open(path, encoding="utf-8") as file:
        return file.read()


def test_html_report_of_a_monitored_single_task_run(tmp_path, report_figures):
    """One map task (no reduce node): the timing frame is still a frame, with
    the monitor's series and the identity of the task; the HTML report has
    every section."""
    pytest.importorskip("psutil")
    arcsec = np.pi / (180 * 3600)
    result, _ = run(
        tmp_path,
        point_source_flux=None,
        point_source_ra_dec=None,
        sky_components=[
            {"kind": "point", "flux": 1.0, "ra_dec": SRC[0, 0]},
            {
                "kind": "gaussian",
                "stokes": [0.8, 0.0, 0.0, 0.2],
                "ra_dec": PC[0],
                "major": 60 * arcsec,
                "minor": 40 * arcsec,
                "pa": 0.3,
            },
        ],  # fmt: skip
        noise_params={"random_seed": 3},
        n_time_chunks=1,
        n_frequency_chunks=1,
        monitor_resources_seconds=0.02,
        report="html",
    )
    timing = result["timing_node_tasks"]
    assert isinstance(timing, pd.DataFrame) and len(timing) == 1
    for column in ("cpu_percent", "memory_rss_bytes", "start_unixtime", "hostname"):
        assert column in timing, column
    driver = result["timing_distributed_application"]
    check_compute_resources(result["compute_resources"])
    assert result["compute_resources"]["n_worker_slots"] >= 1
    assert (
        driver["application_start_unixtime"]
        <= driver["compute_start_unixtime"]
        <= driver["compute_end_unixtime"]
        <= driver["application_end_unixtime"]
    )
    assert result["report"] == str(tmp_path / "vla_sim.ps_report.html")
    text = _report_text(result["report"])
    for heading in (
        "Processing",
        "Task stream",
        "Task times",
        "Resources",
        "The numbers",
        "Observation",
        "Antennas",
        "uv coverage",
        "Noise",
        "Point spread function",
        "Sky components",
        "Run",
        "Parameters",
        "Kernels",
        "This report",
    ):
        assert f">{heading}</h" in text, heading
    assert "<h1>Simulated observation with VLA, " in text
    assert (
        "simulate_processing_set. Processing set vla_sim.ps.zarr, report made " in text
    )
    assert re.search("<th[^>]*>noise_params</th>", text) and "w term</th>" in text
    assert "in the simulated phases (uvw_params w_term True)" in text
    assert "The reference implementation of every kernel ran." in text
    for row in (
        "w, centre frequency",
        "elevation of the phase centre",
        "hour angle of the phase centre",
        "shortest projected baseline",
    ):
        assert re.search(f"<th[^>]*>{row}</th>", text), row
    assert "(icrs)" in text and "wavelengths, RMS" in text
    assert "The beam spans" in text
    assert "The sky components at channel 1" in text and "<td>gaussian</td>" in text
    # what the run returned and wrote
    for heading in ("Output", "Processing set"):
        assert f">{heading}</h" in text, heading
    assert "has 1 Measurement Set; this run wrote VLA_SBand." in text
    assert "The Measurement Set conforms to its XRADIO schema" in text
    assert "The node task timing frame" in text
    assert "observation_info" in text and "ANTENNA_POSITION" in text
    assert "The output section could not be made" not in text
    assert "shortest baseline" in text and "longest baseline" in text
    # One task has no distribution of its time; the counters of the I/O exist on Linux
    # only.
    io = "read_chars" in timing and bool(timing["read_chars"].notna().any())
    assert list(report_figures) == [
        "task_stream",
        "task_steps",
        *(
            f"{name}_{quantity}"
            for name in ("all_tasks", "worker_slots", "single_tasks")
            for quantity in ("cpu", "memory", "io")[: 2 + io]
        ),
        "antennas",
        "uv_coverage",
        "noise_of_the_channels",
        "point_spread_function",
        "sky_components",
        "sky_components_region",
        "flux_of_the_sky_components",
    ]
    assert text.count("data:image/png;base64,") == len(report_figures)
    assert report_figures["sky_components"][2] == (
        "Circles: point sources, each of which fills one pixel."
    )
    title, _, explanation, *_ = report_figures["sky_components_region"]
    assert title == "The sky that was simulated: the region with the sources"
    assert explanation == "A point source fills one pixel."
    assert (
        tmp_path / "vla_sim.ps_report_files" / "point_spread_function.img.zarr"
    ).exists()


def test_pdf_and_notebook_reports(tmp_path, monkeypatch):
    """Without noise the report says so; with sky_image_params it draws the
    sky image of the simulation; "notebook" displays the report."""
    import IPython.display

    arcsec = np.pi / (180 * 3600)
    sky_image_params = {
        "image_store": str(tmp_path / "sky.img.zarr"),
        "image_size": [64, 64],
        "cell_size": [-10 * arcsec, 10 * arcsec],
    }
    result, _ = run(tmp_path, sky_image_params=sky_image_params, report="pdf")
    assert result["report"] == str(tmp_path / "vla_sim.ps_report.pdf")
    with open(result["report"], "rb") as file:
        assert file.read(4) == b"%PDF"

    shown = []
    monkeypatch.setattr(IPython.display, "display", shown.append)
    result, _ = run(tmp_path, sky_image_params=sky_image_params, report="notebook")
    assert result["report"] is None
    (html,) = (shown[0].data,)
    assert "No noise was simulated" in html
    assert "the sky image of the simulation" in html
    assert "CPU, memory and I/O were not recorded" in html


def test_report_of_a_spectral_window_added_to_a_processing_set(tmp_path):
    """The report is of the MSv4 written, not the first of the processing set."""
    c_band = {**FREQ_PARAMS, "freq_start": 5e9, "spectral_window_name": "CBand"}
    run(tmp_path, frequency_params=c_band)
    result, _ = run(tmp_path, report="html")
    text = _report_text(result["report"])
    observation = re.split("<h3[^>]*>Observation</h3>", text)[1].split("<h3")[0]
    assert "VLA_SBand" in observation and "VLA_CBand" not in observation
    # the summary of the processing set lists both
    assert "has 2 Measurement Sets; this run wrote VLA_SBand." in text


def test_report_of_an_array_with_two_dish_diameters(tmp_path):
    """No single primary beam describes the array, and the report needs none."""
    layout = read_telescope_layout("alma.all")
    dish = layout.ANTENNA_DISH_DIAMETER.values
    antennas = np.r_[np.flatnonzero(dish == 7.0)[:3], np.flatnonzero(dish == 12.0)[:3]]
    result, _ = run(
        tmp_path,
        antenna_xds=layout.isel(antenna_name=antennas),
        polarization=["XX", "YY"],
        beam_models=[airy_disk_model("aca"), airy_disk_model("alma")],
        beam_model_map=np.array([0, 0, 0, 1, 1, 1]),
        report="html",
    )
    text = _report_text(result["report"])
    assert ">Point spread function</h" in text
    assert "could not be made" not in text


def test_unknown_report_format_is_refused(tmp_path):
    with pytest.raises(AssertionError):  # the param.json schema
        run(tmp_path, report="docx")
    assert not (tmp_path / "vla_sim.ps.zarr").exists()


def test_io_engines_write_the_same_visibilities(tmp_path):
    """The chunk and xradio I/O engines write the same MSv4 (point source,
    sky image and noise), the chunk engine reading the sky image by offset."""
    from xradio.image import make_empty_sky_image, write_image

    arcsec = np.pi / (180 * 3600)
    image = make_empty_sky_image(
        phase_center=PC[0],
        image_size=[32, 32],
        cell_size=[-10 * arcsec, 10 * arcsec],
        frequency_coords=[3.2e9],
        pol_coords=["I"],
        time_coords=[0],
        direction_reference="icrs",
    )
    sky = np.zeros((1, 1, 1, 32, 32))
    sky[0, 0, 0, 20, 10] = 0.5
    image["SKY"] = (("time", "frequency", "polarization", "l", "m"), sky)
    store = str(tmp_path / "model.img.zarr")
    write_image(image, store, out_format="zarr", overwrite=True)
    loaded = {}
    for io_engine in ("chunk", "xradio"):
        result, _ = run(
            tmp_path,
            ps_store=str(tmp_path / f"{io_engine}.ps.zarr"),
            sky_model_image=store,
            noise_params={"random_seed": 3},
            io_engine=io_engine,
        )
        loaded[io_engine] = load_processing_set(result["ps_store"])["VLA_SBand"].dataset
    for name in ("VISIBILITY", "UVW", "WEIGHT", "FLAG"):
        np.testing.assert_array_equal(
            loaded["chunk"][name].values, loaded["xradio"][name].values, err_msg=name
        )


def _gridded_sky_model_image(tmp_path):
    from xradio.image import make_empty_sky_image, write_image

    arcsec = np.pi / (180 * 3600)
    image = make_empty_sky_image(
        phase_center=PC[0],
        image_size=[64, 64],
        cell_size=[-10 * arcsec, 10 * arcsec],
        frequency_coords=[3.2e9],
        pol_coords=["I"],
        time_coords=[0],
        direction_reference="icrs",
    )
    sky = np.zeros((1, 1, 1, 64, 64))
    sky[0, 0, 0, 40, 20] = 2.0
    image["SKY"] = (("time", "frequency", "polarization", "l", "m"), sky)
    store = str(tmp_path / "model.img.zarr")
    write_image(image, store, out_format="zarr", overwrite=True)
    return store


@pytest.mark.parametrize("predict", ["dft", "gridded"])
def test_autocorrelations_of_one_antenna_see_the_sky_image(tmp_path, predict):
    kwargs = {
        "antenna_xds": read_telescope_layout("vla.d", antenna_selection=[3]),
        "beam_model_map": [0],
        "beam_models": [{"func": "airy", "dish_diameter": 0.1, "max_rad_1GHz": None}],
        "point_source_flux": None,
        "point_source_ra_dec": None,
        "sky_model_image": _gridded_sky_model_image(tmp_path),
        "sky_model_image_predict": {"predict": predict},
        "noise_params": None,
    }
    result, _ = run(
        tmp_path, uvw_params={"w_term": False, "auto_correlations": True}, **kwargs
    )
    with pytest.raises(ValueError, match="One antenna has no baseline"):
        run(tmp_path, uvw_params={"w_term": False}, **kwargs)
    vis = load_processing_set(result["ps_store"])["VLA_SBand"].VISIBILITY.values
    np.testing.assert_allclose(vis, 2.0, atol=1e-4)


@pytest.mark.parametrize("fft_backend", ["numpy", "scipy", "pyfftw"])
def test_the_fft_backend_reaches_the_gridded_prediction_and_the_report(
    tmp_path, fft_backend, monkeypatch
):
    """With a sky model image predicted by gridding and an HTML report, every
    transform of the FFT module, the prediction's and those of the report's
    point spread function, runs in the library of the simulator's fft_backend."""
    from astroviper.processing_functions import fft

    seen = []
    for name in ("fft2", "ifft2"):
        real = getattr(fft, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            seen.append((_name, kwargs["fft_backend"]))
            return _real(*args, **kwargs)

        monkeypatch.setattr(fft, name, spy)
    result, _ = run(
        tmp_path,
        point_source_flux=None,
        point_source_ra_dec=None,
        sky_model_image=_gridded_sky_model_image(tmp_path),
        sky_model_image_predict={"predict": "gridded"},
        uvw_params={"w_term": False},
        noise_params=None,
        report="html",
        fft_backend=fft_backend,
    )
    assert result["report"]
    assert {name for name, _ in seen} == {"fft2", "ifft2"}
    assert {value for _, value in seen} == {fft_backend}


@pytest.mark.parametrize("fft_backend", ["SciPy", "fftw", "NumPy"])
def test_unknown_fft_backend_is_refused(tmp_path, fft_backend):
    with pytest.raises(AssertionError, match="fft_backend"):  # the param.json schema
        run(tmp_path, fft_backend=fft_backend)
    assert not (tmp_path / "vla_sim.ps.zarr").exists()


def test_report_parts_of_the_observation():
    """The channels text, the text of a beam model, the w term and the
    truncation note of the point spread function of the simulation report."""
    from astroviper.distributed_applications.simulation.simulate_processing_set_report import (
        _add_psf_uv_grid_coverage,
        _beam_model_text,
        _channels_text,
    )

    assert _channels_text([8e9], 5e7) == "1 of 50 MHz at 8 GHz"
    assert _channels_text([8e9, 8.05e9], 5e7) == "2 of 50 MHz, 8 to 8.05 GHz"
    assert _beam_model_text("evla.arm.zarr/ray_traced") == "evla.arm.zarr/ray_traced"
    assert "'func': 'airy'" in _beam_model_text(airy_disk_model("vla_nvss"))
    model = as_dataset(aperture_model(1), ["RR", "RL", "LR", "LL"])
    model.attrs["telescope_name"] = "EVLA"
    assert _beam_model_text(model) == "zernike_polynomial_coefficients model of EVLA"

    class Document:
        def __init__(self):
            self.notes = []

        def note(self, text):
            self.notes.append(text)

    arcsec = np.pi / (180 * 3600)
    rng = np.random.default_rng(1)
    observation = {
        "uvw": rng.uniform(-3e3, 3e3, size=(1000, 3)),
        "frequency": np.array([3e9]),
        "time_stride": 2,
    }
    document = Document()
    _add_psf_uv_grid_coverage(
        document, observation, [64, 64], [-2 * arcsec, 2 * arcsec]
    )
    assert document.notes == []  # at most 30 of 45.8 kilo wavelengths: on the grid
    document = Document()
    _add_psf_uv_grid_coverage(
        document, observation, [64, 64], [-20 * arcsec, 20 * arcsec]
    )
    (note,) = document.notes
    assert note.startswith("This point spread function is truncated: ")
    assert "of every 2nd time" in note and "keeps them all" in note


@pytest.mark.parametrize("name", ["model.img", "model.zarr", "model.fits"])
def test_an_image_next_to_the_sky_model_image(tmp_path, name):
    """The image store "model" becomes "model.img.zarr", which is none of these."""
    from astroviper.distributed_applications.simulation import (
        simulate_processing_set as application,
    )

    module = sys.modules[application.__module__]
    (tmp_path / name).touch()
    (tmp_path / "model.img.zarr").mkdir()
    ps_store = str(tmp_path / "model.ps.zarr")
    for image_store in ("model", "model.img.zarr"):
        module._check_image_store(
            str(tmp_path / image_store), ps_store, str(tmp_path / name)
        )
    with pytest.raises(ValueError, match="would replace"):
        module._check_image_store(
            str(tmp_path / "model"), ps_store, str(tmp_path / "." / "model.img.zarr")
        )


def test_report_of_a_sky_model_image_run(tmp_path, report_figures):
    """A sky_model_image run: the report shows the image, its nonzero pixels,
    its total flux and zooms on its emission."""
    arcsec = np.pi / (180 * 3600)
    sky_image_params = {
        "image_store": str(tmp_path / "sky.img.zarr"),
        "image_size": [64, 64],
        "cell_size": [-10 * arcsec, 10 * arcsec],
    }
    run(tmp_path, sky_image_params=sky_image_params)  # the sky image to predict
    result, _ = run(
        tmp_path,
        point_source_flux=None,
        point_source_ra_dec=None,
        sky_model_image=sky_image_params["image_store"],
        report="html",
    )
    text = _report_text(result["report"])
    assert ">Sky model image</h3>" in text
    assert "1 nonzero pixel;" in text and "totals 1 " in text
    assert list(report_figures)[-2:] == ["sky_model_image", "sky_model_regions"]
    assert "The sky model image could not be shown" not in text
