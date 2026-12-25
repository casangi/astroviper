"""Cube and MFS publish gridder normalizations in the image's Stokes basis.

The gridder works in the input correlation basis. MFS keeps its visibility
and UV-sampling grids internal. Each case simulates one polarized point
source with 8 VLA antennas, 4 times, 2 channels and no noise.
"""

import importlib

import dask
import numpy as np
import pytest
import xarray as xr
from xradio.image import check_image, load_image
from xradio.measurement_set import open_processing_set

import astroviper.distributed_applications as distributed_applications
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
    select_transform_matrix,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from astroviper.utils.polarization_labels import polarization_basis

PHASE_CENTER = np.array([5.233686, 0.710940])
STOKES = (1.0, 0.2, 0.1, 0.05)  # I, Q, U, V (Jy)
CASES = [
    ("linear", ["XX", "YY"], ["I", "Q"]),
    ("circular", ["RR", "RL", "LR", "LL"], ["I", "Q", "U", "V"]),
]
NOT_DECONVOLVED = {
    "max_iter": 0,
    "max_cycles": 0,
    "threshold": 0.0,
    "gain": 0.1,
    "psf_sidelobe_factor": 1.5,
    "max_iter_per_cycle": -1,
    "min_psf_fraction": 0.05,
    "max_psf_fraction": 0.8,
}
#: The grid role and normalization role of each image that uv_to_image makes.
ROLES = {
    "sky": ("visibility", "visibility_normalization"),
    "point_spread_function": ("uv_sampling", "uv_sampling_normalization"),
}


def _simulate_point_source(path, basis, correlations, frame="icrs"):
    i, q, u, v = STOKES
    flux = {
        "linear": [i + q, u + 1j * v, u - 1j * v, i - q],
        "circular": [i + v, q + 1j * u, q - 1j * u, i - v],
    }
    antenna_xds = read_telescope_layout(
        "vla.d",
        antenna_selection=list(range(8)),
        polarization_type=polarization_basis(correlations),
    )
    return distributed_applications.simulation.simulate_processing_set(
        ps_store=str(path),
        antenna_xds=antenna_xds,
        time_params={
            "time_start": "2019-10-03T19:00:00.000",
            "time_delta": 1800.0,
            "n_samples": 4,
        },
        frequency_params={
            "freq_start": 3e9,
            "freq_delta": 0.4e9,
            "n_channels": 2,
            "channel_width": 1e7,
        },
        polarization=correlations,
        point_source_flux=np.array(flux[basis])[None, None, None, :],
        point_source_ra_dec=PHASE_CENTER[None, None, :],
        phase_center_ra_dec=PHASE_CENTER[None, :],
        direction_frame=frame,
        beam_models=[airy_disk_model("vla_nvss")],
        beam_model_map=np.zeros(antenna_xds.sizes["antenna_name"], int),
        n_time_chunks=1,
        n_frequency_chunks=1,
        overwrite=True,
    )["ps_store"]


@pytest.fixture(scope="module")
def processing_sets(tmp_path_factory):
    """One processing set per case, in its correlations."""
    return {
        basis: _simulate_point_source(
            tmp_path_factory.mktemp(basis) / "point.ps.zarr", basis, correlations
        )
        for basis, correlations, _ in CASES
    }


@pytest.fixture
def made(monkeypatch):
    """The uv grids and normalizations of the anti-alias gridder, in the
    correlation basis, as uv_to_image reads them: ``{(name, frequency): values}``
    (frequency ``None`` for a continuum image)."""
    gridder_class = GRIDDERS["anti_alias"]
    arrays = {}

    class Spy(gridder_class):
        @staticmethod
        def uv_to_image(img_xds, **kwargs):
            (role,) = kwargs["image_data_group_out_modified"]
            group = img_xds.attrs["data_groups"][kwargs["image_data_group_in_name"]]
            frequency = (
                float(img_xds.frequency.values[0])
                if "frequency" in img_xds[group[ROLES[role][1]]].dims
                else None
            )
            for grid_role in ROLES[role]:
                arrays[group[grid_role], frequency] = img_xds[
                    group[grid_role]
                ].values.copy()
            return gridder_class.uv_to_image(img_xds, **kwargs)

    monkeypatch.setitem(GRIDDERS, "anti_alias", Spy)
    return arrays


def _image_params(ps_store, stokes, **extra):
    return {
        "image_size": [32, 32],
        "cell_size": np.array([-8.0, 8.0]) * np.pi / (180 * 3600),
        "phase_direction": PHASE_CENTER,
        "frequency_coords": open_processing_set(ps_store).xr_ps.get_freq_axis().values,
        "polarization_coords": stokes,
        "time_coords": [0],
        "fft_padding": 1.2,
        **extra,
    }


@pytest.fixture(scope="module", params=["icrs", "fk5"])
def framed_processing_set(request, tmp_path_factory):
    frame = request.param
    path = tmp_path_factory.mktemp(frame) / "point.ps.zarr"
    return _simulate_point_source(path, "linear", ["XX", "YY"], frame), frame


@pytest.mark.parametrize("mode", ["cube", "mfs", "mvc"])
def test_phase_direction_frame_round_trip(
    tmp_path, framed_processing_set, mode, monkeypatch
):
    """Bare centre values inherit the observed frame in both chunk and saved images."""
    store, frame = framed_processing_set
    field = open_processing_set(store).xr_ps.get_combined_field_and_source_xds()
    direction = field.FIELD_PHASE_CENTER_DIRECTION.isel(field_name=0)
    assert direction.attrs["frame"] == frame
    requested_center = direction.values + np.array([1e-6, 0.0])
    params = _image_params(store, ["I", "Q"], phase_direction=requested_center)
    imaging = distributed_applications.imaging
    driver = imaging.image_cube_single_field
    task_name = "image_cube_single_field"
    options = {}
    if mode != "cube":
        driver = imaging.image_continuum_single_field
        task_name = "image_continuum_single_field"
        params.update(n_taylor_terms=1, reference_frequency=3.2e9)
        options["continuum_mode"] = mode

    node = importlib.import_module(f"astroviper.node_tasks.imaging.{task_name}")
    make_image = node.make_task_image
    chunk_frames = []

    def capture_chunk(*args, **kwargs):
        image = make_image(*args, **kwargs)
        chunk_frames.append(
            image.attrs["coordinate_system_info"]["reference_direction"]["attrs"][
                "frame"
            ]
        )
        return image

    monkeypatch.setattr(node, "make_task_image", capture_chunk)
    output = str(tmp_path / "image.img.zarr")
    with dask.config.set(scheduler="synchronous"):
        driver(
            ps_store=store,
            image_store=output,
            image_params=params,
            imaging_weights_params={"weighting": "natural"},
            cycle_control_params=NOT_DECONVOLVED,
            processing_set_data_group_name="base",
            n_mapping_parallelism={"frequency": 2},
            **options,
        )
    assert set(chunk_frames) == {frame}
    reference = load_image(output).attrs["coordinate_system_info"][
        "reference_direction"
    ]
    assert reference["attrs"]["frame"] == frame
    np.testing.assert_array_equal(reference["data"], requested_center)


def _stokes_normalization(values, correlations):
    """Real part of the Stokes transform of the normalization on axis 2."""
    matrix, in_labels, _ = select_transform_matrix(frozenset(correlations), "stokes")
    ordered = np.take(values, [correlations.index(label) for label in in_labels], 2)
    stokes = np.moveaxis(np.tensordot(matrix, np.moveaxis(ordered, 2, 0), 1), 0, 2)
    return stokes.real


@pytest.mark.parametrize("basis, correlations, stokes", CASES)
@pytest.mark.parametrize(
    "single_precision_image", [False, True], ids=["double", "single"]
)
def test_cube_writes_kept_normalizations_in_the_stokes_basis(
    tmp_path, processing_sets, made, basis, correlations, stokes, single_precision_image
):
    """Every channel's kept normalizations are written as the Stokes
    transform (its real part) of the sums of each correlation."""
    ps_store = processing_sets[basis]
    image_store = str(tmp_path / "cube.img.zarr")
    with dask.config.set(scheduler="synchronous"):
        distributed_applications.imaging.image_cube_single_field(
            ps_store=ps_store,
            image_store=image_store,
            image_params=_image_params(ps_store, stokes),
            instrument_polarization_basis=basis,
            imaging_weights_params={"weighting": "natural"},
            cycle_control_params=NOT_DECONVOLVED,
            image_data_variables_keep=[
                "sky_residual",
                "visibility_normalization",
                "uv_sampling_normalization",
            ],
            processing_set_data_group_name="base",
            single_precision_image=single_precision_image,
            n_mapping_parallelism={"frequency": 2},
        )
    written = load_image(image_store)
    issues = check_image(written)
    assert not issues, str(issues)
    assert list(written.polarization.values) == stokes
    for name in ("VISIBILITY_NORMALIZATION", "UV_SAMPLING_NORMALIZATION"):
        assert written[name].dtype == np.float64
        assert written[name].dims == ("time", "frequency", "polarization")
        for frequency in written.frequency.values:
            np.testing.assert_allclose(
                written[name].sel(frequency=[frequency]).values,
                _stokes_normalization(made[name, float(frequency)], correlations),
                rtol=1e-14,
                atol=0,
            )


@pytest.mark.parametrize("basis, correlations, stokes", CASES)
def test_mfs_publishes_stokes_normalizations_and_keeps_working_grids_internal(
    tmp_path, processing_sets, made, basis, correlations, stokes
):
    """The saved and returned images share the same Stokes normalizations."""
    ps_store = processing_sets[basis]
    image_store = str(tmp_path / "mfs.img.zarr")
    with dask.config.set(scheduler="synchronous"):
        result = distributed_applications.imaging.image_continuum_single_field(
            ps_store=ps_store,
            image_store=image_store,
            image_params=_image_params(
                ps_store, stokes, n_taylor_terms=1, reference_frequency=3.2e9
            ),
            instrument_polarization_basis=basis,
            imaging_weights_params={"weighting": "natural"},
            cycle_control_params=NOT_DECONVOLVED,
            continuum_mode="mfs",
            image_data_variables_keep=[
                "sky_residual",
                "visibility_normalization",
                "uv_sampling_normalization",
            ],
            processing_set_data_group_name="base",
            single_precision_image=False,
            n_mapping_parallelism={"frequency": 1},
        )
    written = xr.open_zarr(image_store)
    returned = result["image"]
    working_grids = {"VISIBILITY", "UV_SAMPLING"}
    for name in working_grids:
        assert (name, None) in made
    for image in (written, returned):
        assert list(image.polarization.values) == stokes
        assert working_grids.isdisjoint(image.data_vars)
    for name in ("VISIBILITY_NORMALIZATION", "UV_SAMPLING_NORMALIZATION"):
        expected = _stokes_normalization(made[name, None], correlations)
        np.testing.assert_allclose(
            written[name].values,
            expected,
            rtol=1e-13,
            atol=1e-13 * np.abs(expected).max(),
        )
        np.testing.assert_array_equal(returned[name].values, written[name].values)
    assert list(result["static_xds"].polarization.values) == correlations


def test_multicycle_mfs_writes_requested_uv_sampling_normalization(
    tmp_path, processing_sets, made
):
    ps_store = processing_sets["linear"]
    image_store = str(tmp_path / "multicycle.img.zarr")
    reference = 3.2e9
    stokes = ["I", "Q"]
    with dask.config.set(scheduler="synchronous"):
        result = distributed_applications.imaging.image_continuum_single_field(
            ps_store=ps_store,
            image_store=image_store,
            image_params=_image_params(
                ps_store, stokes, n_taylor_terms=2, reference_frequency=reference
            ),
            instrument_polarization_basis="linear",
            imaging_weights_params={"weighting": "natural"},
            cycle_control_params={
                **NOT_DECONVOLVED,
                "max_cycles": 2,
                "max_iter": 8,
                "max_iter_per_cycle": 2,
            },
            continuum_mode="mfs",
            deconvolver="mtmfs",
            image_data_variables_keep=["uv_sampling_normalization"],
            processing_set_data_group_name="base",
            single_precision_image=False,
            n_mapping_parallelism={"frequency": 2},
        )

    assert result["n_cycles"] == 2
    written = load_image(image_store)
    name = "UV_SAMPLING_NORMALIZATION"
    assert name in written
    assert "UV_SAMPLING" not in written and "UV_SAMPLING" not in result["static_xds"]
    assert written.attrs["data_groups"]["residual"]["uv_sampling_normalization"] == name
    assert written[name].dims == ("time", "frequency", "polarization")
    np.testing.assert_array_equal(written.frequency, [reference])
    np.testing.assert_array_equal(written.polarization, stokes)
    # Every Taylor PSF is divided by the same zeroth-order weight sum.
    expected = _stokes_normalization(made[name, None][:, :1], ["XX", "YY"])
    np.testing.assert_allclose(written[name], expected, rtol=1e-13, atol=1e-13)
    issues = check_image(written)
    assert not issues, str(issues)
