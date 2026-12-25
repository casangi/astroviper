"""The polarization basis of the kept uv grids and normalizations written.

In memory the uv grids and the gridders' normalizations stay in the
correlation basis they were made in; the image stores of the cube and MFS
applications hold them in the Stokes basis of the image, and the continuum's
working state keeps the correlation basis. Small simulated processing sets
(8 VLA antennas, 4 times, 2 channels, no noise) of one polarized point source.
"""

import dask
import numpy as np
import pytest
import xarray as xr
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


@pytest.fixture(scope="module")
def processing_sets(tmp_path_factory):
    """One processing set per case, in its correlations."""
    i, q, u, v = STOKES
    flux = {
        "linear": [i + q, u + 1j * v, u - 1j * v, i - q],
        "circular": [i + v, q + 1j * u, q - 1j * u, i - v],
    }
    stores = {}
    for basis, correlations, _ in CASES:
        antenna_xds = read_telescope_layout(
            "vla.d",
            antenna_selection=list(range(8)),
            polarization_type=polarization_basis(correlations),
        )
        stores[basis] = distributed_applications.simulation.simulate_processing_set(
            ps_store=str(tmp_path_factory.mktemp(basis) / "point.ps.zarr"),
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
            beam_models=[airy_disk_model("vla_nvss")],
            beam_model_map=np.zeros(antenna_xds.sizes["antenna_name"], int),
            n_time_chunks=1,
            n_frequency_chunks=1,
            overwrite=True,
        )["ps_store"]
    return stores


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


def _stokes(values, correlations, real):
    """``values``, with its correlations on axis 2, in the Stokes basis."""
    matrix, in_labels, _ = select_transform_matrix(frozenset(correlations), "stokes")
    ordered = np.take(values, [correlations.index(label) for label in in_labels], 2)
    stokes = np.moveaxis(np.tensordot(matrix, np.moveaxis(ordered, 2, 0), 1), 0, 2)
    return stokes.real if real else stokes


@pytest.mark.parametrize("basis, correlations, stokes", CASES)
def test_cube_writes_kept_normalizations_in_the_stokes_basis(
    tmp_path, processing_sets, made, basis, correlations, stokes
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
            single_precision_image=False,
            n_mapping_parallelism={"frequency": 2},
        )
    written = xr.open_zarr(image_store)
    assert list(written.polarization.values) == stokes
    for name in ("VISIBILITY_NORMALIZATION", "UV_SAMPLING_NORMALIZATION"):
        for frequency in written.frequency.values:
            np.testing.assert_allclose(
                written[name].sel(frequency=[frequency]).values,
                _stokes(made[name, float(frequency)], correlations, real=True),
                rtol=1e-14,
                atol=0,
            )


@pytest.mark.parametrize("basis, correlations, stokes", CASES)
def test_mfs_writes_kept_grids_and_normalizations_in_the_stokes_basis(
    tmp_path, processing_sets, made, basis, correlations, stokes
):
    """The kept uv grids are written as the Stokes transform of the grids of
    each correlation, the normalizations as its real part, and the image
    returned holds the same; the static state returned for later cycles keeps
    the correlation basis."""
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
                "visibility",
                "visibility_normalization",
                "uv_sampling",
                "uv_sampling_normalization",
            ],
            processing_set_data_group_name="base",
            single_precision_image=False,
            n_mapping_parallelism={"frequency": 1},
        )
    written = xr.open_zarr(image_store)
    assert list(written.polarization.values) == stokes
    for name in (
        "VISIBILITY",
        "VISIBILITY_NORMALIZATION",
        "UV_SAMPLING",
        "UV_SAMPLING_NORMALIZATION",
    ):
        expected = _stokes(
            made[name, None], correlations, real=name.endswith("_NORMALIZATION")
        )
        np.testing.assert_allclose(
            written[name].values,
            expected,
            rtol=1e-13,
            atol=1e-13 * np.abs(expected).max(),
        )
        np.testing.assert_array_equal(
            result["image"][name].values, written[name].values
        )
    static_xds = result["static_xds"]
    assert list(static_xds.polarization.values) == correlations
    for name in ("UV_SAMPLING", "UV_SAMPLING_NORMALIZATION"):
        np.testing.assert_array_equal(static_xds[name].values, made[name, None])
