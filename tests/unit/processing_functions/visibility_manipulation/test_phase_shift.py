"""The phase shift gives the measurement set of an observation at the new centre."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.simulation.measurement_set_layout import (
    make_field_and_source_xds,
)
from astroviper.processing_functions.simulation.simulate_processing_set import (
    simulate_processing_set,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from astroviper.processing_functions.visibility_manipulation import (
    phase_shift_visibilities,
)

OLD_CENTER = np.array([1.2, 0.4])
NEW_CENTER = np.array([1.2 + 4e-3, 0.4 - 3e-3])
SOURCES = np.array([NEW_CENTER, [1.2 - 1e-3, 0.4 + 2e-3]])


def _measurement_set(phase_center, sources=SOURCES, dtype=np.complex128, n_field=1):
    antenna_xds = read_telescope_layout("vla.d")
    position = antenna_xds.ANTENNA_POSITION.values[:6]
    dataset, _ = simulate_processing_set(
        time=1.7e9 + np.arange(2) * 3600.0,
        frequency=np.array([1.0e9, 1.4e9, 2.0e9]),
        polarization=["RR", "LL"],
        antenna_position=position,
        site_position=position.mean(axis=0),
        point_source_flux=np.ones((len(sources), 1, 1, 4)) * [1.0, 0, 0, 2.0],
        point_source_ra_dec=sources[np.newaxis],
        phase_center_ra_dec=phase_center[np.newaxis],
        beam_models=[
            {
                "func": "none",
                "dish_diameter": 25.0,
                "blockage_diameter": 0.0,
                "max_rad_1GHz": 0.1,
            }
        ],
        beam_model_map=np.zeros(6, dtype=int),
    )
    dataset["VISIBILITY"] = dataset.VISIBILITY.astype(dtype)
    dataset.attrs["type"] = "visibility"
    dataset.attrs["data_groups"] = {
        "base": {
            "correlated_data": "VISIBILITY",
            "uvw": "UVW",
            "weight": "WEIGHT",
            "flag": "FLAG",
            "field_and_source": "field_and_source_base_xds",
        }
    }
    ms_xdt = xr.DataTree(dataset=dataset)
    ms_xdt["field_and_source_base_xds"] = xr.DataTree(
        make_field_and_source_xds(
            [f"field_{i}" for i in range(n_field)], np.tile(phase_center, (n_field, 1))
        )
    )
    return ms_xdt


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_the_shifted_measurement_set_is_that_of_the_new_phase_center(dtype):
    ms_xdt = _measurement_set(OLD_CENTER, dtype=dtype)
    before = ms_xdt.to_dataset()
    expected = _measurement_set(NEW_CENTER)
    assert phase_shift_visibilities(ms_xdt, NEW_CENTER) is None

    # the simulated uvw coordinates include aberration, which is no rotation: up
    # to 0.1 mm here, and 3e-5 rad in the phases
    np.testing.assert_allclose(ms_xdt.UVW_PHASE_SHIFTED, expected.UVW, atol=1e-4)
    assert ms_xdt.VISIBILITY_PHASE_SHIFTED.dtype == dtype
    np.testing.assert_allclose(
        ms_xdt.VISIBILITY_PHASE_SHIFTED, expected.VISIBILITY, atol=1e-4
    )
    np.testing.assert_allclose(
        ms_xdt.xr_ms.get_field_and_source_xds(
            "phase_shifted"
        ).FIELD_PHASE_CENTER_DIRECTION,
        NEW_CENTER[np.newaxis],
    )
    group = ms_xdt.attrs["data_groups"]["phase_shifted"]
    assert group["weight"] == "WEIGHT" and group["flag"] == "FLAG"
    xr.testing.assert_identical(
        ms_xdt.to_dataset()[["VISIBILITY", "UVW"]].drop_attrs(),
        before[["VISIBILITY", "UVW"]].drop_attrs(),
    )


def test_the_common_tangent_plane_leaves_out_the_w_term():
    source = NEW_CENTER[np.newaxis]
    full, tangent = (_measurement_set(OLD_CENTER, sources=source) for _ in range(2))
    phase_shift_visibilities(full, NEW_CENTER)
    phase_shift_visibilities(tangent, NEW_CENTER, common_tangent_reprojection=True)
    np.testing.assert_allclose(
        full.VISIBILITY_PHASE_SHIFTED.sel(polarization="RR"), 1.0, atol=2e-5
    )
    w = tangent.UVW_PHASE_SHIFTED.values[..., 2]
    l, m = 4e-3 * np.cos(0.4), -3e-3
    phase = np.angle(tangent.VISIBILITY_PHASE_SHIFTED.values[..., 0, 0])
    np.testing.assert_allclose(
        np.abs(phase),
        np.abs(np.pi * w * (l**2 + m**2) * 1.0e9 / 299792458.0),
        rtol=2e-2,
        atol=1e-6,
    )


def test_more_than_one_field_is_refused():
    with pytest.raises(ValueError, match="one field"):
        phase_shift_visibilities(_measurement_set(OLD_CENTER, n_field=2), NEW_CENTER)
