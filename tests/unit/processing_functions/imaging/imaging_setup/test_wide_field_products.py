"""What :func:`make_wide_field_products` makes, and what it needs of the data and the image.

Here all antennas have one round beam, for which the numbers follow by hand. Those of
antennas with different beams, pointings and parallactic angles are tested with the first
residual image (``tests/unit/processing_functions/imaging/test_image_cube_single_field.py``).
"""

import numpy as np
import pytest
import xarray as xr
from scipy.special import j1
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
    make_wide_field_products,
)
from tests.unit.processing_functions.imaging import exact_small_field as field


def _empty_image(ms_xdt, cell):
    """An image of 4 x 6 pixels. ``cell`` is in rad."""
    return make_empty_sky_image(
        phase_center=np.array(field.CENTER),
        image_size=[4, 6],
        cell_size=np.array([-cell, cell]),
        frequency_coords=np.array([field.FREQUENCY]),
        pol_coords=ms_xdt.polarization.values,
        time_coords=[0],
        direction_reference="icrs",
    )


@pytest.mark.parametrize(
    "gridder, n_power",
    [("anti_alias", 0), ("direct_fourier_transform", 1), ("w_projection", 1)],
)
def test_the_products_of_one_round_beam(gridder, n_power):
    """A wide beam and image, so that ``n`` is 0.98 at the corner."""
    ms_xdt = field.observe(n_time=2, sources=field.SOURCES[:1])
    geometry = ms_xdt["observation_geometry_xds"]
    geometry.POINTING_RA_DEC[:] = geometry.PHASE_CENTER_RA_DEC
    ms_xdt.WEIGHT[:] = 1.5
    ms_xdt["WEIGHT_IMAGING"] = xr.full_like(ms_xdt.WEIGHT, 0.7)
    ms_xdt.attrs["data_groups"]["base"]["weight_imaging"] = "WEIGHT_IMAGING"
    img_xds = _empty_image(ms_xdt, cell=0.05)
    img_xds.attrs["data_groups"]["residual"] = {}
    diameter = 0.4
    airy = {"func": "airy", "dish_diameter": diameter, "max_rad_1GHz": None}
    normalization_xds = make_wide_field_products(
        {"ms_0": ms_xdt}, img_xds, [airy, airy], None, "base", gridder=gridder
    )["normalization_xds"]

    x = np.hypot(*np.meshgrid(img_xds.l, img_xds.m, indexing="ij"))
    x = np.maximum(x * np.pi * diameter * field.FREQUENCY / 299792458.0, 1e-9)
    np.testing.assert_allclose(
        img_xds.PRIMARY_BEAM.isel(time=0, frequency=0),
        np.broadcast_to((2.0 * j1(x) / x) ** 2, (4, 4, 6)),
        rtol=0,
        atol=1e-4,
    )
    l, m = (normalization_xds[name].values for name in ("l_raster", "m_raster"))
    n = np.sqrt(1.0 - l[:, None] ** 2 - m**2)
    np.testing.assert_allclose(
        normalization_xds.FLAT_NOISE_MATRIX.isel(time=0, frequency=0) * n**n_power,
        np.broadcast_to(np.eye(4)[..., None, None], (4, 4, l.size, m.size)),
        rtol=0,
        atol=1e-3,
    )
    # A Stokes parameter is half of the sum of two correlations.
    n_sample = ms_xdt.sizes["time"] * ms_xdt.sizes["baseline_id"]
    np.testing.assert_allclose(
        normalization_xds.SENSITIVITY, 1.0 / np.sqrt(2.0 * n_sample * 1.5), rtol=1e-4
    )


def _without_geometry(ms_xdt, img_xds):
    del ms_xdt["observation_geometry_xds"]


def _in_another_frame(ms_xdt, img_xds):
    ms_xdt["observation_geometry_xds"].attrs["frame"] = "fk5"


def _without_reference_direction(ms_xdt, img_xds):
    del img_xds.attrs["coordinate_system_info"]


def _with_another_phase_center(ms_xdt, img_xds):
    ms_xdt["observation_geometry_xds"].PHASE_CENTER_RA_DEC[:, 1] += field.CELL


@pytest.mark.parametrize(
    "change, error, message",
    [
        (_without_geometry, KeyError, "'ms_0'.*add_observation_geometry"),
        (_in_another_frame, ValueError, "'ms_0' must be in the frame.*'icrs', got 'fk5'"),
        (_without_reference_direction, ValueError, "image with a reference direction"),
        (_with_another_phase_center, ValueError, "is 1 cells away"),
    ],
)  # fmt: skip
def test_unusable_inputs_are_refused_before_the_image_changes(change, error, message):
    ms_xdt = field.observe(n_time=1, sources=field.SOURCES[:1])
    img_xds = _empty_image(ms_xdt, field.CELL)
    change(ms_xdt, img_xds)
    before = img_xds.copy(deep=True)
    with pytest.raises(error, match=message):
        make_wide_field_products(
            {"ms_0": ms_xdt},
            img_xds,
            [field.beam_dataset(model, "circular") for model in field.BEAM_MODELS],
            None,
            "base",
        )
    assert img_xds.identical(before)
