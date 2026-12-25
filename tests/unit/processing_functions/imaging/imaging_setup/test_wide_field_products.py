"""What :func:`make_wide_field_products` makes, and what it needs of the data and the image.

Here all antennas have one round beam, for which the numbers follow by hand. Those of
antennas with different beams, pointings and parallactic angles are tested with the first
residual image (``tests/unit/processing_functions/imaging/test_image_cube_single_field.py``),
and a gridder with a beam with the direct sum over the data.
"""

import numpy as np
import pytest
import xarray as xr
from scipy.special import j1
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.antenna_beams.round_beam import make_round_beam
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.imager_cube_single_field import (
    ImagerCubeSingleField,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
)
from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
    make_wide_field_products,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging.gridders.gridder_pointing_images import (
    GridderPointingImages,
)
from tests.unit.processing_functions.imaging.mosaic_test_data import (
    CORRELATIONS,
    exact_responses,
    make_image,
    make_mosaic,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.simulation.synthetic_beam_models import as_dataset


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


@pytest.mark.parametrize("basis", ["circular", "linear"])
def test_a_source_gets_its_flux_times_the_primary_beam_of_the_products(
    basis, monkeypatch
):
    """With a gridder that applies a beam. Two Measurement Sets with other antennas and
    channels see different fields of a mosaic. The two channels of the image are so far
    apart that the source has another primary beam in each."""
    monkeypatch.setitem(GRIDDERS, "pointing_images", GridderPointingImages)
    tangent_point, frequency = np.array([1.0, -0.4]), (1.05e9, 1.4e9)
    centers = 0.012 * np.array([[1, 0], [-1, 0], [0, 1]])
    options = {"n_time": 2, "pointing_error": 1e-4}
    mosaics = {
        "a": make_mosaic(
            basis, tangent_point, centers[:2], (0, 1, 1), frequency=frequency, **options
        ),
        "b": make_mosaic(
            basis,
            tangent_point,
            centers[2:],
            (1, 0, 1, 0),
            frequency=(1.03e9, 1.07e9, 1.39e9),
            seed=2,
            **options,
        ),
    }
    ps_xdt = {name: mosaic.ms_xdt for name, mosaic in mosaics.items()}
    img_xds = make_image(tangent_point, 11, 9, 4e-3, frequency)
    pixel, stokes = (9, 7), np.array([1.0, 0.3, -0.5, 0.2])
    place = img_xds.l.values[pixel[0]], img_xds.m.values[pixel[1]]
    for mosaic in mosaics.values():
        response = exact_responses(mosaic, tangent_point, [place])[..., 0]
        mosaic.ms_xdt.VISIBILITY[:] = response @ stokes
    # The last antenna of "b" has no data, and so no part in the beam of the gridder.
    ms_xdt = ps_xdt["b"]
    ms_xdt.dataset = ms_xdt.dataset.isel(baseline_id=[0, 1, 3])
    ms_xdt["observation_geometry_xds"].POINTING_RA_DEC[:, 3] = np.nan

    add_tangent_plane_data_group(ps_xdt, img_xds)
    beam_models = [
        as_dataset(model, CORRELATIONS[basis]) for model in mosaics["a"].truth["models"]
    ]
    products = make_wide_field_products(
        ps_xdt, img_xds, beam_models, None, "tangent_plane", gridder="pointing_images"
    )
    assert all("tangent_plane_geometry_xds" in ms.children for ms in ps_xdt.values())
    # The antennas with data are the first three of each set.
    sin_elevation = [
        np.sum(m.truth["zenith"] * exact.unit_vector(m.truth["pointing_ra_dec"]), -1)
        for m in mosaics.values()
    ]
    radius, power_beam = make_round_beam(
        pack_beam_models(beam_models, frequency),
        [0, 1, 1, 1, 0, 1],
        frequency,
        np.arcsin(np.concatenate([s[:, :3] for s in sin_elevation])).mean(),
    )
    round_beam = products["gcf_xds"].ROUND_BEAM
    np.testing.assert_allclose(round_beam.radius, radius, rtol=1e-12)
    np.testing.assert_allclose(round_beam, power_beam, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(round_beam.frequency, frequency)

    ImagerCubeSingleField.residual_update(
        ps_xdt,
        img_xds,
        {},
        model_exists=False,
        processing_set_data_group_name="tangent_plane",
        instrument_polarization_basis=basis,
        single_precision_image=False,
        gridder="pointing_images",
        setup_products={"deconvolve_params": {}, **products},
    )
    primary_beam = img_xds.PRIMARY_BEAM.values[0, :, 0, *pixel]
    assert primary_beam[0] > 1.5 * primary_beam[1] > 0.2
    found = img_xds.SKY_RESIDUAL.values[0, :, :, *pixel]
    np.testing.assert_allclose(found, primary_beam[:, None] * stokes, atol=1e-3)


def _without_geometry(ms_xdt, img_xds):
    del ms_xdt["observation_geometry_xds"]


def _in_another_frame(ms_xdt, img_xds):
    ms_xdt["observation_geometry_xds"].attrs["frame"] = "fk5"


def _without_reference_direction(ms_xdt, img_xds):
    del img_xds.attrs["coordinate_system_info"]


def _with_another_phase_center(ms_xdt, img_xds):
    ms_xdt["observation_geometry_xds"].PHASE_CENTER_RA_DEC[:, 1] += field.CELL


def _without_data_group(ms_xdt, img_xds):
    del img_xds.attrs["data_groups"]["residual"]


def _with_a_weight_for_each_correlation(ms_xdt, img_xds):
    ms_xdt.WEIGHT_IMAGING[0, 2, 0, 1] = 5.0


def _with_a_flag_for_one_correlation(ms_xdt, img_xds):
    ms_xdt.FLAG[0, 2, 0, 1] = True


def _with_a_pointing_behind_the_image(ms_xdt, img_xds):
    ms_xdt["observation_geometry_xds"].POINTING_RA_DEC[0, 1, 0] += 2.0


@pytest.mark.parametrize(
    "gridder, change, error, message",
    [
        ("anti_alias", _without_geometry, KeyError, "'ms_0'.*add_observation_geometry"),
        ("anti_alias", _in_another_frame, ValueError, "'ms_0' must be in the frame.*'icrs', got 'fk5'"),
        ("anti_alias", _without_reference_direction, ValueError, "image with a reference direction"),
        ("anti_alias", _with_another_phase_center, ValueError, "is 1 cells away"),
        ("pointing_images", _without_data_group, ValueError, "residual not found"),
        ("pointing_images", _with_a_weight_for_each_correlation, ValueError, r"\[1. 5. 1. 1.\].*'ms_0' at time 0, baseline 2, channel 0"),
        ("pointing_images", _with_a_flag_for_one_correlation, ValueError, r"one imaging weight.*\[1. 0. 1. 1.\]"),
        ("pointing_images", _with_a_pointing_behind_the_image, ValueError, "pointing of the Measurement Set 'ms_0' is 90 degrees"),
    ],
)  # fmt: skip
def test_unusable_inputs_are_refused_before_anything_changes(
    gridder, change, error, message, monkeypatch
):
    """Three of them are wrong only for a gridder that applies a beam; others take them."""
    monkeypatch.setitem(GRIDDERS, "pointing_images", GridderPointingImages)
    ms_xdt = field.observe(n_time=1, sources=field.SOURCES[:1])
    ms_xdt["WEIGHT_IMAGING"] = xr.ones_like(ms_xdt.WEIGHT)
    ms_xdt.attrs["data_groups"]["base"]["weight_imaging"] = "WEIGHT_IMAGING"
    img_xds = _empty_image(ms_xdt, field.CELL)
    img_xds.attrs["data_groups"]["residual"] = {}
    models = [field.beam_dataset(model, "circular") for model in field.BEAM_MODELS]
    change(ms_xdt, img_xds)
    data, image = ms_xdt.copy(deep=True), img_xds.copy(deep=True)
    with pytest.raises(error, match=message):
        make_wide_field_products(
            {"ms_0": ms_xdt}, img_xds, models, None, "base", gridder=gridder
        )
    assert img_xds.identical(image) and ms_xdt.identical(data)
    if gridder == "pointing_images" and change is not _without_data_group:
        make_wide_field_products({"ms_0": ms_xdt}, img_xds, models, None, "base")
        assert list(ms_xdt.children) == list(data.children)
