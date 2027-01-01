"""The radius and the width of the beam of the gridder, and the PSF of a mosaic that its
setup makes."""

import numpy as np
import pytest
from scipy.constants import speed_of_light

from astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit import (
    point_spread_function_gaussian_fit,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.imaging_setup import mosaic_beam
from astroviper.processing_functions.imaging.imaging_setup.mosaic_beam import (
    default_psf_region_size,
    round_beam_radius,
)
from tests.unit.processing_functions.imaging import mosaic_test_data as data
from tests.unit.processing_functions.imaging.gridders.gridder_pointing_images import (
    GridderPointingImages,
)
from tests.unit.processing_functions.simulation import exact_interferometer as exact

TANGENT_POINT = (1.0, 0.9)
PHASE_CENTER_LM = np.array([(-0.012, 0.0), (0.006, 0.009), (0.006, -0.009)])
FREQUENCY = (1.0e9, 1.6e9)
CELL = 7e-4  # rad
BEAM_WIDTH = np.array([0.008, 0.005])  # rad, sigma of the power beam at each frequency
AIRY = {"func": "airy", "dish_diameter": 25.0, "max_rad_1GHz": None}


def test_the_radius_and_the_width_of_the_beam():
    """The first minimum of an Airy disk is at r = 1.2197 wavelengths / diameter. Times the
    factor ``1 - (r / 1.2197)**4`` of the beam it falls to half of its peak at 0.5041."""
    ms_xdt = data.make_mosaic(
        "linear", TANGENT_POINT, PHASE_CENTER_LM, beam_model_map=(0, 0, 0, 1)
    ).ms_xdt
    # Without the baselines of the last antenna, which is a smaller dish.
    ms_xdt.dataset = ms_xdt.dataset.isel(baseline_id=[0, 1, 3])
    beam_models = [AIRY, {**AIRY, "dish_diameter": 12.0}]
    arguments = {"ms_0": ms_xdt}, beam_models, None
    frequency = np.array([2e9, 8e9, 3e9])
    resolution = speed_of_light / frequency / 25.0
    radius = round_beam_radius(*arguments, frequency)
    np.testing.assert_allclose(radius, 1.21967 * resolution, rtol=5e-3)
    # That of a channel does not depend on the others, to the last bit.
    for channel in range(3):
        alone = round_beam_radius(*arguments, frequency[channel])
        assert alone == radius[channel]
    half_of_the_width = default_psf_region_size(*arguments, 2e9)
    assert half_of_the_width == pytest.approx(0.50406 * resolution[0], rel=1e-3)


def gaussian_beam(
    packed_beam_models,
    beam_model_map,
    frequency,
    elevation,
    threads,
    *,
    antenna_weight,
    lowest_frequency=None,
):
    """A power beam in place of that of the antennas."""
    width = BEAM_WIDTH[[FREQUENCY.index(of_channel) for of_channel in frequency]]
    radius = np.linspace(0.0, 6.0 * BEAM_WIDTH[0], 8001)
    return radius, np.exp(-0.5 * (radius / width[:, None]) ** 2)


def psf_of_the_weights(ms_xdt, img_xds):
    """``[n_channel, n_l, n_m]`` sum over the baselines, with the vectors of the axes."""
    axes_of_image = np.stack(
        [*exact.north_and_east(exact.unit_vector(TANGENT_POINT))][::-1]
        + [exact.unit_vector(TANGENT_POINT)]
    )
    l, m = np.meshgrid(img_xds.l, img_xds.m, indexing="ij")
    n = np.sqrt(1.0 - l**2 - m**2)
    psf = np.zeros((len(FREQUENCY), *l.shape))
    for time, center in enumerate(
        ms_xdt["observation_geometry_xds"].PHASE_CENTER_RA_DEC.values
    ):
        direction = exact.unit_vector(center)
        north, east = exact.north_and_east(direction)
        baseline = ms_xdt.UVW.values[time] @ np.stack([east, north, direction])
        u, v, w = axes_of_image @ baseline.T
        l_0, m_0, n_0 = axes_of_image @ direction
        u, v, w = u - w * l_0 / n_0, v - w * m_0 / n_0, w / n_0
        path = l[..., None] * u + m[..., None] * v + (n[..., None] - 1.0) * w
        for channel, frequency in enumerate(FREQUENCY):
            weight = ms_xdt.WEIGHT.values[time, :, channel, 0]
            psf[channel] += (
                np.cos(2 * np.pi * path * frequency / speed_of_light) @ weight
            )
    return n * psf / ms_xdt.WEIGHT.values[..., 0].sum(axis=(0, 1))[:, None, None]


@pytest.mark.parametrize("basis", ["circular", "linear"])
def test_the_psf_of_a_mosaic_ends_where_no_pointing_sees_both_places(
    monkeypatch, basis
):
    """The overlap of two Gaussian beams is one that is wider by the square root of 2."""
    monkeypatch.setitem(GRIDDERS, "pointing_images", GridderPointingImages)
    monkeypatch.setattr(mosaic_beam, "make_round_beam", gaussian_beam)
    mosaic = data.make_mosaic(
        basis, TANGENT_POINT, PHASE_CENTER_LM, frequency=FREQUENCY
    )
    mosaic.ms_xdt.dataset = mosaic.ms_xdt.dataset.drop_vars("WEIGHT_IMAGING")
    del mosaic.ms_xdt.attrs["data_groups"]["corrected"]["weight_imaging"]
    img_xds = data.make_image(
        TANGENT_POINT, 40, 48, CELL, FREQUENCY, data.CORRELATIONS[basis]
    )
    timing_df, products = IMAGERS["cube_mosaic"].imaging_setup(
        {"ms_0": mosaic.ms_xdt},
        img_xds,
        {
            "image_size": [40, 48],
            "cell_size": np.array([-CELL, CELL]),
            "phase_direction": np.array(TANGENT_POINT),
            "polarization_coords": ["I", "Q", "U", "V"],
            "frequency_coords": np.array(FREQUENCY),
            "time_coords": [0],
            "fft_padding": 1.2,
        },
        {"weighting": "natural"},
        None,
        single_precision_image=False,
        psf_fitting_method="casa",
        gridder="pointing_images",
        beam_models=[
            data.as_dataset(model, data.CORRELATIONS[basis])
            for model in mosaic.truth["models"]
        ],
    )
    distance = np.hypot(img_xds.l.values[:, None], img_xds.m.values)
    overlap = np.exp(-0.25 * (distance / BEAM_WIDTH[:, None, None]) ** 2)
    # The same in all planes of the polarization.
    of_weights = psf_of_the_weights(mosaic.ms_xdt, img_xds)[None, :, None]
    expected = of_weights * overlap[:, None]
    psf = img_xds.POINT_SPREAD_FUNCTION
    assert psf.dims == ("time", "frequency", "polarization", "l", "m")
    assert np.abs(psf.values - expected).max() < 1e-5
    assert np.abs(psf.values - of_weights).max() > 0.1

    # The restoring beam is that of this PSF.
    def fitted_beam(image):
        fit_xds = img_xds.copy()
        fit_xds["POINT_SPREAD_FUNCTION"] = psf.copy(
            data=np.broadcast_to(image, psf.shape)
        )
        point_spread_function_gaussian_fit(
            fit_xds, "residual", "residual", overwrite=True, fitting_method="casa"
        )
        return fit_xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values

    fitted = img_xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values
    np.testing.assert_allclose(fitted_beam(expected), fitted, rtol=1e-5)
    assert not np.allclose(fitted_beam(of_weights), fitted, rtol=1e-3)
