"""The PSFs of the regions of a mosaic: against images of sources of the exact
interferometer, and the places and squares of a primary beam made by hand."""

import numpy as np
import pytest

from astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit import (
    point_spread_function_gaussian_fit,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.imaging_setup import (
    make_region_point_spread_functions as region_psfs,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging.gridders.gridder_pointing_images import (
    GridderPointingImages,
)

CENTER = (1.0, np.radians(-20.0))
# Two channels of the data belong to the first channel of the image.
FREQUENCY, DATA_FREQUENCY = (2.9e9, 3.3e9), (2.85e9, 2.95e9, 3.3e9)
IMAGE_SIZE = [48, 56]
REGION_SIZE = 10.0 * field.ARCMIN  # 2 x 2 regions of 24 x 28 pixels
# One integration for each of the four phase centres.
PIXELS = np.array([(14, 18), (34, 18), (14, 38), (34, 38)])
PHASE_CENTER = [field.source_ra_dec(CENTER, pixel, IMAGE_SIZE) for pixel in PIXELS]
OPTIONS = {
    "processing_set_data_group_name": "base",
    "single_precision_image": False,
    "gridder": "pointing_images",
}


@pytest.fixture(autouse=True)
def gridder_with_a_beam(monkeypatch):
    monkeypatch.setitem(GRIDDERS, "pointing_images", GridderPointingImages)


def _measurement_sets(pixel, basis="circular"):
    """The visibilities of a source of 1 Jy in Stokes I in the pixel, in two Measurement
    Sets. The second one has no data for the second channel of the image."""
    ms_xdt = field.observe(
        basis,
        center=CENTER,
        n_time=4,
        phase_center=PHASE_CENTER,
        sources=[(tuple(pixel), (1.0, 0.0, 0.0, 0.0))],
        frequency=DATA_FREQUENCY,
        image_size=IMAGE_SIZE,
    )
    return [
        ms_xdt.isel(time=slice(0, 3)),
        ms_xdt.isel(time=slice(3, None), frequency=slice(0, 2)),
    ]


def _setup(measurement_sets, image_size=IMAGE_SIZE, basis="circular", **controls):
    """The Measurement Sets, image and products of the setup of the mosaic, and a function
    that makes the residual image in Stokes I, ``[frequency, l, m]``."""
    arguments, options = field.image_arguments(
        measurement_sets,
        basis,
        center=CENTER,
        frequency=FREQUENCY,
        image_size=image_size,
        gridder="pointing_images",
        cycle_controls={"psf_region_size": REGION_SIZE, **controls},
    )
    ps_xdt, img_xds, image_params, weighting, cycle_control_params = arguments
    timing_df, products = IMAGERS["cube_mosaic"].imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        weighting,
        cycle_control_params,
        psf_fitting_method="casa",
        beam_models=options["beam_models"],
        **OPTIONS,
    )

    def residual_image(data):
        for ms_xdt, with_visibilities in zip(ps_xdt.values(), data, strict=True):
            ms_xdt.VISIBILITY[:] = with_visibilities.VISIBILITY.values
        IMAGERS["cube_mosaic"].residual_update(
            ps_xdt,
            img_xds,
            image_params,
            model_exists=False,
            instrument_polarization_basis=basis,
            setup_products=products,
            **OPTIONS,
        )
        return img_xds.SKY_RESIDUAL.sel(polarization="I").values[0]

    return img_xds, products, timing_df, residual_image


@pytest.mark.parametrize("basis, atol", [("circular", 1e-6), ("linear", 1e-5)])
def test_the_psf_of_a_region_is_the_image_of_a_source(basis, atol, monkeypatch):
    # Less than the window, and more than the main lobe.
    monkeypatch.setattr(region_psfs, "_MAIN_LOBE_PIXELS", 64)
    # Three regions reach 6.4 major axes of the clean beam.
    monkeypatch.setattr(region_psfs, "_WINDOW_MAJOR_AXES", 6)
    # The PSFs are cut as in a large mosaic.
    monkeypatch.setattr(region_psfs, "_WHOLE_PSF_PIXELS", 0)
    img_xds, products, timing_df, residual_image = _setup(
        _measurement_sets((0, 0), basis), basis=basis
    )
    psf_xds = products["deconvolve_params"]["region_psf_xds"]
    assert timing_df.T_region_psf.item() > 0.0
    assert "normalization_with_margin_xds" not in products
    np.testing.assert_array_equal(
        psf_xds.SQUARE_PIXELS,
        [(0, 24, 0, 28), (0, 24, 28, 56), (24, 48, 0, 28), (24, 48, 28, 56)],
    )
    np.testing.assert_array_equal(psf_xds.REGION_OF_SQUARE, [range(4)] * 2)
    # One level for all regions and Stokes parameters.
    side_lobe = psf_xds.MAX_SIDELOBE_POINT_SPREAD_FUNCTION
    np.testing.assert_array_equal(
        img_xds.MAX_SIDELOBE_ALL_REGIONS,
        np.repeat(side_lobe.max("region").values[..., None], 4, axis=-1),
    )

    # An application counts their bytes before the run: three regions, or the reach of a
    # wider clean beam, but no two pixels of the image are 60 apart.
    assert psf_xds.POINT_SPREAD_FUNCTION.shape == (1, 2, 4, 3 * 24, 3 * 28)
    beam_radius = products["gcf_xds"].radius.values[-1]
    pointing_lm = (PIXELS - np.array(IMAGE_SIZE) // 2) * [-field.CELL, field.CELL]
    for major, window in ((6.0, (72, 84)), (6.5, (78, 84)), (10.0, (96, 112))):
        arguments = REGION_SIZE, beam_radius, pointing_lm, major
        n_bytes = 4 * np.prod(window) * 4  # four regions, single precision
        assert region_psfs.region_psf_bytes(img_xds, *arguments) == (n_bytes, window)
    # A small mosaic keeps the whole PSFs, whatever its clean beam.
    monkeypatch.setattr(region_psfs, "_WHOLE_PSF_PIXELS", 4 * 96 * 112)
    arguments = REGION_SIZE, beam_radius, pointing_lm, 6.0
    whole = 4 * 96 * 112 * 4, (96, 112)
    assert region_psfs.region_psf_bytes(img_xds, *arguments) == whole
    monkeypatch.setattr(region_psfs, "_WHOLE_PSF_PIXELS", 4 * 96 * 112 - 1)
    assert region_psfs.region_psf_bytes(img_xds, *arguments)[1] == (72, 84)

    # The fit sees a square there, which gives other lobes than the whole window.
    names = {"region": "polarization", "l_window": "l", "m_window": "m"}
    fit_xds = psf_xds.rename(names)
    group = {"point_spread_function": "POINT_SPREAD_FUNCTION"}
    fit_xds.attrs["data_groups"] = {"psf": group}
    point_spread_function_gaussian_fit(fit_xds, "psf", "psf", fitting_method="casa")
    np.testing.assert_allclose(
        side_lobe, fit_xds.MAX_SIDELOBE_POINT_SPREAD_FUNCTION, rtol=3e-3
    )

    # A larger image with the same pixels shows the places beside the first one.
    n_beside = 28
    image_size = np.array(IMAGE_SIZE) + 2 * n_beside
    of_larger_image = _setup(
        _measurement_sets((0, 0), basis),
        image_size=image_size.tolist(),
        basis=basis,
        psf_region_size=None,
    )[-1]
    half = np.array([psf_xds.sizes["l_window"], psf_xds.sizes["m_window"]]) // 2
    for channel, region in ((0, 0), (1, 3)):
        place = psf_xds.REGION_CENTER_PIXEL.values[channel, region]
        data = _measurement_sets(place, basis)
        whole = residual_image(data)[channel]
        whole /= whole[tuple(place)]
        # The PSF has no part of the cross-hands: here they are the leakage of the beams.
        for ms_xdt in data:
            ms_xdt.VISIBILITY[..., 1:3] = 0.0
        image = of_larger_image(data)[channel]
        image /= image[tuple(place + n_beside)]
        # They add the square of a leakage of 6 %. At the edge of the first image also the
        # splines of its primary beam are different.
        inside = image[n_beside:-n_beside, n_beside:-n_beside]
        assert 1e-4 < np.abs(whole - inside).max() < 2e-3

        psf = psf_xds.POINT_SPREAD_FUNCTION.values[0, channel, region]
        first = place + n_beside - half
        pixels = np.argwhere(psf != 0.0)
        assert len(pixels) > 4000
        # Without XY and YX the gridder does not turn XX and YY to the axes of the image.
        np.testing.assert_allclose(
            psf[tuple(pixels.T)], image[tuple((pixels + first).T)], rtol=0, atol=atol
        )
        # No source in the region needs the other pixels for a pixel of the image.
        first_in_region, after_region = (
            psf_xds.SQUARE_PIXELS.values[region].reshape(2, 2).T
        )
        reach = pixels.min(axis=0), pixels.max(axis=0) + 1
        np.testing.assert_array_equal(
            reach[0], half - np.minimum(half, after_region - 1)
        )
        np.testing.assert_array_equal(
            reach[1], half + np.minimum(half, IMAGE_SIZE - first_in_region)
        )


def test_the_places_of_the_sources_and_the_squares_without_a_beam(monkeypatch):
    """With a primary beam made by hand for squares of 16 x 14 pixels. Its best place, where
    it is 1, is not in the image. The second channel has no clean beam: its fit failed."""
    primary_beam = np.zeros((2, *IMAGE_SIZE), np.float32)
    primary_beam[0, 2:7, 3:10] = 0.6
    # The mean place, with the primary beam as the weight, is in row 27.
    primary_beam[0, 18, 16], primary_beam[0, 30, 16] = 0.2, 0.6
    # Next to this place, but below the default of primary_beam_limit.
    primary_beam[0, 27, 17] = 0.04
    primary_beam[1, 8:13, 3:10] = 0.6
    make_psfs = region_psfs.make_region_point_spread_functions
    monkeypatch.setattr(region_psfs, "_WHOLE_PSF_PIXELS", 0)

    def with_this_beam(ps_xdt, img_xds, *args, **kwargs):
        img_xds = img_xds.copy()
        shape = img_xds.PRIMARY_BEAM.shape
        values = np.broadcast_to(primary_beam[None, :, None], shape)
        img_xds["PRIMARY_BEAM"] = img_xds.PRIMARY_BEAM.copy(data=values)
        name = "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
        img_xds[name] = img_xds[name].where(img_xds.frequency == FREQUENCY[0])
        return make_psfs(ps_xdt, img_xds, *args, **kwargs)

    monkeypatch.setattr(
        region_psfs, "make_region_point_spread_functions", with_this_beam
    )
    ms_xdt = _measurement_sets((0, 0))
    img_xds, products, _, _ = _setup(ms_xdt, psf_region_size=5.4 * field.ARCMIN)
    psf_xds = products["deconvolve_params"]["region_psf_xds"]
    # Three regions reach 24 x 21 pixels, and the PSF 8 major axes of the clean beam.
    major = img_xds.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values[0, 0, 0, 0]
    for axis in ("l_window", "m_window"):
        reach = abs(psf_xds[axis].values[0])
        assert 24 * field.CELL < 8 * major <= reach < 8 * major + field.CELL
    # Without a clean beam it reaches as far as the three regions.
    pixels = np.argwhere(psf_xds.POINT_SPREAD_FUNCTION.values[0, 1, 0])
    half = np.array([psf_xds.sizes["l_window"], psf_xds.sizes["m_window"]]) // 2
    np.testing.assert_array_equal(pixels.max(axis=0) - half, (24 - 1, 21 - 1))
    np.testing.assert_array_equal(
        psf_xds.REGION_CENTER_PIXEL, [[(4, 6), (30, 16)], [(10, 6), (-1, -1)]]
    )
    np.testing.assert_array_equal(
        psf_xds.REGION_OF_SQUARE, [[0, 0, 0, 1] + 8 * [1], 12 * [0]]
    )
    peak = psf_xds.POINT_SPREAD_FUNCTION.sel(l_window=0.0, m_window=0.0).values[0]
    np.testing.assert_array_equal(peak, [[1.0, 1.0], [1.0, 0.0]])
    assert psf_xds.MAX_SIDELOBE_POINT_SPREAD_FUNCTION.values[0, 1, 1] == 0.0

    with pytest.raises(ValueError, match="psf_region_size must be at least one pixel"):
        _setup(ms_xdt, psf_region_size=0.9 * field.CELL)


@pytest.mark.parametrize(
    "pixel", [(150, 100), (3, 160), (298, 170), (150, 2), (140, 318)]
)
def test_the_side_lobe_of_a_large_window(pixel):
    """One in the middle, where the main lobe is subtracted, and one in each part beside."""
    l, m = np.ogrid[-150:150, -160:160]
    psf = np.exp(-(l**2 + m**2) / 8.0)
    psf[pixel] = -0.3
    side_lobe = region_psfs._largest_side_lobe(psf, [-1e-5, 1e-5], "casa")
    assert side_lobe == pytest.approx(0.3, abs=1e-6)
