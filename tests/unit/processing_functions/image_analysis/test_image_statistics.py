"""Unit tests for ``image_statistics.image_residual_entropy`` and ``get_image_masksum``.

The entropy of Homan, Roth and Pushkarev (2024, AJ 167, 11) is computed from
the fractions of the pixels of a plane in cells of (spatial bin, flux bin),
the flux taken in units of the RMS of the plane.
"""

import tracemalloc

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.image_analysis import image_statistics
from astroviper.processing_functions.image_analysis.image_statistics import (
    get_image_masksum,
    image_residual_entropy,
)

DIMS = ("time", "frequency", "polarization", "l", "m")


def _img_xds(residual, mask=None):
    residual = np.asarray(residual, dtype=float)
    while residual.ndim < 5:
        residual = residual[None]
    img_xds = xr.Dataset({"SKY_RESIDUAL": (DIMS, residual)})
    data_group = {"sky": "SKY_RESIDUAL"}
    if mask is not None:
        mask = np.broadcast_to(np.asarray(mask, dtype=bool), residual.shape).copy()
        img_xds["MASK"] = (DIMS, mask)
        data_group["mask"] = "MASK"
    img_xds.attrs["data_groups"] = {"residual": data_group}
    return img_xds


def _direct_entropy(plane, spatial_bins=7, flux_bins=10, edge=None):
    """The definition, written down without any blocks. ``edge`` is the
    outermost flux bin, for values that lie beyond it."""
    n_l, n_m = plane.shape
    rms = np.sqrt(np.mean(plane**2))
    flux = np.floor(plane / rms * flux_bins).astype(np.int64)
    if edge is not None:
        flux = np.clip(flux, -edge, edge - 1)
    flux -= flux.min()
    cell = (np.arange(n_l) * spatial_bins // n_l)[:, None] * spatial_bins + (
        np.arange(n_m) * spatial_bins // n_m
    )[None, :]
    counts = np.bincount((cell * (flux.max() + 1) + flux).ravel())
    fraction = counts[counts > 0] / plane.size
    return float(-(fraction * np.log(fraction)).sum())


def _with_primary_beam(img_xds, method):
    """The image with a primary beam that is 0 beyond a circle, and which pixels it reaches."""
    n_l, n_m = img_xds.sizes["l"], img_xds.sizes["m"]
    r = np.hypot(np.arange(n_l)[:, None] - n_l // 2, np.arange(n_m) - n_m // 2)
    beam = np.maximum(0.0, 1 - (r / (0.4 * n_l)) ** 2)
    attrs = {"method": method}
    values = np.broadcast_to(beam, img_xds.SKY_RESIDUAL.shape)
    img_xds["PRIMARY_BEAM"] = (DIMS, values, attrs)
    img_xds.attrs["data_groups"]["residual"]["primary_beam"] = "PRIMARY_BEAM"
    return beam


def test_noise_has_the_entropy_of_a_gaussian_in_every_spatial_bin():
    # Gaussian noise in flux bins 0.1 sigma wide carries
    # 0.5 * ln(2 pi e) - ln(0.1) = 3.7215, the 49 spatial bins add ln(49).
    rng = np.random.default_rng(1)
    entropy, snr = image_residual_entropy(
        _img_xds(rng.standard_normal((1400, 1400))), "residual"
    )
    expected = np.log(49) + 0.5 * np.log(2 * np.pi * np.e) - np.log(0.1)
    assert entropy.shape == snr.shape == (1, 1, 1)
    assert entropy.item() == pytest.approx(expected, abs=0.01)
    assert 4.0 < snr.item() < 6.0


def test_matches_the_definition():
    rng = np.random.default_rng(2)
    plane = rng.standard_normal((250, 250))
    plane[100:140, 60:90] *= 0.3  # a region cleaned below its surroundings
    entropy, _ = image_residual_entropy(_img_xds(plane), "residual")
    assert entropy.item() == pytest.approx(_direct_entropy(plane), rel=0, abs=1e-12)
    for spatial_bins, flux_bins in ((1, 10), (5, 4), (12, 25)):
        entropy, _ = image_residual_entropy(
            _img_xds(plane), "residual", spatial_bins, flux_bins
        )
        assert entropy.item() == pytest.approx(
            _direct_entropy(plane, spatial_bins, flux_bins), rel=0, abs=1e-12
        )


def test_image_of_several_blocks_matches_the_definition():
    # 1300 columns: the histogram is filled in blocks of 806 rows
    rng = np.random.default_rng(3)
    plane = rng.standard_normal((1500, 1300))
    entropy, _ = image_residual_entropy(_img_xds(plane), "residual")
    assert entropy.item() == pytest.approx(_direct_entropy(plane), rel=0, abs=1e-12)


def test_structure_lowers_the_entropy():
    # The same pixel values, sorted: the flux distribution is unchanged, but
    # every spatial bin now holds a narrow range of fluxes.
    rng = np.random.default_rng(4)
    plane = rng.standard_normal((256, 256))
    ordered = np.sort(plane, axis=None).reshape(plane.shape)
    noise, _ = image_residual_entropy(_img_xds(plane), "residual")
    structure, _ = image_residual_entropy(_img_xds(ordered), "residual")
    without_space, _ = image_residual_entropy(_img_xds(plane), "residual", 1)
    without_space_ordered, _ = image_residual_entropy(_img_xds(ordered), "residual", 1)
    assert structure.item() < noise.item() - 1.0
    assert without_space.item() == pytest.approx(without_space_ordered.item())


def test_region_cleaned_below_its_surroundings_lowers_the_entropy():
    rng = np.random.default_rng(5)
    plane = rng.standard_normal((256, 256))
    noise, _ = image_residual_entropy(_img_xds(plane), "residual")
    cleaned = plane.copy()
    cleaned[64:192, 64:192] *= 0.5
    over_cleaned, _ = image_residual_entropy(_img_xds(cleaned), "residual")
    assert over_cleaned.item() < noise.item() - 0.05


def test_scale_of_the_image_does_not_matter():
    rng = np.random.default_rng(6)
    plane = rng.standard_normal((128, 128))
    one, snr_one = image_residual_entropy(_img_xds(plane), "residual")
    other, snr_other = image_residual_entropy(_img_xds(1e-4 * plane), "residual")
    assert other.item() == pytest.approx(one.item(), abs=1e-12)
    assert snr_other.item() == pytest.approx(snr_one.item(), rel=1e-12)


def test_full_dimensionality_and_planes_are_independent():
    rng = np.random.default_rng(7)
    cube = rng.standard_normal((2, 3, 4, 64, 64))
    cube[1, 2, 3] *= np.linspace(0.2, 1.0, 64)[:, None]
    entropy, snr = image_residual_entropy(_img_xds(cube), "residual")
    assert entropy.shape == snr.shape == (2, 3, 4)
    for index in np.ndindex(2, 3, 4):
        assert entropy[index] == pytest.approx(_direct_entropy(cube[index]), abs=1e-12)
    assert entropy[1, 2, 3] < entropy[:1].min()


def test_strong_peak_gives_no_entropy():
    rng = np.random.default_rng(8)
    plane = rng.standard_normal((128, 128))
    plane[40, 50] = -30.0
    entropy, snr = image_residual_entropy(_img_xds(plane), "residual")
    assert np.isnan(entropy.item())
    assert snr.item() == pytest.approx(30.0 / np.sqrt(np.mean(plane**2)))
    # a higher limit lets the plane in
    entropy, _ = image_residual_entropy(_img_xds(plane), "residual", max_snr=40.0)
    assert entropy.item() == pytest.approx(_direct_entropy(plane), abs=1e-12)


def test_peak_is_searched_inside_the_mask():
    rng = np.random.default_rng(9)
    plane = rng.standard_normal((128, 128))
    plane[5, 5] = 30.0  # outside the mask
    mask = np.zeros((128, 128), dtype=bool)
    mask[32:96, 32:96] = True
    entropy, snr = image_residual_entropy(_img_xds(plane, mask), "residual")
    rms = np.sqrt(np.mean(plane**2))
    assert snr.item() == pytest.approx(np.abs(plane[mask]).max() / rms)
    assert snr.item() < 6.0
    # the entropy itself covers the whole plane; the pixel far beyond
    # 2 * max_snr = 12 times the RMS is counted in the outermost flux bin
    assert plane[5, 5] > 12 * rms
    assert entropy.item() == pytest.approx(_direct_entropy(plane, edge=120), abs=1e-12)
    # without a mask the strong pixel is the peak
    entropy, snr = image_residual_entropy(_img_xds(plane), "residual")
    assert snr.item() == pytest.approx(30.0 / rms)
    assert np.isnan(entropy.item())
    # a mask given as an argument takes the place of the data group's
    given = np.broadcast_to(mask, (1, 1, 1, 128, 128))
    masked = image_residual_entropy(_img_xds(plane, mask), "residual")
    for img_xds in (_img_xds(plane), _img_xds(plane, ~mask)):
        got = image_residual_entropy(img_xds, "residual", mask=given)
        np.testing.assert_array_equal(got, masked)


def test_histogram_stays_small_for_any_limit():
    # A limit of 1e9 on the ratio of peak to RMS would ask for 2e10 flux bins
    # per spatial bin; the histogram is capped instead and the entropy of a
    # noise image is not affected.
    rng = np.random.default_rng(13)
    plane = rng.standard_normal((128, 128))
    plane[3, 3] = 1e4
    entropy, snr = image_residual_entropy(_img_xds(plane), "residual", max_snr=1e9)
    rms = np.sqrt(np.mean(plane**2))
    assert snr.item() == pytest.approx(1e4 / rms)
    edge = image_statistics.MAX_ENTROPY_CELLS // (2 * 49)
    assert entropy.item() == pytest.approx(_direct_entropy(plane, edge=edge), abs=1e-12)
    # very many spatial bins: fewer flux bins, still a number
    entropy, _ = image_residual_entropy(
        _img_xds(plane), "residual", spatial_bins=128, flux_bins=1000, max_snr=1e9
    )
    assert np.isfinite(entropy.item())


def test_pixels_that_are_not_finite_are_left_out():
    rng = np.random.default_rng(10)
    plane = rng.standard_normal((128, 128))
    holes = plane.copy()
    holes[:, :16] = np.nan
    holes[3, 40] = np.inf
    entropy, snr = image_residual_entropy(_img_xds(holes), "residual")
    finite = np.isfinite(holes)
    rms = np.sqrt(np.mean(holes[finite] ** 2))
    assert snr.item() == pytest.approx(np.abs(holes[finite]).max() / rms)
    assert np.isfinite(entropy.item())
    assert 6.5 < entropy.item() < 7.6


def test_plane_without_signal_gives_no_number():
    cube = np.zeros((1, 1, 3, 32, 32))
    cube[0, 0, 1] = np.nan
    cube[0, 0, 2] = np.random.default_rng(11).standard_normal((32, 32))
    entropy, snr = image_residual_entropy(_img_xds(cube), "residual")
    assert np.isnan(entropy[0, 0, :2]).all() and np.isnan(snr[0, 0, :2]).all()
    assert np.isfinite(entropy[0, 0, 2]) and np.isfinite(snr[0, 0, 2])


def test_single_precision_image():
    rng = np.random.default_rng(12)
    plane = rng.standard_normal((128, 128)).astype(np.float32)
    img_xds = xr.Dataset({"SKY_RESIDUAL": (DIMS, plane[None, None, None])})
    img_xds.attrs["data_groups"] = {"residual": {"sky": "SKY_RESIDUAL"}}
    entropy, _ = image_residual_entropy(img_xds, "residual")
    assert entropy.item() == pytest.approx(
        _direct_entropy(plane.astype(float)), abs=1e-3
    )


def test_the_entropy_of_an_image_that_is_empty_where_no_beam_reaches():
    """That of an image whose empty pixels are missing. With them the noise comes out so
    small that the image does not count as noise."""
    plane = np.random.default_rng(9).standard_normal((240, 250))
    img_xds = _img_xds(plane)
    beam = _with_primary_beam(img_xds, "weight_matrix")
    img_xds.SKY_RESIDUAL.values[..., beam == 0] = 0.0
    found = image_residual_entropy(img_xds, "residual", primary_beam_limit=0.3)
    missing = _img_xds(np.where(beam >= 0.3, plane, np.nan))
    np.testing.assert_equal(found, image_residual_entropy(missing, "residual"))
    assert np.isfinite(found[0]).all()
    img_xds.PRIMARY_BEAM.attrs["method"] = "airy_disk"
    found = image_residual_entropy(img_xds, "residual", primary_beam_limit=0.3)
    everywhere = _img_xds(img_xds.SKY_RESIDUAL.values)
    np.testing.assert_equal(found, image_residual_entropy(everywhere, "residual"))
    assert np.isnan(found[0]).all()


def test_threads_do_not_change_a_bit_of_the_entropy():
    """The sum of the squares has the order of its three blocks of rows."""
    rng = np.random.default_rng(14)
    cube = rng.standard_normal((1, 1, 2, 1500, 1500)).astype(np.float32)
    cube[0, 0, 0, 100:900, ::7] = np.nan
    mask = rng.random(cube.shape) < 0.3
    img_xds = _img_xds(cube, mask).astype(np.float32)
    img_xds.attrs["data_groups"] = {"residual": {"sky": "SKY_RESIDUAL", "mask": "MASK"}}
    expected = image_residual_entropy(img_xds, "residual")
    direct = _direct_entropy(cube[0, 0, 1].astype(float))
    assert expected[0][0, 0, 1] == pytest.approx(direct, abs=1e-12)
    assert np.isfinite(expected).all()
    for threads in (2, 5):
        found = image_residual_entropy(
            img_xds, "residual", processing_function_threads=threads
        )
        np.testing.assert_array_equal(found, expected)


def test_threads_that_work_ahead_keep_few_results():
    started, taken, most = [], [], 0

    def work(number):
        started.append(number)
        return number

    for number in image_statistics._in_turn(work, range(40), 3):
        most = max(most, len(started) - len(taken))
        taken.append(number)
    assert taken == list(range(40))
    assert most <= 4  # the one that is used and three ahead


class TestResidualStatistics:
    """plane_residual_statistics, cube_residual_statistics, cube_flux_by_sign."""

    @staticmethod
    def _plane():
        rng = np.random.default_rng(3)
        plane = rng.normal(size=(300, 400))
        plane[5, 7] = np.nan
        mask = np.zeros(plane.shape, dtype=bool)
        mask[40:200, 60:300] = True
        return plane, mask

    def test_matches_numpy_and_scipy(self):
        from scipy import stats

        from astroviper.processing_functions.image_analysis.image_statistics import (
            plane_residual_statistics,
        )

        plane, mask = self._plane()
        result = plane_residual_statistics(plane, mask)
        finite = np.isfinite(plane)
        inside, outside = plane[mask & finite], plane[~mask & finite]
        assert result["rms_in_mask"] == pytest.approx(np.sqrt(np.mean(inside**2)))
        assert result["rms_outside_mask"] == pytest.approx(np.sqrt(np.mean(outside**2)))
        assert result["max_in_mask"] == inside.max()
        assert result["min_in_mask"] == inside.min()
        assert result["skew_in_mask"] == pytest.approx(stats.skew(inside))
        assert result["excess_kurtosis_in_mask"] == pytest.approx(
            stats.kurtosis(inside)
        )
        # every pixel outside the mask: the plane is below MAD_SAMPLES
        assert result["mad_rms_outside_mask"] == pytest.approx(
            1.4826 * np.median(np.abs(outside - np.median(outside)))
        )

    def test_without_a_mask_every_pixel_is_inside(self):
        from astroviper.processing_functions.image_analysis.image_statistics import (
            plane_residual_statistics,
        )

        plane, _ = self._plane()
        result = plane_residual_statistics(plane)
        assert result["rms_in_mask"] == pytest.approx(np.sqrt(np.nanmean(plane**2)))
        assert np.isnan(result["rms_outside_mask"])
        assert np.isnan(result["mad_rms_outside_mask"])

    def test_a_plane_that_is_empty_where_no_beam_reaches(self):
        """The statistics of a plane whose empty pixels are missing, with every number of
        samples for the median."""
        plane, mask = self._plane()
        beam = _with_primary_beam(_img_xds(plane), "weight_matrix")
        missing = np.where(beam >= 0.2, plane, np.nan)
        for of_mask in (mask, None):
            found = image_statistics.plane_residual_statistics(
                np.where(beam > 0, plane, 0.0), of_mask, 1, beam, 0.2
            )
            expected = image_statistics.plane_residual_statistics(missing, of_mask)
            np.testing.assert_equal(found, expected)
        cube = np.stack([plane, -2 * plane])[:, None]
        beams = np.broadcast_to(beam, cube.shape)
        found = image_statistics.cube_residual_statistics(cube, None, 2, beams, 0.2)
        assert found["rms_in_mask"][0, 0] == expected["rms_in_mask"]

    def test_threads_change_no_bit(self):
        """A plane of several blocks of rows, whose sums always have the same order. In all of
        them only the pixels that a primary beam reaches count."""
        plane, mask = self._plane()
        beam = _with_primary_beam(_img_xds(plane), "weight_matrix")
        plane, mask, beam = (np.tile(array, (3, 3)) for array in (plane, mask, beam))
        plane = plane.astype(np.float32)
        assert plane.size > 4 * image_statistics.SCAN_BLOCK_ELEMENTS
        statistics_of = image_statistics.plane_residual_statistics
        expected = statistics_of(plane, mask)
        assert statistics_of(plane, mask, 3) == expected
        with_beam = statistics_of(plane, mask, 3, beam, 0.2)
        assert with_beam == statistics_of(np.where(beam >= 0.2, plane, np.nan), mask)
        assert with_beam != expected
        assert image_statistics.plane_peak_abs_signed(plane, mask, 3) == (
            image_statistics.plane_peak_abs_signed(plane, mask)
        )

    def test_cube_and_flux_by_sign(self):
        from astroviper.processing_functions.image_analysis.image_statistics import (
            RESIDUAL_STATISTICS,
            cube_flux_by_sign,
            cube_residual_statistics,
            plane_residual_statistics,
        )

        plane, mask = self._plane()
        cube = np.stack([plane, -2 * plane])[:, None]
        masks = np.broadcast_to(mask, cube.shape)
        result = cube_residual_statistics(cube, masks, processing_function_threads=2)
        assert set(result) == set(RESIDUAL_STATISTICS)
        for index in np.ndindex(cube.shape[:-2]):
            expected = plane_residual_statistics(cube[index], masks[index])
            for name, value in expected.items():
                assert result[name][index] == value
        positive, negative = cube_flux_by_sign(
            np.nan_to_num(cube), processing_function_threads=2
        )
        values = np.nan_to_num(plane)
        assert positive[0, 0] == pytest.approx(values[values > 0].sum())
        assert negative[1, 0] == pytest.approx(-2 * values[values > 0].sum())

    @pytest.mark.parametrize("planes", [(), (1,)])
    def test_flux_by_sign_of_one_plane(self, planes):
        """Without another axis, as MT-MFS has it, and as the only one of a cube."""
        from astroviper.processing_functions.image_analysis.image_statistics import (
            cube_flux_by_sign,
        )

        cube = np.full((*planes, 4, 5), -0.5)
        cube[..., 1, 2:4] = 1.5, 2.0
        positive, negative = cube_flux_by_sign(cube, processing_function_threads=2)
        assert positive.shape == negative.shape == planes
        assert positive == 3.5 and negative == -0.5 * 18


@pytest.mark.parametrize("dtype", ["bool", "float32"])
def test_the_sum_of_a_mask_takes_no_copy_of_it(dtype):
    """A pixel that is NaN in a mask of numbers counts as 0."""
    mask = np.zeros((1, 1, 2, 900, 1000), dtype)
    mask[0, 0, 0, 10:12] = 1
    mask[0, 0, 1, :, 7] = 1
    img_xds = _img_xds(np.zeros(mask.shape)).assign(MASK=(DIMS, mask))
    img_xds.attrs["data_groups"]["residual"]["mask"] = "MASK"
    get_image_masksum(img_xds, "residual")  # what xarray loads at its first sum
    tracemalloc.start()
    mask_sum = get_image_masksum(img_xds, "residual")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    np.testing.assert_array_equal(mask_sum, [[[2000, 900]]])
    assert peak < 0.1 * mask.nbytes
    if dtype == "float32":
        mask[0, 0, 1, 5, 7] = np.nan
        mask_sum = get_image_masksum(img_xds, "residual")
        np.testing.assert_array_equal(mask_sum, [[[2000, 899]]])
