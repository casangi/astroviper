"""Block wise plane statistics: the same numbers as the whole plane formulas,
without a copy of the plane."""

import tracemalloc

import numpy as np
import pytest

from astroviper.processing_functions.image_analysis import image_statistics as imgstats
from astroviper.processing_functions.imaging.model_update.deconvolve import (
    _hogbom_peak_cube,
)


def _reference_peak_abs_signed(plane, mask=None):
    """The formula the helper replaces."""
    if mask is None:
        absvals = np.abs(plane)
    else:
        valid = mask > 0.5
        if not np.any(valid):
            return float("nan")
        absvals = np.where(valid, np.abs(plane), np.nan)
    if np.all(np.isnan(absvals)):
        return float("nan")
    return float(plane[np.unravel_index(np.nanargmax(absvals), absvals.shape)])


@pytest.fixture
def plane():
    rng = np.random.default_rng(3)
    # more rows than one block holds, so that several blocks are scanned
    plane = rng.standard_normal((2100, 600))
    plane[1500, 17] = -9.0  # the absolute peak is negative
    plane[100, 5] = 8.5
    return plane


@pytest.fixture
def mask(plane):
    rng = np.random.default_rng(4)
    mask = rng.random(plane.shape) > 0.3
    mask[1500, 17] = False  # the absolute peak is masked
    return mask


class TestPeakAbsSigned:
    def test_matches_the_whole_plane_formula(self, plane, mask):
        assert imgstats.plane_peak_abs_signed(plane) == _reference_peak_abs_signed(
            plane
        )
        assert imgstats.plane_peak_abs_signed(plane) == -9.0
        assert imgstats.plane_peak_abs_signed(
            plane, mask
        ) == _reference_peak_abs_signed(plane, mask)

    def test_first_of_equal_peaks_wins(self):
        plane = np.zeros((5000, 3))
        plane[4000, 1] = 2.0
        plane[10, 2] = -2.0
        assert imgstats.plane_peak_abs_signed(plane) == -2.0

    def test_nan_pixels_are_ignored(self, plane):
        plane[0, 0] = np.nan
        plane[1500, 17] = np.nan
        assert imgstats.plane_peak_abs_signed(plane) == 8.5
        assert np.isnan(imgstats.plane_peak_abs_signed(np.full((4, 4), np.nan)))

    def test_fully_masked_plane_gives_nan(self, plane):
        assert np.isnan(imgstats.plane_peak_abs_signed(plane, np.zeros_like(plane)))

    def test_single_precision_and_float_masks(self, plane, mask):
        plane32 = plane.astype(np.float32)
        expected = _reference_peak_abs_signed(plane32, mask.astype(np.float32))
        assert (
            imgstats.plane_peak_abs_signed(plane32, mask.astype(np.float32)) == expected
        )


class TestPlaneMedian:
    def test_has_the_bits_of_numpy(self, plane, mask):
        """The middle values are found also where the sample of the plane misses them: it takes
        every fourth row and column."""
        plane[::3, 7] = np.nan
        steep = np.sort(plane, axis=None).reshape(plane.shape)
        sample_is_low, sample_is_high = plane.copy(), plane.copy()
        sample_is_low[::4, ::4] = -20.0
        sample_is_high[::4, ::4] = 20.0
        equal = np.round(plane)
        few = np.zeros_like(mask)
        few[1000, :9] = True
        for values in (plane, steep, sample_is_low, sample_is_high, equal):
            for dtype in (np.float32, np.float64):
                of_type = values.astype(dtype)
                for selected in (None, mask, few):
                    used = ~np.isnan(of_type)
                    if selected is not None:
                        used &= selected
                    median = np.median(of_type[used])
                    distances = np.abs(of_type[used] - float(median))
                    for threads in (1, 3):
                        assert (
                            imgstats.plane_median(
                                of_type, selected, processing_function_threads=threads
                            )
                            == median
                        )
                        assert imgstats.plane_median(
                            of_type,
                            selected,
                            float(median),
                            processing_function_threads=threads,
                        ) == np.median(distances)

    def test_precision_of_the_result(self):
        """The two middle pixels are neighbouring numbers in single precision."""
        plane = np.ones((1000, 1000), dtype=np.float32)
        plane[::2] = 1 + 2**-23
        assert imgstats.plane_median(plane) == np.median(plane) == 1.0
        assert imgstats.plane_median(plane, dtype=np.float64) == 1 + 2**-24

    def test_no_pixel_and_a_small_plane(self, plane):
        assert np.isnan(imgstats.plane_median(plane, np.zeros(plane.shape, bool)))
        assert np.isnan(imgstats.plane_median(np.full((3, 2), np.nan)))
        assert imgstats.plane_median(plane[:3, :3]) == np.median(plane[:3, :3])

    def test_takes_no_copy_of_the_plane(self):
        plane = np.random.default_rng(8).standard_normal((3000, 3000), np.float32)
        tracemalloc.start()
        imgstats.plane_median(plane, None, imgstats.plane_median(plane))
        assert tracemalloc.get_traced_memory()[1] < 0.15 * plane.nbytes
        tracemalloc.stop()


class TestAbsMaxAndSum:
    def test_extrema(self, plane, mask):
        """The selected pixels are positive and the others are not, so a zero in the place of
        an unselected pixel would show."""
        plane = plane - 20.0
        plane[mask] += 40.0
        for threads in (1, 3):
            found = imgstats.plane_extrema(plane, mask, threads)
            assert found == (plane[mask].min(), plane[mask].max())
            assert found[0] > 0
            assert imgstats.plane_extrema(plane) == (plane.min(), plane.max())
        assert imgstats.plane_extrema(plane, np.zeros_like(mask)) == (np.inf, -np.inf)
        plane[7, 7] = np.nan
        assert np.isnan(imgstats.plane_extrema(plane)).all()

    def test_abs_max(self, plane):
        assert imgstats.plane_abs_max(plane) == np.abs(plane).max()
        plane[3, 3] = np.nan
        assert np.isnan(imgstats.plane_abs_max(plane))

    def test_abs_max_with_mask(self, plane, mask):
        mask[100, 5] = True
        expected = np.where(mask, np.abs(plane), 0.0).max()
        assert imgstats.plane_abs_max(plane, mask) == expected == 8.5
        plane[1500, 17] = np.nan  # not selected
        assert imgstats.plane_abs_max(plane, mask) == 8.5
        plane[2099, 599] = np.nan
        mask[2099, 599] = True  # selected, in the last block
        assert np.isnan(imgstats.plane_abs_max(plane, mask))
        few = np.zeros_like(mask)
        assert imgstats.plane_abs_max(plane, few) == 0.0
        few[[700, 1200], [1, 2]] = True  # no pixel in most of the blocks
        assert imgstats.plane_abs_max(plane, few) == np.abs(plane[few]).max()

    def test_abs_sum(self, plane):
        assert imgstats.plane_abs_sum(plane) == pytest.approx(
            np.abs(plane).sum(), rel=1e-12
        )

    def test_cube_plane_abs_max(self):
        rng = np.random.default_rng(5)
        cube = rng.standard_normal((1, 3, 2, 300, 4000))
        mask = rng.random(cube.shape) < 0.5
        mask[0, 1] = False
        cube[0, 2, 1, 299, 3999] = np.nan  # in the last block
        for used, of_planes in (
            (None, np.abs(cube).max(axis=(-2, -1))),
            (mask, np.where(mask, np.abs(cube), 0).max(axis=(-2, -1))),
        ):
            for threads in (1, 3):
                np.testing.assert_array_equal(
                    imgstats.cube_plane_abs_max(cube, used, threads), of_planes
                )


class TestHogbomPeakCube:
    def test_matches_the_whole_cube_formula(self):
        rng = np.random.default_rng(6)
        cube = rng.standard_normal((1, 2, 2, 700, 3000))
        mask = rng.random(cube.shape) > 0.2
        clean_box = (5, 2900, -1, 650)
        search = np.abs(cube[..., :650, 5:2900])
        expected = np.where(mask[..., :650, 5:2900], search, 0.0).max(axis=(-2, -1))
        np.testing.assert_array_equal(
            _hogbom_peak_cube(cube, mask, clean_box), expected
        )
        np.testing.assert_array_equal(
            _hogbom_peak_cube(cube, None, (-1, -1, -1, -1)),
            np.abs(cube).max(axis=(-2, -1)),
        )

    def test_fully_masked_plane_gives_zero(self):
        cube = np.ones((1, 1, 1, 10, 10))
        assert (
            _hogbom_peak_cube(cube, np.zeros(cube.shape, dtype=bool), (-1, -1, -1, -1))
            == 0.0
        )

    def test_nan_matches_the_whole_cube_formula(self):
        """A selected pixel that is not a number gives NaN; a search region
        without a selected pixel gives 0."""
        cube = np.ones((1, 4, 1, 6, 5))
        mask = np.ones(cube.shape, dtype=bool)
        cube[0, 0, 0, 2, 2] = np.nan  # selected
        cube[0, 1, 0, 2, 2] = np.nan
        mask[0, 1, 0, 2, 2] = False  # not selected
        cube[0, 1, 0, 0, 0] = np.nan  # outside the clean box
        cube[0, 2] = np.nan  # every selected pixel
        mask[0, 3] = False  # no selected pixel
        expected = np.where(mask, np.abs(cube), 0.0)[..., 1:, :].max(axis=(-2, -1))
        peak = _hogbom_peak_cube(cube, mask, (-1, -1, 1, -1))
        np.testing.assert_array_equal(peak, expected)
        np.testing.assert_array_equal(peak.ravel(), [np.nan, 1.0, np.nan, 0.0])


class TestNoPlaneSizedTemporaries:
    """Each helper allocates far less than the plane it scans."""

    @pytest.mark.parametrize(
        "call",
        [
            lambda plane, mask: imgstats.plane_peak_abs_signed(plane, mask),
            lambda plane, mask: imgstats.plane_peak_abs_signed(plane),
            lambda plane, mask: imgstats.plane_abs_max(plane),
            lambda plane, mask: imgstats.plane_abs_max(plane, mask),
            lambda plane, mask: imgstats.plane_abs_sum(plane),
            lambda plane, mask: _hogbom_peak_cube(
                plane[None, None, None], mask[None, None, None], (-1, -1, -1, -1)
            ),
        ],
    )
    def test_peak_allocation_below_a_tenth_of_the_plane(self, call):
        plane = np.random.default_rng(7).standard_normal((3000, 3000))  # 72 MB
        mask = plane > -1.0
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            call(plane, mask)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 0.1 * plane.nbytes, f"{peak / plane.nbytes:.2f} planes allocated"
