"""Unit tests for astroviper.processing_functions.image_analysis.make_auto_mask."""

import importlib
import math
import tracemalloc

import numpy as np
import pytest
import scipy.ndimage
import scipy.signal
import xarray as xr

from astroviper.processing_functions.image_analysis.make_auto_mask import (
    AUTO_MASK_DEFAULTS,
    _bounding_box,
    _grow,
    _location_and_noise,
    _plane_levels,
    _smooth_and_cut,
    auto_mask_bytes,
    make_auto_mask,
    prune,
)
from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    elliptical_gaussian_kernel,
)

PIXEL = 1e-6
N = 96
# Clean beam of 6 pixels: an area of 40.8 pixels, 12.2 at the default fraction.
BEAM = (6 * PIXEL, 6 * PIXEL, 0.0)


def noise_plane(seed=1, sigma=1.0, n=N):
    return np.random.default_rng(seed).normal(0.0, sigma, (n, n))


def gaussian(center, peak, fwhm=6.0, n=N):
    i, j = np.mgrid[:n, :n]
    distance = (i - center[0]) ** 2 + (j - center[1]) ** 2
    return peak * np.exp(-4 * math.log(2) * distance / fwhm**2)


def image(residual, beam=BEAM, sidelobe=0.05, primary_beam=None, mask=None):
    """Image of ``residual``, an ``(l, m)`` plane or the full five dimensions. The Stokes
    parameters are the first ones of I, Q, U and V."""
    residual = np.asarray(residual, dtype=float)
    if residual.ndim == 2:
        residual = residual[None, None, None]
    planes = residual.shape[:3]
    dims = ("time", "frequency", "polarization")
    group = {
        "sky": "SKY_RESIDUAL",
        "beam_fit_params_point_spread_function": "BEAM",
        "max_sidelobe_point_spread_function": "SIDELOBE",
    }
    xds = xr.Dataset(
        {
            "SKY_RESIDUAL": ((*dims, "l", "m"), residual),
            "BEAM": (
                (*dims, "beam_param"),
                np.broadcast_to(np.asarray(beam, dtype=float), (*planes, 3)),
            ),
            "SIDELOBE": (dims, np.full(planes, sidelobe)),
        },
        coords={
            "time": np.arange(planes[0]),
            "frequency": np.arange(planes[1]),
            "polarization": list("IQUV")[: planes[2]],
            "l": np.arange(residual.shape[3]) * PIXEL,
            "m": np.arange(residual.shape[4]) * PIXEL,
        },
    )
    if primary_beam is not None:
        xds["PRIMARY_BEAM"] = (
            (*dims, "l", "m"),
            np.broadcast_to(primary_beam, residual.shape),
        )
        group["primary_beam"] = "PRIMARY_BEAM"
    if mask is not None:
        xds["MASK"] = ((*dims, "l", "m"), np.broadcast_to(mask, residual.shape))
        group["mask"] = "MASK"
    xds.attrs["data_groups"] = {"residual": group}
    return xds


def plane_mask(xds):
    return xds.MASK.values[0, 0, 0]


def test_the_defaults_are_those_of_tclean():
    assert AUTO_MASK_DEFAULTS == {
        "sidelobe_threshold": 3.0,
        "noise_threshold": 5.0,
        "low_noise_threshold": 1.5,
        "negative_threshold": 0.0,
        "smooth_factor": 1.0,
        "min_beam_fraction": 0.3,
        "cut_threshold": 0.01,
        "grow_iterations": 75,
        "grow_prune": True,
        "min_percent_change": -1.0,
        "fast_noise": True,
    }


class TestConfiguration:
    def test_a_direct_call_is_checked(self):
        with pytest.raises(ValueError, match="Unknown auto_mask_params keys"):
            make_auto_mask(image(noise_plane()), {"noise": 5.0})
        with pytest.raises(ValueError, match="primary_beam_limit"):
            make_auto_mask(image(noise_plane()), {}, primary_beam_limit=2.0)

    def test_a_checked_call_is_not(self):
        make_auto_mask(image(noise_plane()), {"noise": 5.0}, input_checked=True)

    def test_the_parameters_given_are_not_changed(self):
        params = {"noise_threshold": 4.25}
        make_auto_mask(image(noise_plane()), params)
        assert params == {"noise_threshold": 4.25}


def test_the_noise_stays_inside_the_primary_beam():
    plane = noise_plane()
    plane[:, 48:] *= 20.0
    support = np.zeros_like(plane, dtype=bool)
    support[:, :48] = True
    previous = np.zeros_like(support)
    previous[:8, :8] = True
    for fast_noise in (True, False):
        _, noise = _location_and_noise(plane, support, previous, fast_noise)
        assert abs(noise - 1.0) < 0.1


class TestStatistics:
    def test_levels_set_by_the_sidelobes(self):
        params = {**AUTO_MASK_DEFAULTS, "negative_threshold": 4.0}
        *levels, noise_sets = _plane_levels(10.0, 0.1, 0.5, params, "I")
        assert levels == pytest.approx([3.0, 3.0, 3.0])
        assert not noise_sets

    def test_levels_set_by_the_noise(self):
        params = {**AUTO_MASK_DEFAULTS, "negative_threshold": 4.0}
        *levels, noise_sets = _plane_levels(10.0, 0.01, 1.0, params, "I")
        assert levels == pytest.approx([5.0, 1.5, 4.0])
        assert noise_sets

    @pytest.mark.parametrize(
        "given, stokes, expected",
        [(0.0, "Q", np.inf), (None, "I", np.inf), (None, "V", None)],
    )
    def test_level_of_the_negative_features(self, given, stokes, expected):
        params = {**AUTO_MASK_DEFAULTS, "negative_threshold": given}
        assert _plane_levels(10.0, 0.01, 1.0, params, stokes)[2] == expected

    def test_fast_noise_takes_every_pixel(self):
        plane = noise_plane() + gaussian((40, 40), 300.0, fwhm=14.0)
        support = np.ones_like(plane, dtype=bool)
        previous = np.zeros_like(support)
        fast = _location_and_noise(plane, support, previous, True)
        slow = _location_and_noise(plane, support, previous, False)
        assert slow[1] == pytest.approx(1.0, abs=0.1)
        assert fast[1] > 1.1 * slow[1]

    def test_noise_outside_the_mask(self):
        plane = noise_plane() + gaussian((40, 40), 300.0, fwhm=30.0)
        support = np.ones_like(plane, dtype=bool)
        previous = gaussian((40, 40), 1.0, fwhm=30.0) > 1e-3
        location, noise = _location_and_noise(plane, support, previous, False)
        outside = plane[~previous]
        assert location == pytest.approx(np.median(outside))
        assert noise == pytest.approx(1.0, abs=0.1)

    def test_a_full_mask_falls_back_to_chauvenet(self):
        plane = noise_plane()
        support = np.ones_like(plane, dtype=bool)
        location, noise = _location_and_noise(plane, support, support, False)
        assert noise == pytest.approx(1.0, abs=0.1)


def test_prune_counts_four_connected_pixels():
    mask = np.zeros((8, 8), dtype=bool)
    mask[1:3, 1:3] = True  # 4 pixels
    mask[5, 5] = mask[6, 6] = True  # 2 regions of 1 pixel, touching at a corner
    expected = np.zeros_like(mask)
    expected[1:3, 1:3] = True
    np.testing.assert_array_equal(prune(mask, 2), expected)
    np.testing.assert_array_equal(prune(mask, 4), expected)
    np.testing.assert_array_equal(prune(mask, 5), np.zeros_like(mask))
    np.testing.assert_array_equal(prune(mask, 1), mask)


def test_bounding_box():
    mask = np.zeros((10, 12), dtype=bool)
    mask[2:4, 5] = True
    assert _bounding_box(mask) == (slice(2, 4), slice(5, 6))
    assert _bounding_box(mask, 3) == (slice(0, 7), slice(2, 9))
    assert _bounding_box(mask, 20) == (slice(0, 10), slice(0, 12))


@pytest.mark.parametrize(
    "rows, columns",
    [
        (slice(40, 44), slice(50, 60)),
        (slice(0, 5), slice(0, 5)),
        (slice(N - 3, N), slice(10, N)),
        (slice(0, N), slice(0, N)),
    ],
)
def test_smoothing_the_box_of_the_mask_is_smoothing_the_plane(rows, columns):
    mask = np.zeros((N, N), dtype=bool)
    mask[rows, columns] = True
    mask[(rows.start + rows.stop) // 2, columns.start] = False
    kernel = elliptical_gaussian_kernel(37, 37, 6.0, 3.0, 0.5, np.float64)
    plane = scipy.signal.fftconvolve(mask.astype(np.float64), kernel, mode="same")
    np.testing.assert_array_equal(
        _smooth_and_cut(mask, kernel, 0.2), plane > 0.2 * plane.max()
    )


@pytest.mark.parametrize("threads", [1, 3])
def test_growth_in_boxes_is_growth_in_the_plane(threads):
    """Islands of a mask grow in boxes of their own, a dense mask in one part for each
    thread."""
    rng = np.random.default_rng(5)
    shape = (700, 900)
    for part_of_mask, part_of_constraint in ((1e-5, 0.7), (1e-3, 0.62), (0.3, 0.5)):
        mask = rng.random(shape) < part_of_mask
        mask[3, 5] = mask[-2, -1] = True
        constraint = rng.random(shape) < part_of_constraint
        constraint[mask] |= rng.random(np.count_nonzero(mask)) < 0.9
        expected = scipy.ndimage.binary_dilation(
            mask & constraint, iterations=20, mask=constraint
        )
        grown = _grow(mask, constraint, 20, threads)
        np.testing.assert_array_equal(grown, expected)
        assert grown.sum() > np.count_nonzero(mask & constraint)


def test_growth_goes_as_far_as_the_iterations():
    constraint = np.zeros((N, N), dtype=bool)
    constraint[40, 10:80] = True
    mask = np.zeros_like(constraint)
    mask[40, 30:32] = True
    mask[60, 60] = True  # outside the constraint, no seed
    expected = np.zeros_like(mask)
    expected[40, 25:37] = True
    np.testing.assert_array_equal(_grow(mask, constraint, 5), expected)


def test_prune_removes_only_the_pixels_of_a_region():
    mask = np.zeros((12, 12), dtype=bool)
    mask[1, 1:4] = mask[1:4, 3] = True  # 5 pixels in rows 1-3, columns 1-3
    mask[3:12, 1] = True  # 9 pixels, the tip (3, 1) inside that box
    expected = np.zeros_like(mask)
    expected[3:12, 1] = True
    np.testing.assert_array_equal(prune(mask, 6), expected)


def test_prune_from_the_list_of_the_pixels_removes_the_same_regions():
    """The masks of a large plane with few pixels, against the regions of its labels. A
    region ends with its row: the next pixel of the list is the first of the next row."""
    rng = np.random.default_rng(6)
    noise = scipy.ndimage.gaussian_filter(rng.standard_normal((900, 1100)), 1.5)
    noise /= noise.std()
    rows = np.zeros(noise.shape, dtype=bool)
    rows[5, -3:] = rows[6, :2] = rows[-1, -2:] = rows[:2, 0] = True
    for mask in (rows, noise > 2.2, noise > 3.0, np.asfortranarray(noise > 3.5)):
        assert 0 < mask.sum() < mask.size / 30
        labels, n_regions = scipy.ndimage.label(mask)
        n_pixels = np.bincount(labels.ravel())
        for limit in (2, 3, 9.5):
            expected = mask & (n_pixels >= limit)[labels]
            np.testing.assert_array_equal(prune(mask, limit), expected)
        assert n_regions > 3


@pytest.mark.parametrize("fast_noise", [True, False])
def test_the_threads_do_not_change_the_mask_of_a_large_plane(fast_noise):
    """The first mask and the next one, which grows. Median and noise against those of an
    array of the pixels."""
    rng = np.random.default_rng(7)
    shape = (1000, 1100)
    noise = scipy.ndimage.gaussian_filter(rng.standard_normal(shape), 2.0)
    noise /= noise.std()
    for row, column in rng.integers(20, 880, (25, 2)):
        noise[row - 9 : row + 10, column - 9 : column + 10] += gaussian(
            (9, 9), rng.uniform(4, 40), fwhm=5.0
        )[:19, :19]
    params = {"fast_noise": fast_noise, "low_noise_threshold": 2.0}
    masks = {}
    for threads in (1, 4):
        xds = image(noise, sidelobe=0.001)
        xds["SKY_RESIDUAL"] = xds.SKY_RESIDUAL.astype(np.float32)
        masks[threads] = []
        for _ in range(2):
            make_auto_mask(xds, params, processing_function_threads=threads)
            masks[threads].append(plane_mask(xds).copy())
    np.testing.assert_array_equal(masks[4], masks[1])
    first, second = masks[1]
    assert 25 * 10 < first.sum() < second.sum()

    support = np.ones(shape, dtype=bool)
    plane = noise.astype(np.float32)
    location, sigma = _location_and_noise(plane, support, first, fast_noise, 4)
    used = plane[support if fast_noise else ~first]
    assert location == np.median(used)
    assert sigma == 1.4826 * float(np.median(np.abs(used - float(location))))


class TestMaskOfOnePlane:
    def test_masks_a_source_and_no_noise(self):
        xds = image(noise_plane() + gaussian((40, 60), 50.0))
        stopped = make_auto_mask(xds, {})
        mask = plane_mask(xds)
        assert mask[40, 60]
        assert not mask[:20].any() and not mask[-20:].any()
        assert not stopped[0, 0, 0]
        assert xds.MASK.dims == xds.SKY_RESIDUAL.dims
        assert xds.attrs["data_groups"]["residual"]["mask"] == "MASK"
        assert xds.MASK.attrs["description"] == "Automatic deconvolution mask."

    def test_small_regions_are_pruned(self):
        plane = noise_plane() + gaussian((40, 60), 50.0)
        plane[10, 10] = 40.0
        xds = image(plane)
        make_auto_mask(xds, {})
        assert not plane_mask(xds)[10, 10]
        xds = image(plane)
        make_auto_mask(xds, {"min_beam_fraction": 0.0})
        assert plane_mask(xds)[10, 10]

    def test_smoothing_reaches_past_the_thresholded_pixels(self):
        plane = noise_plane() + gaussian((40, 60), 50.0)
        threshold = 5.0 * 1.4826 * np.median(np.abs(plane - np.median(plane)))
        xds = image(plane)
        make_auto_mask(xds, {})
        n_mask = np.count_nonzero(plane_mask(xds))
        assert n_mask > 3 * np.count_nonzero(plane > threshold)
        xds = image(plane)
        make_auto_mask(xds, {"cut_threshold": 0.5})
        assert np.count_nonzero(plane_mask(xds)) < n_mask

    def test_the_smoothing_kernel_follows_the_beam(self):
        beam = (12 * PIXEL, 4 * PIXEL, 0.6)
        plane = np.zeros((N, N))
        plane[48, 48] = 100.0
        xds = image(plane, beam=beam, sidelobe=0.0)
        make_auto_mask(xds, {"min_beam_fraction": 0.0, "cut_threshold": 0.2})
        kernel = elliptical_gaussian_kernel(N, N, 12.0, 4.0, 0.6, np.float64)
        np.testing.assert_array_equal(plane_mask(xds), kernel > 0.2)

    def test_smooth_factor_scales_the_kernel(self):
        beam = (12 * PIXEL, 4 * PIXEL, 0.6)
        plane = np.zeros((N, N))
        plane[48, 48] = 100.0
        xds = image(plane, beam=beam, sidelobe=0.0)
        make_auto_mask(
            xds, {"min_beam_fraction": 0.0, "cut_threshold": 0.2, "smooth_factor": 0.5}
        )
        kernel = elliptical_gaussian_kernel(N, N, 6.0, 2.0, 0.6, np.float64)
        np.testing.assert_array_equal(plane_mask(xds), kernel > 0.2)

    def test_nothing_above_the_threshold_gives_an_empty_mask(self):
        xds = image(noise_plane())
        make_auto_mask(xds, {"noise_threshold": 50.0})
        assert not plane_mask(xds).any()

    @pytest.mark.parametrize("inside, outside", [(1.0, 0.1), (0.5, 0.15)])
    def test_primary_beam_limit_bounds_mask_and_peak(self, inside, outside):
        primary_beam = np.full((N, N), inside)
        primary_beam[:, 70:] = outside
        primary_beam[:, 90:] = 0.0
        # the source outside the limit would set a sidelobe level of 150
        plane = (
            noise_plane() + gaussian((40, 40), 40.0) + gaussian((40, 80), 1000.0, 6.0)
        )
        xds = image(plane, sidelobe=0.05, primary_beam=primary_beam)
        make_auto_mask(xds, {}, primary_beam_limit=0.2)
        mask = plane_mask(xds)
        assert mask[40, 40]
        assert not mask[:, 70:].any()
        xds = image(plane, sidelobe=0.05, primary_beam=primary_beam)
        make_auto_mask(xds, {})
        assert plane_mask(xds)[40, 80]
        assert not plane_mask(xds)[:, 90:].any()

    def test_without_pruning_emission_beyond_the_limit_smooths_in(self):
        """As in CASA, only pruning clips to the limit before the smoothing."""
        primary_beam = np.ones((N, N))
        primary_beam[:, 70:] = 0.1
        plane = noise_plane() + gaussian((40, 76), 50.0)
        xds = image(plane, primary_beam=primary_beam)
        make_auto_mask(xds, {"min_beam_fraction": 0.0}, primary_beam_limit=0.2)
        assert plane_mask(xds)[40, 69]
        assert not plane_mask(xds)[:, 70:].any()
        xds = image(plane, primary_beam=primary_beam)
        make_auto_mask(xds, {}, primary_beam_limit=0.2)
        assert not plane_mask(xds).any()

    def test_non_finite_pixels_stay_outside(self):
        plane = noise_plane() + gaussian((40, 60), 50.0)
        plane[40, 60] = np.nan
        plane[:, :5] = np.inf
        xds = image(plane)
        make_auto_mask(xds, {})
        mask = plane_mask(xds)
        assert not mask[40, 60] and not mask[:, :5].any()
        assert mask[40, 62]

    def test_a_plane_without_a_beam_keeps_its_mask(self):
        previous = gaussian((70, 20), 1.0) > 0.5
        xds = image(
            noise_plane() + gaussian((40, 60), 50.0),
            beam=(np.nan, 0.0, 0.0),
            mask=previous,
        )
        stopped = make_auto_mask(xds, {})
        np.testing.assert_array_equal(plane_mask(xds), previous)
        assert not stopped[0, 0, 0]

    def test_a_negative_peak_sets_the_sidelobe_level(self):
        plane = noise_plane() + gaussian((40, 60), 30.0) - gaussian((70, 20), 300.0)
        xds = image(plane, sidelobe=0.05)
        make_auto_mask(xds, {})
        assert not plane_mask(xds)[40, 60]

    def test_a_negative_bowl_keeps_no_emission_out_of_the_mask(self):
        """Without a ``sidelobe_threshold``. In Stokes Q the bowl is a source, too."""
        plane = noise_plane() + gaussian((40, 60), 30.0) - gaussian((70, 20), 300.0)
        planes = np.broadcast_to(plane, (1, 1, 2, N, N))
        params = {"sidelobe_threshold": None, "negative_threshold": None}
        xds = image(planes, sidelobe=np.full((1, 2), 0.1))
        make_auto_mask(xds, params)
        assert xds.MASK.values[0, 0, :, 40, 60].tolist() == [True, False]
        assert xds.MASK.values[0, 0, :, 70, 20].tolist() == [False, True]

    def test_the_peak_that_the_caller_gives(self):
        """That of the plane changes nothing. With a higher one, as that of another Taylor
        term, the source is only as high as a sidelobe."""
        residual = noise_plane() + gaussian((40, 40), 50.0)
        masks = []
        for peak in (None, np.abs(residual).max(), 500.0):
            xds = image(residual)
            make_auto_mask(
                xds, {}, peak=None if peak is None else np.full((1, 1, 1), peak)
            )
            masks.append(plane_mask(xds))
        np.testing.assert_array_equal(masks[0], masks[1])
        assert masks[0][40, 40]
        assert not masks[2].any()

    def test_a_plane_without_finite_pixels_stays_empty(self):
        xds = image(np.full((N, N), np.nan))
        stopped = make_auto_mask(xds, {})
        assert not plane_mask(xds).any()
        assert not stopped[0, 0, 0]

    def test_negative_features_are_smoothed(self):
        plane = np.zeros((N, N))
        plane[48, 48] = -100.0
        xds = image(plane, beam=(12 * PIXEL, 4 * PIXEL, 0.6), sidelobe=0.0)
        make_auto_mask(xds, {"negative_threshold": 4.0, "cut_threshold": 0.2})
        kernel = elliptical_gaussian_kernel(N, N, 12.0, 4.0, 0.6, np.float64)
        np.testing.assert_array_equal(plane_mask(xds), kernel > 0.2)

    def test_negative_features(self):
        plane = noise_plane() + gaussian((40, 60), 50.0) - gaussian((70, 20), 30.0)
        xds = image(plane)
        make_auto_mask(xds, {})
        assert not plane_mask(xds)[70, 20]
        xds = image(plane)
        make_auto_mask(xds, {"negative_threshold": 4.0})
        assert plane_mask(xds)[70, 20]

    def test_only_polarized_planes_take_negative_features_by_themselves(self):
        """The same features in each Stokes parameter, with a mask level set by the
        sidelobes in the first channel and by the noise in the second."""
        plane = noise_plane() + gaussian((40, 60), 50.0) - gaussian((70, 20), 30.0)
        planes = np.broadcast_to(plane, (1, 2, 4, N, N))
        masks = {}
        for threshold in (None, 0.0):
            xds = image(planes, sidelobe=np.array([0.12, 0.01])[:, None])
            make_auto_mask(xds, {"negative_threshold": threshold})
            masks[threshold] = xds.MASK.values[0]
        assert masks[None][:, 1:, 70, 20].all() and not masks[None][:, 0, 70, 20].any()
        np.testing.assert_array_equal(masks[None][:, 0], masks[0.0][:, 0])

    @pytest.mark.parametrize("fast_noise", [True, False])
    def test_a_polarized_plane_has_the_mask_of_its_negative(self, fast_noise):
        """Over three updates that prune, smooth and grow it; the noise has the beam."""
        kernel = elliptical_gaussian_kernel(25, 25, 7.0, 5.0, 0.6, np.float64)
        mask, n_masked = None, []
        for seed in range(3):
            plane = scipy.signal.fftconvolve(noise_plane(seed, n=192), kernel, "same")
            both = np.stack([plane, -plane])[None, :, None]
            xds = image(
                np.repeat(both, 4, axis=2),
                beam=(7 * PIXEL, 5 * PIXEL, 0.6),
                mask=mask,
            )
            params = {"noise_threshold": 3.0, "negative_threshold": None}
            make_auto_mask(xds, {**params, "fast_noise": fast_noise})
            mask = xds.MASK.values
            np.testing.assert_array_equal(mask[:, 0, 1:], mask[:, 1, 1:])
            n_masked.append(np.count_nonzero(mask[0, 0, 1]))
        assert 0 < n_masked[0] < n_masked[1] < n_masked[2]
        assert (mask[:, 0, 0] != mask[:, 1, 0]).any()


class TestUpdates:
    def first_and_faint(self):
        """A masked source, then its residual with a faint tail and a faint island."""
        first = noise_plane(1, 0.1) + gaussian((40, 40), 10.0)
        faint = noise_plane(2, 0.1)
        # between the growth threshold (1.5 sigma) and the mask threshold (5)
        faint[42:62, 36:44] = 0.3  # starts in the mask of the source
        faint[70:82, 70:82] = 0.3  # stands alone
        return first, faint

    def run(self, params):
        first, faint = self.first_and_faint()
        xds = image(first)
        make_auto_mask(xds, params)
        previous = plane_mask(xds).copy()
        second = image(faint, mask=previous)
        make_auto_mask(second, params)
        return previous, plane_mask(second)

    def test_a_mask_never_loses_pixels(self):
        previous, mask = self.run({})
        assert previous.any()
        assert mask[previous].all()

    @pytest.mark.parametrize("without_model", [False, True])
    def test_a_plane_without_a_model_gets_a_new_mask(self, without_model):
        """The emission of the preceding residual was that of a brighter plane."""
        previous = gaussian((40, 40), 1.0) > 0.5
        xds = image(noise_plane() + gaussian((70, 70), 50.0), mask=previous)
        make_auto_mask(xds, {}, planes_without_model=np.full((1, 1, 1), without_model))
        mask = plane_mask(xds)
        assert mask[70, 70]
        assert (mask[previous] == (not without_model)).all()

    def test_grows_through_faint_emission_it_touches(self):
        previous, mask = self.run({})
        assert not previous[57, 40]
        assert mask[57, 40]
        assert not mask[75, 75]

    def test_no_growth_without_a_mask(self):
        _, faint = self.first_and_faint()
        xds = image(faint)
        make_auto_mask(xds, {})
        assert not plane_mask(xds).any()

    def test_grow_iterations_limits_the_growth(self):
        _, all_of_it = self.run({})
        _, none_of_it = self.run({"grow_iterations": 0})
        _, some_of_it = self.run({"grow_iterations": 2})
        grown = [np.count_nonzero(m) for m in (none_of_it, some_of_it, all_of_it)]
        assert grown[0] < grown[1] < grown[2]

    def test_grow_prune_removes_small_growth(self):
        previous = np.zeros((N, N), dtype=bool)
        previous[40:42, 40:42] = True
        faint = noise_plane(2, 0.1)
        faint[40:42, 40:42] = 0.3  # 4 pixels, fewer than the 12.2 of the prune size
        pruned = image(faint, mask=previous)
        make_auto_mask(pruned, {})
        np.testing.assert_array_equal(plane_mask(pruned), previous)
        kept = image(faint, mask=previous)
        make_auto_mask(kept, {"grow_prune": False})
        assert np.count_nonzero(plane_mask(kept)) > 4

    def test_new_emission_and_growth_in_one_update(self):
        first, _ = self.first_and_faint()
        xds = image(first)
        make_auto_mask(xds, {})
        second = noise_plane(2, 0.1) + gaussian((75, 75), 5.0)
        second[42:62, 36:44] = 0.3
        xds = image(second, mask=plane_mask(xds).copy(), sidelobe=0.01)
        make_auto_mask(xds, {})
        assert plane_mask(xds)[75, 75]
        assert plane_mask(xds)[57, 40]

    def test_growth_starts_inside_the_constraint(self):
        previous = np.zeros((N, N), dtype=bool)
        previous[40:48, 40:48] = True
        plane = noise_plane(2, 0.1)
        plane[40:48, 40:48] = 0.0
        plane[48:60, 40:48] = 0.3
        xds = image(plane, mask=previous)
        make_auto_mask(xds, {})
        assert not plane_mask(xds)[55, 44]

    def test_a_masked_source_is_not_masked_again(self):
        plane = noise_plane() + gaussian((40, 60), 50.0)
        xds = image(plane)
        make_auto_mask(xds, {})
        first = plane_mask(xds).copy()
        make_auto_mask(xds, {"grow_iterations": 0})
        np.testing.assert_array_equal(plane_mask(xds), first)


class TestStops:
    def test_an_empty_mask_stops_when_the_noise_sets_the_threshold(self):
        xds = image(noise_plane())
        stopped = make_auto_mask(xds, {"noise_threshold": 50.0})
        assert stopped[0, 0, 0]

    def test_an_empty_mask_of_a_plane_without_a_model_goes_on(self):
        xds = image(noise_plane())
        stopped = make_auto_mask(
            xds,
            {"noise_threshold": 50.0},
            planes_without_model=np.full((1, 1, 1), True),
        )
        assert not plane_mask(xds).any()
        assert not stopped[0, 0, 0]

    def test_an_empty_mask_goes_on_when_the_sidelobes_set_the_threshold(self):
        xds = image(noise_plane(), sidelobe=1.0)
        stopped = make_auto_mask(xds, {"noise_threshold": 0.1})
        assert not plane_mask(xds).any()
        assert not stopped[0, 0, 0]

    @pytest.mark.parametrize(
        "percent, reached, expected",
        [
            (-1.0, True, False),
            (1.0, False, False),
            (1.0, True, True),
            (0.0, True, True),
        ],
    )
    def test_min_percent_change(self, percent, reached, expected):
        xds = image(noise_plane() + gaussian((40, 60), 50.0), sidelobe=0.01)
        make_auto_mask(xds, {})
        stopped = make_auto_mask(
            xds,
            {"min_percent_change": percent, "grow_iterations": 0},
            threshold_reached=np.full((1, 1, 1), reached),
        )
        assert stopped[0, 0, 0] == expected

    @pytest.mark.parametrize("percent, expected", [(1.0, False), (3.0, True)])
    def test_min_percent_change_is_a_percentage(self, percent, expected):
        plane = noise_plane() + gaussian((40, 60), 50.0)
        first = image(plane, sidelobe=0.01)
        make_auto_mask(first, {})
        previous = plane_mask(first).copy()
        rows, columns = np.nonzero(previous)
        previous[rows[:7], columns[:7]] = False  # 1.8 percent of the mask
        stopped = make_auto_mask(
            image(plane, mask=previous, sidelobe=0.01),
            {"min_percent_change": percent, "grow_iterations": 0},
            threshold_reached=np.full((1, 1, 1), True),
        )
        assert stopped[0, 0, 0] == expected

    def test_a_change_above_min_percent_change_goes_on(self):
        previous = gaussian((40, 60), 1.0) > 0.5
        xds = image(noise_plane() + gaussian((40, 60), 50.0), mask=previous, sidelobe=0)
        stopped = make_auto_mask(
            xds,
            {"min_percent_change": 1.0},
            threshold_reached=np.full((1, 1, 1), True),
        )
        assert not stopped[0, 0, 0]

    def test_a_stopped_plane_keeps_its_mask(self):
        previous = gaussian((70, 20), 1.0) > 0.5
        xds = image(noise_plane() + gaussian((40, 60), 50.0), mask=previous)
        stopped = make_auto_mask(xds, {}, planes_stopped=np.full((1, 1, 1), True))
        assert stopped[0, 0, 0]
        np.testing.assert_array_equal(plane_mask(xds), previous)

    def test_a_stopped_plane_does_not_stop_the_others(self):
        channels = np.stack([noise_plane(1) + gaussian((40, 60), 50.0)] * 2)
        stopped = np.zeros((1, 2, 1), dtype=bool)
        stopped[0, 0, 0] = True
        xds = image(channels[None, :, None])
        result = make_auto_mask(xds, {}, planes_stopped=stopped)
        assert not xds.MASK.values[0, 0, 0].any()
        assert xds.MASK.values[0, 1, 0, 40, 60]
        assert result[0, 0, 0] and not result[0, 1, 0]

    def test_the_stopped_planes_given_are_not_modified(self):
        given = np.zeros((1, 1, 1), dtype=bool)
        xds = image(noise_plane())
        stopped = make_auto_mask(xds, {"noise_threshold": 50.0}, planes_stopped=given)
        assert stopped[0, 0, 0] and not given[0, 0, 0]


class TestPruningWarning:
    @pytest.fixture
    def warnings(self, monkeypatch):
        messages = []
        monkeypatch.setattr("toolviper.utils.logger.warning", messages.append)
        return messages

    def test_the_sidelobe_level_decides_for_an_unresolved_source(self, warnings):
        plane = noise_plane(1, 0.01) + gaussian((40, 60), 50.0)
        kept = image(plane, sidelobe=0.70 / 3.0)
        make_auto_mask(kept, {})
        assert plane_mask(kept)[40, 60]
        assert not warnings
        pruned = image(plane, sidelobe=0.80 / 3.0)
        make_auto_mask(pruned, {})
        assert not plane_mask(pruned).any()
        assert len(warnings) == 1

    @pytest.mark.parametrize(
        "sidelobe, expected", [(0.1, 0.2), (0.26, 0.52), (0.45, math.exp(-0.6))]
    )
    def test_a_level_from_the_sidelobe_keeps_the_source(
        self, sidelobe, expected, warnings
    ):
        """Without a ``sidelobe_threshold``. The one of ``tclean`` leaves the source out if
        the sidelobe is 0.26 or 0.45."""
        plane = noise_plane(1, 0.01) + gaussian((40, 60), 50.0)
        params = {"sidelobe_threshold": None}
        level = _plane_levels(
            50.0, sidelobe, 0.01, {**AUTO_MASK_DEFAULTS, **params}, "I"
        )
        assert level[0] == pytest.approx(50.0 * expected)
        xds = image(plane, sidelobe=sidelobe)
        make_auto_mask(xds, params)
        assert plane_mask(xds)[40, 60] and not warnings
        of_tclean = image(plane, sidelobe=sidelobe)
        make_auto_mask(of_tclean, {})
        assert plane_mask(of_tclean).any() == (sidelobe == 0.1) == (not warnings)

    def test_a_level_from_the_sidelobe_without_pruning(self):
        xds = image(noise_plane(1, 0.01) + gaussian((40, 60), 50.0), sidelobe=0.9)
        make_auto_mask(xds, {"sidelobe_threshold": None, "min_beam_fraction": 0.0})
        assert plane_mask(xds)[40, 60]

    def test_the_message_gives_the_way_out(self, warnings):
        make_auto_mask(image(noise_plane(), sidelobe=0.27), {})
        assert "up to 0.81 in 1 of 1 planes" in warnings[0]
        assert "exp(-min_beam_fraction) = 0.74" in warnings[0]
        assert "sidelobe_threshold below 2.74" in warnings[0]
        assert "min_beam_fraction below 0.21" in warnings[0]

    def test_it_counts_the_planes(self, warnings):
        xds = image(np.stack([noise_plane()] * 3)[None, :, None])
        xds["SIDELOBE"].values[0, :, 0] = [0.1, 0.3, np.nan]
        make_auto_mask(xds, {})
        assert "in 1 of 3 planes" in warnings[0]

    def test_only_at_the_first_update(self, warnings):
        xds = image(noise_plane(), sidelobe=0.3)
        make_auto_mask(xds, {}, planes_stopped=np.zeros((1, 1, 1), dtype=bool))
        assert not warnings

    def test_without_pruning_there_is_nothing_to_warn_about(self, warnings):
        make_auto_mask(image(noise_plane(), sidelobe=0.9), {"min_beam_fraction": 0.0})
        assert not warnings


def test_the_mask_is_updated_in_place_when_it_can_be():
    previous = np.zeros((1, 1, 1, N, N), dtype=bool)
    previous[0, 0, 0, 70:75, 20:25] = True
    xds = image(noise_plane() + gaussian((40, 60), 50.0), mask=previous)
    xds["MASK"] = (xds.MASK.dims, previous)
    make_auto_mask(xds, {})
    assert np.shares_memory(xds.MASK.values, previous)
    assert previous[0, 0, 0, 40, 60]


def test_another_output_variable_leaves_the_mask_given():
    previous = np.zeros((1, 1, 1, N, N), dtype=bool)
    xds = image(noise_plane() + gaussian((40, 60), 50.0), mask=previous)
    xds["MASK"] = (xds.MASK.dims, previous)
    make_auto_mask(xds, {}, image_data_group_out_modified={"mask": "MASK_AUTOMATIC"})
    assert xds.MASK_AUTOMATIC.values[0, 0, 0, 40, 60]
    assert not xds.MASK.values.any()


def test_the_data_groups_name_the_variables():
    xds = image(noise_plane() + gaussian((40, 60), 50.0))
    xds = xds.rename({"SKY_RESIDUAL": "SKY"})
    xds.attrs["data_groups"]["residual"]["sky"] = "SKY"
    make_auto_mask(
        xds,
        {},
        image_data_group_out_name="masked",
        image_data_group_out_modified={"mask": "MASK_AUTOMATIC"},
    )
    assert xds.MASK_AUTOMATIC.values[0, 0, 0, 40, 60]
    assert xds.attrs["data_groups"]["masked"]["mask"] == "MASK_AUTOMATIC"
    assert "mask" not in xds.attrs["data_groups"]["residual"]
    assert "MASK" not in xds


def test_growth_stays_in_its_plane():
    previous = np.zeros((1, 2, 1, N, N), dtype=bool)
    previous[0, 0, 0, 40:48, 40:48] = True
    channels = np.stack([noise_plane(1, 0.1), noise_plane(2, 0.1)])
    channels[:, 40:60, 40:48] = 0.3
    xds = image(channels[None, :, None], mask=previous)
    make_auto_mask(xds, {})
    assert xds.MASK.values[0, 0, 0, 55, 44]
    assert not xds.MASK.values[0, 1, 0].any()


def test_every_plane_gets_its_own_mask():
    residual = np.stack(
        [
            np.stack(
                [
                    noise_plane(1 + f + 4 * p)
                    + gaussian((30 + 20 * f, 30 + 20 * p), 50.0)
                    for p in range(2)
                ]
            )
            for f in range(3)
        ]
    )[None]
    xds = image(residual)
    stopped = make_auto_mask(xds, {})
    assert stopped.shape == (1, 3, 2)
    for f in range(3):
        for p in range(2):
            mask = xds.MASK.values[0, f, p]
            assert mask[30 + 20 * f, 30 + 20 * p]
            for other_f, other_p in ((f, 1 - p), ((f + 1) % 3, p)):
                assert not mask[30 + 20 * other_f, 30 + 20 * other_p]


def test_single_precision_gives_the_same_mask():
    plane = noise_plane() + gaussian((40, 60), 50.0)
    double = image(plane)
    make_auto_mask(double, {"fast_noise": False})
    single = image(plane)
    single["SKY_RESIDUAL"] = single.SKY_RESIDUAL.astype(np.float32)
    make_auto_mask(single, {"fast_noise": False})
    np.testing.assert_array_equal(single.MASK.values, double.MASK.values)


def test_the_beam_may_come_in_any_dimension_order():
    plane = noise_plane() + gaussian((40, 60), 50.0)
    xds = image(plane)
    make_auto_mask(xds, {})
    transposed = image(plane)
    transposed["BEAM"] = transposed.BEAM.transpose("beam_param", "polarization", ...)
    make_auto_mask(transposed, {})
    np.testing.assert_array_equal(transposed.MASK.values, xds.MASK.values)


@pytest.mark.parametrize("fft_backend", ["numpy", "scipy", "pyfftw"])
@pytest.mark.parametrize("size", [64, 182])
def test_the_threads_do_not_change_a_bit_of_the_smoothing(size, fft_backend):
    """One thread transforms each block of rows or columns, so a transform has the same
    neighbours in its vector for every number of threads."""
    module = importlib.import_module(make_auto_mask.__module__)
    rng = np.random.default_rng(2)
    kernel = rng.random((37, 37))
    box = rng.random((size, size)) > 0.7
    one, three = (
        module._convolve(box, kernel, fft_backend, threads) for threads in (1, 3)
    )
    np.testing.assert_array_equal(three, one)
    expected = scipy.signal.fftconvolve(box.astype(np.float64), kernel)
    np.testing.assert_allclose(
        one[: size + 36, : size + 36], expected, rtol=0, atol=1e-12 * expected.max()
    )


@pytest.mark.parametrize("fft_backend", ["numpy", "scipy", "pyfftw"])
@pytest.mark.parametrize(
    "dtype, fast_noise, negative_threshold",
    [("float32", True, 0.0), ("float64", False, 0.0), ("float64", False, None)],
)
@pytest.mark.parametrize("threads", [1, 3])
def test_the_estimate_of_the_memory_is_a_close_upper_limit(
    dtype, fast_noise, negative_threshold, fft_backend, threads, monkeypatch
):
    """Of the arrays of numpy, for a first mask whose box is the whole plane: its
    smoothing needs the memory of one spectrum, not of two."""
    module = importlib.import_module(make_auto_mask.__module__)
    monkeypatch.setattr(module, "_SMALLEST_IN_THREADS", 0)
    rng = np.random.default_rng(4)
    residual = rng.normal(size=(1, 1, 2, 700, 810))
    for row, column in ((0, 0), (300, 400), (690, 800)):
        residual[..., row : row + 10, column : column + 10] += 60.0
        # In Q the box of the negative features is the whole plane, too.
        residual[0, 0, 1, row : row + 10, 799 - column : 809 - column] -= 60.0
    params = {"fast_noise": fast_noise, "negative_threshold": negative_threshold}

    def peak_of_an_update():
        xds = image(residual)
        xds["SKY_RESIDUAL"] = xds.SKY_RESIDUAL.astype(dtype)
        tracemalloc.start()
        make_auto_mask(
            xds, params, fft_backend=fft_backend, processing_function_threads=threads
        )
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert xds.MASK.values[..., [0, -1], [0, -1]].all()
        return peak

    peak_of_an_update()  # loads the library
    if fft_backend == "pyfftw":
        # Cached plans allocated before tracemalloc starts do not count in the
        # peak. Start the first mask with an empty cache, as in a new process.
        from pyfftw.interfaces import cache

        cache.disable()
    estimate = auto_mask_bytes(
        residual.shape,
        dtype,
        params,
        beam_major_pixels=6,
        fft_backend=fft_backend,
        processing_function_threads=threads,
    )
    peak = peak_of_an_update()
    assert peak < estimate
    # With both signs it counts plans of pyFFTW that can be gone when Q has its second one.
    # Threads do not always have all of their blocks at the same time.
    if negative_threshold is not None:
        assert (0.6 if threads == 1 else 0.4) * estimate < peak


def _fft_backends_seen(monkeypatch):
    """(function, fft_backend) of every call of the smoothing and of its transforms, in
    call order."""
    from astroviper.processing_functions import fft

    seen = []
    for name in ("rfft", "fft", "ifft", "irfft", "set_workers"):
        real = getattr(fft, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            seen.append((_name, kwargs["fft_backend"]))
            return _real(*args, **kwargs)

        monkeypatch.setattr(fft, name, spy)
    module = importlib.import_module(make_auto_mask.__module__)
    convolve = module._convolve
    monkeypatch.setattr(
        module,
        "_convolve",
        lambda *args: seen.append(("_convolve", args[2])) or convolve(*args),
    )
    return seen


@pytest.mark.parametrize("fft_backend", ["numpy", "pyfftw"])
def test_the_mask_runs_every_transform_in_its_fft_backend(fft_backend, monkeypatch):
    """An update with a previous mask and a negative threshold smooths the new, the
    grown and the negative masks, each in its fft_backend."""
    plane = noise_plane() + gaussian((40, 60), 50.0) - gaussian((70, 20), 30.0)
    previous = gaussian((40, 60), 1.0) > 0.5
    seen = _fft_backends_seen(monkeypatch)
    make_auto_mask(
        image(plane, mask=previous),
        {"negative_threshold": 4.0},
        fft_backend=fft_backend,
    )
    names = [name for name, _ in seen]
    assert names.count("_convolve") == 3
    assert {*names} == {"set_workers", "_convolve", "rfft", "fft", "ifft", "irfft"}
    assert {value for _, value in seen} == {fft_backend}


@pytest.mark.parametrize("fft_backend", ["SciPy", "pyFFTW"])
def test_an_unknown_fft_backend_is_refused(fft_backend, monkeypatch):
    """The check block refuses it before any call of the FFT module; a checked
    call at the module's first call."""
    plane = noise_plane() + gaussian((40, 60), 50.0)
    seen = _fft_backends_seen(monkeypatch)
    with pytest.raises(ValueError, match="fft_backend"):
        make_auto_mask(image(plane), {}, fft_backend=fft_backend)
    assert seen == []
    with pytest.raises(ValueError, match="fft_backend"):
        make_auto_mask(image(plane), {}, fft_backend=fft_backend, input_checked=True)
    assert seen == [("set_workers", fft_backend)]
