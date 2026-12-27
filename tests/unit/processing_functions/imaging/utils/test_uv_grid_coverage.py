"""The samples beyond the uv grid: uv_grid_coverage against the reference gridder."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    DEFAULT_GRIDDING_KERNEL_PARAMS,
    anti_alias_kernel_arguments,
    make_gridding_kernel,
)
from astroviper.processing_functions.imaging.utils.fft_sizing import padded_grid_size
from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
    SPEED_OF_LIGHT,
    count_uv_grid_coverage,
    largest_cell,
    samples_on_uv_grid,
    uv_extremes,
    uv_grid_coverage,
    uv_grid_limit,
    uv_grid_of_image,
    uv_grid_of_task,
    wavelengths_on_uv_grid,
    weight_of_samples,
)

ARCSEC = np.pi / (180 * 3600)
CELL = (-10.0 * ARCSEC, 10.0 * ARCSEC)
FREQUENCY = np.array([1.0e9, 1.1e9])
N_UV = tuple(int(n) for n in padded_grid_size([24, 24], 1.2))


def _gridded(uvw, frequency, gcf_xds):
    """Whether the reference uv-sampling gridder grids each sample: its
    normalization when it grids that sample alone."""
    from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
        anti_alias_grid_uv_sampling,
    )

    table, support, oversampling, interpolation = anti_alias_kernel_arguments(gcf_xds)
    kept = []
    for sample in uvw:
        grid = np.zeros((1, 1, 1, *N_UV), dtype=np.complex128)
        normalization = np.zeros((1, 1, 1))
        anti_alias_grid_uv_sampling(
            grid,
            normalization,
            np.ascontiguousarray(sample[None, None, :]),
            np.array([frequency]),
            np.zeros(1, dtype=int),
            np.zeros(1, dtype=int),
            np.zeros(1, dtype=int),
            np.ones((1, 1, 1, 1)),
            table,
            np.array(N_UV),
            np.array(CELL),
            support=support,
            oversampling=oversampling,
            interpolation=interpolation,
            processing_function_threads=1,
        )
        kept.append(normalization[0, 0, 0] != 0.0)
    return np.array(kept)


def _edge_samples(frequency, support):
    """u (and v) of samples on both sides of both edges of the grid's kept
    range, metres."""
    half = support // 2
    scale = (frequency * abs(CELL[0]) * N_UV[0]) / SPEED_OF_LIGHT
    # centre index floor(n//2 + x + 0.5), x = u * scale for cell_l < 0 (and
    # x = -v * scale for cell_m > 0): kept for half - 0.5 <= n//2 + x < n - half - 0.5
    positions = []
    for x in (
        N_UV[0] - half - 0.5 - N_UV[0] // 2,
        half - 0.5 - N_UV[0] // 2,
    ):
        for step in (-1e-6, 1e-6):
            positions.append((x + step) / scale)
    return np.array(positions)


def test_the_coverage_is_the_reference_gridders():
    """Every sample the counts leave out is one the reference gridder skips,
    on random samples and on both sides of the edges of the grid."""
    gcf_xds = make_gridding_kernel(DEFAULT_GRIDDING_KERNEL_PARAMS, 1.2)
    support = anti_alias_kernel_arguments(gcf_xds)[1]
    rng = np.random.default_rng(5)
    limit = uv_grid_limit(CELL, N_UV, support)[0] * SPEED_OF_LIGHT / FREQUENCY[0]
    uvw = rng.uniform(-1.4 * limit, 1.4 * limit, size=(60, 3))
    edges = _edge_samples(FREQUENCY[0], support)
    uvw = np.concatenate(
        [
            uvw,
            np.stack([edges, np.zeros_like(edges), np.zeros_like(edges)], axis=-1),
            np.stack([np.zeros_like(edges), -edges, np.zeros_like(edges)], axis=-1),
        ]
    )
    for frequency in FREQUENCY:
        kept = _gridded(uvw, frequency, gcf_xds)
        assert 0 < kept.sum() < len(kept)
        counts = uv_grid_coverage(
            uvw[:, None, :],
            [frequency],
            np.full((len(uvw), 1, 1, 2), 0.5),
            CELL,
            N_UV,
            support,
        )
        assert counts == {
            "n_samples": len(uvw),
            "weight": pytest.approx(float(len(uvw))),
            "n_outside": int((~kept).sum()),
            "weight_outside": pytest.approx(float((~kept).sum())),
        }
        on_grid = samples_on_uv_grid(uvw[:, None, :], [frequency], CELL, N_UV, support)
        np.testing.assert_array_equal(on_grid[:, 0, 0], kept)


def test_samples_on_the_grid_are_passed_on_the_extremes():
    """Without totals, samples that all lie on the grid are passed on the
    extremes of uvw; with totals they are counted, the weights that the
    gridders skip (0 and NaN) and NaN coordinates left out."""
    uvw = np.zeros((3, 4, 3))
    uvw[..., 0] = np.linspace(-10.0, 10.0, 12).reshape(3, 4)
    weight = np.ones((3, 4, 2, 2))
    weight[0, 0] = 0.0  # never gridded
    weight[0, 1, :, 0] = np.nan  # gridded on its other polarization
    uvw[2, 3, 1] = np.nan
    extremes = uv_extremes(uvw)
    assert extremes == pytest.approx((-10.0, 10.0, 0.0, 0.0))
    counts = uv_grid_coverage(uvw, FREQUENCY, weight, CELL, N_UV, 9, extremes=extremes)
    assert counts == {
        "n_samples": None,
        "weight": None,
        "n_outside": 0,
        "weight_outside": 0.0,
    }
    counts = uv_grid_coverage(uvw, FREQUENCY, weight, CELL, N_UV, 9, totals=True)
    # 12 rows x 2 channels, less the unweighted row and the NaN v
    assert counts["n_samples"] == (12 - 2) * 2
    assert counts["weight"] == pytest.approx(9 * 2 * 2 + 1 * 2 * 1)
    assert counts["n_outside"] == 0


def test_uv_grid_limit():
    """The kept range ends half a cell inside the kernel's half support."""
    n_u, n_v = 30, 40
    limit = uv_grid_limit((-2 * ARCSEC, 4 * ARCSEC), (n_u, n_v), 7)
    assert limit[0] == pytest.approx((15 - 3 - 0.5) / (n_u * 2 * ARCSEC))
    assert limit[1] == pytest.approx((20 - 3 - 0.5) / (n_v * 4 * ARCSEC))
    # The axis with fewer points decides on the cell that keeps all samples.
    for n_uv in ((30, 40), (40, 30)):
        cell = largest_cell(5e4, n_uv, 7)
        assert cell == pytest.approx((15 - 3 - 0.5) / (30 * 5e4))


def test_the_wavelengths_tell_when_an_integration_is_on_the_grid():
    """Two integrations: one with NaN, and one with a sample far out along v."""
    grid = uv_grid_of_image(
        {"cell_size": CELL, "image_size": [24, 24], "fft_padding": 1.2},
        "anti_alias",
        None,
    )
    assert grid["cell_size"] == CELL and grid["n_uv"] == N_UV
    uvw = np.array(
        [[[90.0, -40.0, 0.0], [np.nan] * 3], [[30.0, 0.0, 9.0], [0.0, -5e3, 0.0]]]
    )
    first, last = wavelengths_on_uv_grid(uvw, **grid).T
    limit = uv_grid_limit(**grid)[0]
    np.testing.assert_allclose(first, [90.0 / limit, 30.0 / limit])
    np.testing.assert_allclose(last, [90.0 / limit, 5e3 / limit])
    frequency = SPEED_OF_LIGHT / (1.001 * np.array([first[0], first[1], last[1]]))
    on_grid = samples_on_uv_grid(uvw, frequency, **grid)
    np.testing.assert_array_equal(
        on_grid, [[[1, 0, 1], [0, 0, 0]], [[1, 1, 1], [0, 0, 1]]]
    )
    assert uv_grid_of_image({}, "direct_fourier_transform", None) is None


@pytest.mark.parametrize("totals", [True, False])
def test_counts_of_a_node_task(totals):
    """The counts of two Measurement Sets add up: one has three samples of six beyond the
    grid at the higher frequency and none at the lower one, the other has all its samples
    on the grid. The weight is that of the imaging where there is one."""
    params = {"image_size": [24, 26], "cell_size": CELL, "fft_padding": 1.2}
    uv_grid = uv_grid_of_task(params, None, "anti_alias", totals)
    assert uv_grid["n_uv"] == tuple(padded_grid_size([24, 26], 1.2))
    assert uv_grid["support"] == DEFAULT_GRIDDING_KERNEL_PARAMS["support"]
    limit = uv_grid_limit(CELL, uv_grid["n_uv"], uv_grid["support"])[1]
    wavelength = SPEED_OF_LIGHT / FREQUENCY
    uvw = np.zeros((2, 3, 3))
    uvw[0, :, 1] = 0.5 * limit * wavelength[1]
    uvw[1, :, 1] = -0.5 * (limit * wavelength[1] + limit * wavelength[0])

    def measurement_set(uvw, weight, group):
        dims = ("time", "baseline_id", "frequency", "polarization")
        return xr.Dataset(
            {
                "UVW": (("time", "baseline_id", "uvw_label"), uvw),
                "WEIGHT": (dims, np.ones((2, 3, 2, 2))),
                "WEIGHT_IMAGING": (dims, np.full((2, 3, 2, 2), weight)),
            },
            coords={"frequency": FREQUENCY},
            attrs={
                "data_groups": {"base": {"uvw": "UVW", "weight": "WEIGHT", **group}}
            },
        )

    processing_set = {
        "far": measurement_set(uvw, 3.0, {"weight_imaging": "WEIGHT_IMAGING"}),
        "near": measurement_set(0.1 * uvw, 3.0, {}),
    }
    count_uv_grid_coverage(uv_grid, processing_set, "base")
    assert uv_grid["n_outside"] == 3
    assert uv_grid["weight_outside"] == 3 * 2 * 3.0
    assert uv_grid["n_samples"] == (2 * 12 if totals else 12)
    assert uv_grid["weight"] == (12 * 2 * (3.0 + 1.0) if totals else 12 * 2 * 3.0)
    np.testing.assert_allclose(
        uv_grid["uv_max"], np.abs(uvw).max() * FREQUENCY[1] / SPEED_OF_LIGHT, rtol=1e-12
    )
    assert uv_grid_of_task(params, None, "direct_fourier_transform", totals) is None


def test_weight_of_samples():
    """The sum over the correlations of a sample, without the samples that have a flag or no
    weight in one of them. The data are read in several blocks."""
    rng = np.random.default_rng(1)
    dims = ("time", "baseline_id", "frequency", "polarization")
    weight = rng.choice([1.5, 2.0, 4.0, 0.0, -1.0, np.nan, np.inf], (4, 50_000, 2, 2))
    weight, flag = weight.astype(np.float32), rng.random(weight.shape) < 0.1
    ms_xds = xr.Dataset(
        {"WEIGHT": (dims, weight), "FLAG": (dims, flag)},
        attrs={"data_groups": {"base": {"weight": "WEIGHT", "flag": "FLAG"}}},
    )
    with np.errstate(invalid="ignore"):
        is_used = ((weight > 0) & ~flag).all(axis=-1, keepdims=True)
    expected = np.where(is_used & np.isfinite(weight), weight, 0.0)
    result = weight_of_samples(ms_xds, "base")
    assert result.dtype == np.float32 and result.shape == (4, 50_000, 2, 1)
    np.testing.assert_array_equal(result, expected.sum(axis=-1, keepdims=True))
    assert 0 < np.count_nonzero(result) < result.size
