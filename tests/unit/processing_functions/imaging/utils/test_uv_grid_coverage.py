"""The samples beyond the uv grid: uv_grid_coverage against the reference gridder."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    DEFAULT_GRIDDING_KERNEL_PARAMS,
    anti_alias_kernel_arguments,
    make_gridding_kernel,
)
from astroviper.processing_functions.imaging.utils.fft_sizing import padded_grid_size
from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
    SPEED_OF_LIGHT,
    largest_cell,
    samples_on_uv_grid,
    uv_extremes,
    uv_grid_coverage,
    uv_grid_limit,
    uv_grid_of_image,
    wavelengths_on_uv_grid,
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
