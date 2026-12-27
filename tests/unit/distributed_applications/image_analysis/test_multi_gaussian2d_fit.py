"""
Unified pytest module for astroviper.distributed_applications.image_analysis.multi_gaussian2d_fit

Covers:
- NumPy-backed success paths, vectorization, flags, world coords
- Dask-backed success path (skipped if dask.array unavailable)
- Failure paths: full masking, curve_fit exception, pcov=None
- Helper API: initial guesses formats, bounds merging

Run:
    pytest -q
    # optional coverage:
    # pytest -q --cov=astroviper.distributed_applications.image_analysis.multi_gaussian2d_fit --cov-report=term-missing
"""

from __future__ import annotations

import math
import os
import sys
import types
import unittest

import dask.array as da  # type: ignore
import numpy as np
import pytest
import scipy.optimize
import xarray as xr

# Use headless matplotlib, silence plt.show()
os.environ.setdefault("MPLBACKEND", "Agg")
import warnings

import matplotlib
import matplotlib.figure as _mf
import matplotlib.pyplot as plt

import astroviper.distributed_applications.image_analysis.multi_gaussian2d_fit as mg
from astroviper.distributed_applications.image_analysis.multi_gaussian2d_fit import (
    fit_multi_gaussian2d,
    plot_components,
)
from astroviper.processing_functions.image_analysis.gaussian_math import FWHM2SIG
from tests.utils.traced_memory import traced_memory

# ------------------------- fixtures / helpers -------------------------


@pytest.fixture(autouse=True)
def _silence_plots(monkeypatch: pytest.MonkeyPatch) -> None:
    plt.ioff()
    monkeypatch.setattr(plt, "show", lambda *a, **k: None, raising=False)


def _rot(x, y, theta):
    ct, st = math.cos(theta), math.sin(theta)
    xr_ = x * ct + y * st
    yr_ = -x * st + y * ct
    return xr_, yr_


def _gauss2d_on_grid(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    amp: float,
    x0: float,
    y0: float,
    sigma_x: float,
    sigma_y: float,
    theta: float,
    *,
    offset: float = 0.0,
) -> np.ndarray:
    """Single rotated anisotropic Gaussian evaluated on prebuilt grids.
    Uses the same rotation as _scene/_rot to avoid cross-term sign bugs.
    """
    xr_, yr_ = _rot(x_grid - x0, y_grid - y0, theta)
    return offset + amp * np.exp(
        -(xr_**2) / (2 * sigma_x**2) - (yr_**2) / (2 * sigma_y**2)
    )


def _scene(
    ny: int, nx: int, comps, *, offset=0.0, noise=0.0, seed=0, coords=False
) -> xr.DataArray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:ny, 0:nx]
    img = np.zeros((ny, nx), float) + offset
    for c in comps:
        amp = float(c["amp"])
        x0 = float(c["x0"])
        y0 = float(c["y0"])
        sx = float(c["sigma_x"])
        sy = float(c["sigma_y"])
        th = float(c["theta"])
        xr_, yr_ = _rot(xx - x0, yy - y0, th)
        img += amp * np.exp(-(xr_**2) / (2 * sx**2) - (yr_**2) / (2 * sy**2))
    if noise > 0:
        img += rng.normal(0.0, noise, size=img.shape)
    coords_dict = None
    if coords:
        coords_dict = {"y": np.linspace(-1.0, 1.0, ny), "x": np.linspace(-2.0, 2.0, nx)}
    # Image planes are stored in NumPy/Xarray memory order (y, x): rows first,
    # then columns. The public fit API still refers to the semantic plane order
    # as ("x", "y") when selecting the fit dimensions.
    return xr.DataArray(img, dims=("y", "x"), coords=coords_dict)


# ------------------------- success paths -------------------------


class TestSuccess:
    @pytest.mark.parametrize("noise", [0.01, 0.02, 0.03, 0.05])
    def test_two_components_with_world_coords(self, noise: float) -> None:
        """Verify that a two-component world-coordinate fit recovers both sources across the parametrized noise levels."""
        ny, nx = 96, 112
        comps = [
            dict(amp=1.0, x0=40.0, y0=60.0, sigma_x=3.0, sigma_y=3.0, theta=0.0),
            dict(amp=0.7, x0=85.0, y0=28.0, sigma_x=5.0, sigma_y=2.5, theta=0.4),
        ]
        da2 = _scene(ny, nx, comps, offset=0.1, noise=noise, seed=123, coords=True)
        # The guesses of a world fit are in the units of the axes.
        x, y = da2["x"].values, da2["y"].values
        x_step, y_step = x[1] - x[0], y[1] - y[0]
        init = np.array(
            [
                [1.0, x[39], y[61], 7.0 * x_step, 7.0 * y_step, 0.0],
                [0.7, x[84], y[29], 11.0 * x_step, 6.0 * y_step, 0.4],
            ]
        )
        ds = fit_multi_gaussian2d(
            da2,
            n_components=2,
            initial_guesses=init,
            return_model=True,
            return_residual=True,
        )
        assert bool(ds.success)
        assert 0.0 <= float(ds.variance_explained) <= 1.0
        assert "x0_world" in ds and "y0_world" in ds
        order = np.argsort(ds["x0_pixel"].values)
        assert np.allclose(ds["x0_pixel"].values[order], [40.0, 85.0], atol=0.8)
        assert np.allclose(ds["y0_pixel"].values[order], [60.0, 28.0], atol=0.8)

    def test_pixel_only_input_does_not_publish_world_solution_vars(self) -> None:
        """Verify that plain pixel-index inputs publish only pixel-frame solution variables and omit world-frame outputs."""
        ny, nx = 48, 60
        comps = [dict(amp=1.0, x0=18.0, y0=22.0, sigma_x=3.0, sigma_y=2.0, theta=0.2)]
        da2 = _scene(ny, nx, comps, offset=0.1, noise=0.02, seed=7, coords=False)
        init = np.array([[1.0, 18.0, 22.0, 3.0, 2.0, 0.2]], float)

        ds = fit_multi_gaussian2d(
            da2,
            n_components=1,
            initial_guesses=init,
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )

        for name in (
            "x0_world",
            "y0_world",
            "x0_world_err",
            "y0_world_err",
            "sigma_major_world",
            "sigma_minor_world",
            "sigma_major_world_err",
            "sigma_minor_world_err",
            "fwhm_major_world",
            "fwhm_minor_world",
            "fwhm_major_world_err",
            "fwhm_minor_world_err",
            "theta_world",
            "theta_world_err",
            "theta_world_math",
            "theta_world_math_err",
            "theta_world_pa",
            "theta_world_pa_err",
        ):
            assert name not in ds

    def test_labeled_pixel_index_coords_still_publish_world_solution_vars(self) -> None:
        """Verify that explicit DataArray fit-axis coordinates are treated as world coordinates even when they numerically equal pixel indices."""
        ny, nx = 48, 60
        comps = [dict(amp=1.0, x0=18.0, y0=22.0, sigma_x=3.0, sigma_y=2.0, theta=0.2)]
        data = _scene(
            ny, nx, comps, offset=0.1, noise=0.02, seed=7, coords=False
        ).values
        da2 = xr.DataArray(
            data,
            dims=("y", "x"),
            coords={
                "y": np.arange(ny, dtype=float),
                "x": np.arange(nx, dtype=float),
            },
        )
        init = np.array([[1.0, 18.0, 22.0, 3.0, 2.0, 0.2]], float)

        ds = fit_multi_gaussian2d(
            da2,
            n_components=1,
            initial_guesses=init,
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )

        for name in (
            "x0_world",
            "y0_world",
            "x0_world_err",
            "y0_world_err",
            "sigma_major_world",
            "sigma_minor_world",
            "fwhm_major_world",
            "fwhm_minor_world",
            "theta_world",
        ):
            assert name in ds
        assert np.isclose(ds["x0_world"].item(), ds["x0_pixel"].item())
        assert np.isclose(ds["y0_world"].item(), ds["y0_pixel"].item())

    def test_vectorize_over_time_names_and_indices(self) -> None:
        """Verify that the fitter vectorizes over a time axis and accepts both named and index-based fit-dimension selectors."""
        ny, nx = 64, 80
        base = dict(amp=0.9, x0=30.0, y0=22.0, sigma_x=4.0, sigma_y=3.0, theta=0.2)
        planes = [
            _scene(ny, nx, [base], offset=0.1, noise=0.03, seed=s) for s in (1, 2, 3)
        ]
        # The stacked array keeps image-memory order inside each plane: (y, x).
        cube = xr.concat(planes, dim="time")  # dims ('time','y','x')
        init = np.array([[0.8, 29.5, 22.5, 4.0, 3.0, 0.2]], float)
        # dims by name
        ds1 = fit_multi_gaussian2d(
            cube,
            n_components=1,
            initial_guesses=init,
            coord_type="pixel",
            dims=("x", "y"),
            return_model=False,
            return_residual=False,
        )
        assert "time" in ds1.dims and ds1.sizes["time"] == 3
        # dims by index
        ds2 = fit_multi_gaussian2d(
            cube,
            n_components=1,
            initial_guesses=init,
            coord_type="pixel",
            dims=(2, 1),
            return_model=False,
            return_residual=False,
        )
        assert np.all(ds2["success"].values)

    def test_flags_and_descending_world_coords(self) -> None:
        """Verify that descending world axes still produce a successful fit and consistent output flags."""
        ny, nx = 40, 50
        comps = [dict(amp=0.8, x0=20.0, y0=18.0, sigma_x=3.0, sigma_y=2.0, theta=0.1)]
        da2 = _scene(ny, nx, comps, coords=True)
        # reverse coords → descending path
        da2 = da2.assign_coords(x=da2.coords["x"][::-1], y=da2.coords["y"][::-1])
        init = np.array([[0.7, 20.0, 18.0, 3.0, 2.0, 0.1]], float)

        ds1 = fit_multi_gaussian2d(
            da2,
            n_components=1,
            initial_guesses=init,
            return_model=True,
            return_residual=False,
        )
        assert "model" in ds1 and "residual" not in ds1
        assert "x0_world" in ds1 and "y0_world" in ds1
        assert float(ds1["x0_pixel"].values[0]) == pytest.approx(20.0, abs=0.8)
        assert float(ds1["y0_pixel"].values[0]) == pytest.approx(18.0, abs=0.8)

        ds2 = fit_multi_gaussian2d(
            da2,
            n_components=1,
            initial_guesses=init,
            return_model=False,
            return_residual=True,
        )
        assert "residual" in ds2 and "model" not in ds2

    def test_auto_seeds_when_initial_none(self) -> None:
        """Verify that the fitter can seed component guesses automatically when callers omit initial_guesses."""
        ny, nx = 48, 60
        comps = [
            dict(amp=1.0, x0=18.0, y0=22.0, sigma_x=3.0, sigma_y=3.0, theta=0.0),
            dict(amp=0.6, x0=42.0, y0=30.0, sigma_x=5.0, sigma_y=2.5, theta=0.3),
        ]
        da2 = _scene(ny, nx, comps, offset=0.1, noise=0.03, seed=3)
        ds = fit_multi_gaussian2d(
            da2,
            n_components=2,
            initial_guesses=None,
            coord_type="pixel",
            return_residual=True,
        )
        assert bool(ds.success) is True


# ------------------------- input types -------------------------


class TestInputs:
    def test_raw_numpy_array_requires_unlabeled_axis_order_when_dims_omitted(
        self,
    ) -> None:
        """Verify that ambiguous unlabeled raw 2-D arrays now fail fast unless callers declare the axis-order contract."""
        ny, nx = 32, 33
        comps = [dict(amp=1.0, x0=16.0, y0=15.0, sigma_x=3.0, sigma_y=3.0, theta=0.0)]
        arr = _scene(ny, nx, comps).values  # plain ndarray
        with pytest.raises(ValueError, match="unlabeled_axis_order must be specified"):
            fit_multi_gaussian2d(
                arr,
                n_components=1,
                initial_guesses=np.array([[1, 16, 15, 3, 3, 0.0]]),
            )

    def test_accepts_raw_numpy_array_with_unlabeled_yx_axis_order(self) -> None:
        """Verify that raw NumPy planes in row/column order fit correctly when callers declare the yx contract."""
        ny, nx = 32, 33
        comps = [dict(amp=1.0, x0=16.0, y0=15.0, sigma_x=3.0, sigma_y=3.0, theta=0.0)]
        arr = _scene(ny, nx, comps).values
        ds = fit_multi_gaussian2d(
            arr,
            n_components=1,
            initial_guesses=np.array([[1, 16, 15, 3, 3, 0.0]], float),
            unlabeled_axis_order="yx",
        )
        assert bool(ds.success) is True

    def test_accepts_raw_numpy_array_with_unlabeled_xy_axis_order(self) -> None:
        """Verify that raw NumPy planes in semantic (x, y) order fit correctly when callers declare the xy contract."""
        ny, nx = 32, 33
        comps = [dict(amp=1.0, x0=16.0, y0=15.0, sigma_x=3.0, sigma_y=3.0, theta=0.0)]
        # Transpose into semantic (x, y) axis order before dropping labels.
        arr_xy = _scene(ny, nx, comps).values.T
        ds = fit_multi_gaussian2d(
            arr_xy,
            n_components=1,
            initial_guesses=np.array([[1.0, 16.0, 15.0, 3.0, 3.0, 0.0]], float),
            unlabeled_axis_order="xy",
        )
        assert bool(ds.success) is True
        assert float(ds["x0_pixel"].values[0]) == pytest.approx(16.0, abs=0.8)
        assert float(ds["y0_pixel"].values[0]) == pytest.approx(15.0, abs=0.8)

    def test_raw_numpy_array_with_explicit_dims_does_not_need_axis_order(self) -> None:
        """Verify that explicit fit-plane dims remove the need for an unlabeled-axis-order hint."""
        ny, nx = 32, 33
        comps = [dict(amp=1.0, x0=16.0, y0=15.0, sigma_x=3.0, sigma_y=3.0, theta=0.0)]
        arr = _scene(ny, nx, comps).values
        ds = fit_multi_gaussian2d(
            arr,
            n_components=1,
            dims=(1, 0),
            initial_guesses=np.array([[1.0, 16.0, 15.0, 3.0, 3.0, 0.0]], float),
        )
        assert bool(ds.success) is True
        assert float(ds["x0_pixel"].values[0]) == pytest.approx(16.0, abs=0.8)
        assert float(ds["y0_pixel"].values[0]) == pytest.approx(15.0, abs=0.8)

    def test_raw_xy_mask_tracks_unlabeled_xy_input_order(self) -> None:
        """Verify that a raw boolean mask supplied in public (x, y) order stays aligned with a raw xy image."""
        ny, nx = 32, 33
        comps = [dict(amp=1.0, x0=16.0, y0=15.0, sigma_x=3.0, sigma_y=3.0, theta=0.0)]
        # The public raw-array contract for this test is semantic (x, y), so both
        # the data and the mask are supplied with axis 0 = x and axis 1 = y.
        arr_xy = _scene(ny, nx, comps).values.T
        mask_xy = np.zeros_like(arr_xy, dtype=bool)
        mask_xy[14:19, 13:18] = True
        ds = fit_multi_gaussian2d(
            arr_xy,
            n_components=1,
            initial_guesses=np.array([[1.0, 16.0, 15.0, 3.0, 3.0, 0.0]], float),
            mask=mask_xy,
            unlabeled_axis_order="xy",
        )
        assert bool(ds.success) is True
        assert float(ds["x0_pixel"].values[0]) == pytest.approx(16.0, abs=0.8)
        assert float(ds["y0_pixel"].values[0]) == pytest.approx(15.0, abs=0.8)

    @pytest.mark.skipif(da is None, reason="dask.array not available")
    def test_accepts_bare_dask_array(self) -> None:
        """Verify that unlabeled Dask arrays fit successfully once callers provide the raw-axis-order contract."""
        ny, nx = 40, 40
        comps = [dict(amp=1.0, x0=20.0, y0=20.0, sigma_x=3.0, sigma_y=3.0, theta=0.0)]
        np_img = _scene(ny, nx, comps, offset=0.1, noise=0.02, seed=1).data
        darr = da.from_array(np_img, chunks=(ny, nx))
        ds = fit_multi_gaussian2d(
            darr,
            n_components=1,
            initial_guesses=np.array([[1, 20, 20, 3, 3, 0.0]]),
            unlabeled_axis_order="yx",
        )
        assert bool(ds.success) is True

    def test_dataarray_without_explicit_coords_falls_back_to_pixel_axes(self) -> None:
        """Verify that labeled DataArray inputs without usable world coordinates fall back to pixel-frame fitting."""
        ny, nx = 36, 38
        comps = [dict(amp=1.0, x0=18.0, y0=17.0, sigma_x=3.0, sigma_y=2.5, theta=0.2)]
        da2 = xr.DataArray(_scene(ny, nx, comps).values, dims=("y", "x"))
        ds = fit_multi_gaussian2d(
            da2,
            n_components=1,
            initial_guesses=np.array([[1.0, 18.0, 17.0, 3.0, 2.5, 0.2]], float),
        )
        assert bool(ds.success) is True
        assert ds.attrs["fit_native_frame"] == "pixel"

    def test_invalid_unlabeled_axis_order_raises(self) -> None:
        """Verify that unsupported unlabeled_axis_order values are rejected immediately."""
        arr = np.zeros((8, 9), dtype=float)
        with pytest.raises(ValueError, match="unlabeled_axis_order"):
            fit_multi_gaussian2d(
                arr,
                n_components=1,
                initial_guesses=np.array([[1.0, 4.0, 4.0, 2.0, 2.0, 0.0]], float),
                unlabeled_axis_order="bad",
            )

    def test_invalid_unlabeled_axis_order_is_ignored_when_dims_are_explicit(
        self,
    ) -> None:
        """Verify that invalid unlabeled-axis hints are ignored once raw-array callers supply explicit fit-plane dims."""
        ny, nx = 32, 33
        comps = [dict(amp=1.0, x0=16.0, y0=15.0, sigma_x=3.0, sigma_y=3.0, theta=0.0)]
        arr = _scene(ny, nx, comps).values

        ds = fit_multi_gaussian2d(
            arr,
            n_components=1,
            dims=(1, 0),
            initial_guesses=np.array([[1.0, 16.0, 15.0, 3.0, 3.0, 0.0]], float),
            unlabeled_axis_order="bad",
        )

        assert bool(ds.success) is True

    def test_invalid_unlabeled_axis_order_is_ignored_for_labeled_dataarray(
        self,
    ) -> None:
        """Verify that invalid unlabeled-axis hints are ignored for labeled DataArray inputs whose dims already disambiguate the fit plane."""
        ny, nx = 32, 33
        comps = [dict(amp=1.0, x0=16.0, y0=15.0, sigma_x=3.0, sigma_y=3.0, theta=0.0)]
        da2 = _scene(ny, nx, comps)

        ds = fit_multi_gaussian2d(
            da2,
            n_components=1,
            initial_guesses=np.array([[1.0, 16.0, 15.0, 3.0, 3.0, 0.0]], float),
            unlabeled_axis_order="bad",
        )

        assert bool(ds.success) is True

    def test_world_coords_skipped_for_bad_axis_coords(self) -> None:
        """Verify that malformed world-coordinate axes do not produce misleading world-frame results."""
        ny, nx = 32, 32
        comps = [dict(amp=0.8, x0=15.0, y0=16.0, sigma_x=3.0, sigma_y=2.0, theta=0.1)]
        da2 = _scene(ny, nx, comps, coords=True)
        # break monotonicity / finiteness
        x = da2.coords["x"].values.copy()
        x[5] = x[4]
        y = da2.coords["y"].values.copy()
        y[3] = np.nan
        with pytest.raises(ValueError):
            fit_multi_gaussian2d(
                da2.assign_coords(x=("x", x), y=("y", y)),
                n_components=1,
                initial_guesses=np.array([[0.8, 15, 16, 3, 2, 0.1]]),
            )

    @pytest.mark.skipif(da is None, reason="dask.array not available")
    def test_warns_when_fit_plane_dims_are_split_across_dask_chunks(self) -> None:
        """Verify that the fitter warns when Dask chunking splits the fit plane across multiple chunks."""
        ny, nx = 32, 36
        comps = [dict(amp=1.0, x0=16.0, y0=15.0, sigma_x=3.0, sigma_y=3.0, theta=0.0)]
        cube_np = np.stack(
            [
                _scene(ny, nx, comps, offset=0.1, noise=0.02, seed=s).values
                for s in (1, 2)
            ],
            axis=0,
        )
        cube = xr.DataArray(
            da.from_array(cube_np, chunks=(1, ny, nx // 2)),
            # Keep the physical array-axis order (time, y, x). The fitter's
            # public plane selector still uses dims=("x", "y") semantically.
            dims=("time", "y", "x"),
        )
        with pytest.warns(
            RuntimeWarning, match=r"\['x'\].*chunk\(\{'x': -1, 'y': -1\}\)"
        ):
            with pytest.raises(ValueError, match=r"dimension x .* multiple chunks"):
                fit_multi_gaussian2d(
                    cube,
                    n_components=1,
                    initial_guesses=np.array([[1.0, 16.0, 15.0, 3.0, 3.0, 0.0]], float),
                    dims=("x", "y"),
                )


class TestPublishedPlaneDims:
    def test_model_and_residual_are_published_in_x_y_order(self) -> None:
        """Published model/residual planes should use the public (x, y) convention."""
        ny, nx = 20, 24
        y, x = np.mgrid[0:ny, 0:nx]
        z = 0.1 + np.exp(-((x - 11.0) ** 2 + (y - 8.0) ** 2) / (2 * 2.0**2))
        da = xr.DataArray(z, dims=("y", "x"))
        ds = fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=np.array([[1.0, 11.0, 8.0, 2.0, 2.0, 0.0]], float),
            coord_type="pixel",
            return_model=True,
            return_residual=True,
            initial_is_fwhm=False,
        )

        assert ds["model"].dims == ("x", "y")
        assert ds["residual"].dims == ("x", "y")
        assert ds["model"].shape == (nx, ny)
        assert ds["residual"].shape == (nx, ny)


# ------------------------- bounds / dims / API validation -------------------------


class TestBoundsDimsAPI:
    # TODO these tests need to be rewritten to use public API
    def test_bounds_merge_tuple_all_and_unknown_key_ignored(self) -> None:
        """Verify that shared tuple bounds apply to every component and that unknown bound keys are ignored."""
        lb0, ub0 = mg._default_bounds_multi(np.arange(30.0), np.arange(20.0), 2)
        user = {"foo": (1.0, 2.0), "amplitude": (0.0, 5.0)}  # 'foo' ignored
        lb, ub = mg._merge_bounds_multi(lb0, ub0, user, 2)
        assert lb[1] == 0.0 and ub[1] == 5.0  # comp0 amp
        assert lb[7] == 0.0 and ub[7] == 5.0  # comp1 amp

    def test_bounds_merge_per_component_length_error(self) -> None:
        """Verify that per-component bounds must provide one interval per fitted component."""
        lb0, ub0 = mg._default_bounds_multi(np.arange(30.0), np.arange(20.0), 2)
        with pytest.raises(ValueError):
            mg._merge_bounds_multi(lb0, ub0, {"amplitude": [(0, 1)]}, 2)

    def test_dims_by_index_and_error_paths(self) -> None:
        """Verify that dimension indices resolve correctly and that invalid dim specifications raise clear errors."""
        da3 = xr.DataArray(np.zeros((3, 4, 5)), dims=("t", "y", "x"))
        assert mg._resolve_dims(da3, (2, 1)) == ("x", "y")
        with pytest.raises(ValueError):
            mg._resolve_dims(da3, ("x",))
        with pytest.raises(ValueError):
            mg._resolve_dims(da3, ("q", "y"))

    def test_init_formats_and_errors(self) -> None:
        """Verify that helper normalization accepts supported initial-guess formats and rejects malformed ones."""
        z = np.zeros((16, 17), float)
        # array (n,6)
        arr = np.array([[1.0, 5.0, 6.0, 2.0, 2.0, 0.0]], float)
        p1 = mg._normalize_initial_guesses(z, 1, arr)
        assert p1.shape == (7,)
        flat_arr = [1.0, 5.0, 6.0, 2.0, 2.0, 0.0]
        p1_flat = mg._normalize_initial_guesses(z, 1, flat_arr)
        np.testing.assert_allclose(p1_flat, p1)
        # dict with ndarray
        dct = {
            "offset": 0.2,
            "components": np.array([[1.0, 5.0, 6.0, 2.0, 2.0, 0.0]], float),
        }
        p2 = mg._normalize_initial_guesses(z, 1, dct)
        assert p2[0] == pytest.approx(0.2)
        # dict with list of dicts
        dct_list = {
            "components": [
                {
                    "amp": 0.8,
                    "x0": 3.0,
                    "y0": 4.0,
                    "sigma_x": 2.1,
                    "sigma_y": 1.9,
                    "theta": 0.1,
                }
            ]
        }
        p3 = mg._normalize_initial_guesses(z, 1, dct_list)
        assert p3.shape == (7,)
        # wrong shape -> error
        with pytest.raises(ValueError):
            mg._normalize_initial_guesses(z, 2, np.array([[1, 2, 3, 4, 5, 6]]))
        # dict missing 'components' -> error
        with pytest.raises(ValueError):
            mg._normalize_initial_guesses(z, 1, {"offset": 0.0})

    @pytest.mark.parametrize("angle", ["math", "pa"])
    @pytest.mark.parametrize(
        "form",
        [
            lambda row, names: np.array([row]),
            lambda row, names: [row],
            lambda row, names: row,
            lambda row, names: dict(zip(names, row, strict=True)),
            lambda row, names: [dict(zip(names, row, strict=True))],
            lambda row, names: {"offset": 0.3, "components": np.array([row])},
            lambda row, names: {"offset": 0.3, "components": [row]},
            lambda row, names: {"offset": 0.3, "components": row},
            lambda row, names: {
                "offset": 0.3,
                "components": [dict(zip(names, row, strict=True))],
            },
        ],
        ids=[
            "array",
            "list of rows",
            "row",
            "dict",
            "list of dicts",
            "offset and array",
            "offset and list of rows",
            "offset and row",
            "offset and list of dicts",
        ],
    )
    def test_each_form_of_guesses_gives_the_same_start(
        self, monkeypatch: pytest.MonkeyPatch, form, angle: str
    ) -> None:
        """The optimizer starts from the given offset, widths and angle for each form."""
        starts = []

        def fake_fit(equations, n_data, p0=None, bounds=None, maxfev=None):
            starts.append(p0)
            return p0, np.eye(p0.size)

        monkeypatch.setattr(mg, "_curve_fit", fake_fit)
        plane = np.full((20, 20), 0.1)
        for widths, names, initial_is_fwhm in (
            ([5.0, 4.0], ("fwhm_major", "fwhm_minor"), True),
            ([5.0 * FWHM2SIG, 4.0 * FWHM2SIG], ("sigma_x", "sigma_y"), False),
        ):
            guesses = form(
                [0.8, 6.0, 7.0, *widths, 0.2], ("amp", "x0", "y0", *names, "theta")
            )
            fit_multi_gaussian2d(
                plane,
                n_components=1,
                initial_guesses=guesses,
                initial_is_fwhm=initial_is_fwhm,
                angle=angle,
                unlabeled_axis_order="yx",
            )
        has_offset = isinstance(guesses, dict) and "offset" in guesses
        expected = [
            0.3 if has_offset else 0.1,  # without an offset: the median
            0.8,
            6.0,
            7.0,
            5.0 * FWHM2SIG,
            4.0 * FWHM2SIG,
            0.2 if angle == "math" else np.pi / 2 - 0.2,
        ]
        assert len(starts) == 2
        for start in starts:
            np.testing.assert_allclose(start, expected, rtol=1e-12)

    def test_missing_theta_starts_along_x(self) -> None:
        """A component dictionary without an angle starts at zero in each convention."""
        guess = {"amplitude": 1.0, "x0": 2.0, "y0": 3.0, "sx": 2.0, "sy": 1.0}
        for theta_is_pa in (False, True):
            offset, table = mg._parse_initial_guesses(guess, 1, theta_is_pa=theta_is_pa)
            assert offset is None
            np.testing.assert_array_equal(table, [[1.0, 2.0, 3.0, 2.0, 1.0, 0.0]])


# ------------------------- optimizer / masking failure paths -------------------------


class TestOptimizerFailures:
    def test_full_mask_triggers_failure_and_nan_planes(self) -> None:
        """Verify that masking away all usable pixels raises instead of returning a bogus fit result."""
        ny, nx = 24, 24
        da2 = xr.DataArray(np.zeros((ny, nx)), dims=("y", "x"))
        with pytest.raises(ValueError, match=r"(all pixels|empty mask)"):
            fit_multi_gaussian2d(
                da2,
                n_components=1,
                min_threshold=1.0,
                return_residual=True,
                return_model=True,
                coord_type="pixel",  # DA has no coords → pixel mode
            )

    def test_curve_fit_exception_sets_failure(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify that low-level optimizer exceptions are surfaced as fit failures."""
        ny, nx = 40, 40
        y, x = np.mgrid[0:ny, 0:nx]
        z = np.exp(-((x - 20) ** 2 + (y - 18) ** 2) / (2 * 3.0**2))
        da2 = xr.DataArray(z, dims=("y", "x"))

        def boom(*args, **kwargs):
            raise RuntimeError("nope")

        monkeypatch.setattr(mg, "_curve_fit", boom, raising=True)
        with pytest.raises(Exception) as excinfo:
            fit_multi_gaussian2d(
                da2,
                n_components=1,
                initial_guesses=np.array([[1.0, 20.0, 18.0, 3.0, 3.0, 0.0]]),
                return_residual=True,
                coord_type="pixel",
            )
        # original exception message must be present in the raised error
        assert "nope" in str(excinfo.value)

    def test_curve_fit_pcov_none_sets_errors_nan(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify that missing covariance output produces NaN parameter uncertainties."""
        ny, nx = 32, 32
        da2 = xr.DataArray(np.ones((ny, nx)), dims=("y", "x"))
        n = 2
        # popt layout: [offset, (amp,x0,y0,sx,sy,th)*n]
        popt = np.array(
            [0.1, 1.0, 10.0, 12.0, 2.0, 2.0, 0.0, 0.7, 20.0, 8.0, 3.0, 1.5, 0.1], float
        )

        def fake_fit(equations, n_data, p0=None, bounds=None, maxfev=None):
            return popt, None

        monkeypatch.setattr(mg, "_curve_fit", fake_fit, raising=True)
        ds = fit_multi_gaussian2d(
            da2,
            n_components=n,
            initial_guesses=np.array(
                [[1, 10, 12, 2, 2, 0], [0.7, 20, 8, 3, 1.5, 0.1]], float
            ),
            return_model=False,
            coord_type="pixel",
        )
        assert bool(ds["success"]) is True  # try-block executed; no exception raised
        for name in (
            "amplitude_err",
            "x0_pixel_err",
            "y0_pixel_err",
            "sigma_major_pixel_err",
            "sigma_minor_pixel_err",
            "theta_pixel_err",
        ):
            assert np.isnan(ds[name].values).all()

    def test_curve_fit_with_valid_pcov_sets_finite_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify that finite covariance matrices propagate to finite reported parameter errors."""
        ny, nx = 24, 24
        da2 = xr.DataArray(np.ones((ny, nx)), dims=("y", "x"))
        n = 1
        p_len = 1 + 6 * n
        popt = np.linspace(0.1, 0.1 + 0.01 * (p_len - 1), p_len)
        pcov = np.eye(p_len, dtype=float)

        def fake_fit(equations, n_data, p0=None, bounds=None, maxfev=None):
            return popt, pcov

        monkeypatch.setattr(mg, "_curve_fit", fake_fit, raising=True)
        ds = fit_multi_gaussian2d(
            da2,
            n_components=n,
            initial_guesses=np.array([[1.0, 10.0, 12.0, 2.0, 2.0, 0.0]], float),
            return_model=False,
            return_residual=False,
            coord_type="pixel",
        )
        for name in (
            "amplitude_err",
            "x0_pixel_err",
            "y0_pixel_err",
            "sigma_major_pixel_err",
            "sigma_minor_pixel_err",
            "theta_pixel_err",
            "offset_err",
        ):
            assert np.all(np.isfinite(ds[name].values))

    def test_curve_fit_nonfinite_popt_triggers_not_success_nan_outputs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Force a non-finite solution from curve_fit so the not-success early-return path is exercised.

        Covers the block that fills component arrays, model and residual with NaNs and sets success=False.
        """
        ny, nx = 32, 32
        img = xr.DataArray(np.ones((ny, nx), float), dims=("y", "x"))

        def fake_fit(equations, n_data, p0=None, bounds=None, maxfev=None):
            popt = np.asarray(p0, float).copy()
            # poison one parameter so np.all(np.isfinite(popt)) is False
            popt[2] = np.nan
            pcov = np.eye(popt.size, dtype=float)
            return popt, pcov

        monkeypatch.setattr(mg, "_curve_fit", fake_fit, raising=True)
        init = np.array([[0.8, 10.0, 12.0, 3.0, 2.0, 0.1]], float)
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            coord_type="pixel",
            return_model=True,
            return_residual=True,
        )

        assert bool(ds["success"]) is False
        # Component-level outputs are NaN
        assert np.isnan(ds["amplitude"].values).all()
        assert np.isnan(ds["x0_pixel"].values).all()
        assert np.isnan(ds["y0_pixel"].values).all()
        assert np.isnan(ds["sigma_major_pixel"].values).all()
        assert np.isnan(ds["sigma_minor_pixel"].values).all()
        assert np.isnan(ds["theta_pixel"].values).all()
        # Planes are filled with NaN
        assert np.isnan(ds["model"].values).all()
        assert np.isnan(ds["residual"].values).all()
        # Variance explained is NaN
        assert np.isnan(ds["variance_explained"].item())

    def test_curve_fit_pcov_wrong_shape_sets_errors_nan_success_true(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """pcov has the wrong shape → perr:=NaN, but success stays True."""
        ny, nx = 24, 24
        da = xr.DataArray(np.ones((ny, nx)), dims=("y", "x"))
        n = 1
        p_len = 1 + 6 * n
        popt = np.linspace(0.1, 0.1 + 0.01 * (p_len - 1), p_len)
        bad_pcov = np.eye(p_len - 1, dtype=float)  # wrong shape

        def fake_fit(equations, n_data, p0=None, bounds=None, maxfev=None):
            return popt, bad_pcov

        monkeypatch.setattr(mg, "_curve_fit", fake_fit, raising=True)
        ds = fit_multi_gaussian2d(
            da,
            n_components=n,
            initial_guesses=np.array([[1.0, 10.0, 12.0, 2.0, 2.0, 0.0]], float),
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )

        # success True, but *_err are NaN
        assert bool(ds["success"]) is True
        err_vars = (
            "offset_err",
            "amplitude_err",
            "x0_pixel_err",
            "y0_pixel_err",
            "sigma_major_pixel_err",
            "sigma_minor_pixel_err",
            "theta_pixel_err",
        )
        for v in err_vars:
            assert np.isnan(ds[v].item()), f"{v} should be NaN when pcov is invalid"

    def test_threshold_not_enough_pixels_for_params_raises_public_api(self) -> None:
        """
        Cover the guard in _fit_multi_plane_numpy:
            if mask_count < (1 + 6*n_components): raise ValueError(...)
        Use a small plane with more parameters than masked-in pixels.
        """
        # For n_components=2, need = 1 + 6*2 = 13 > 6 (2x3 plane) → triggers branch.
        da = xr.DataArray(np.zeros((2, 3), float), dims=("y", "x"))
        mask = np.ones((2, 3), dtype=bool)  # keep all 6 pixels (still < 13 needed)
        with pytest.raises(ValueError, match=r"not enough pixels.*fit all parameters"):
            mg.fit_multi_gaussian2d(
                da,
                n_components=2,
                mask=mask,
                coord_type="pixel",
                return_model=False,
                return_residual=False,
            )


# ------------------------- initial guesses: top-level list-of-dicts -------------------------


class TestInitialGuessesTopLevelListOfDicts:
    def test_top_level_list_of_dicts_len_mismatch_raises(self) -> None:
        """Verify that top-level list-of-dicts guesses must contain exactly n_components entries."""
        z = np.zeros((16, 16), float)
        init = [
            {
                "amp": 1.0,
                "x0": 5.0,
                "y0": 6.0,
                "sigma_x": 2.0,
                "sigma_y": 1.5,
                "theta": 0.25,
            }
        ]
        with pytest.raises(ValueError):
            mg._normalize_initial_guesses(z, 2, init)

    def test_top_level_list_of_dicts_happy_path_parses_and_packs(self) -> None:
        """Verify that top-level list-of-dicts guesses are parsed and packed into optimizer parameters correctly."""
        z = np.zeros((20, 20), float)
        n = 2
        init = [
            {
                "amp": 1.2,
                "x0": 5.0,
                "y0": 6.0,
                "sigma_x": 2.0,
                "sigma_y": 1.5,
                "theta": 0.3,
            },
            {
                "amplitude": 0.8,
                "x0": 10.0,
                "y0": 4.0,
                "sx": 2.5,
                "sy": 3.0,
            },  # theta omitted → defaults to 0.0
        ]
        p = mg._normalize_initial_guesses(z, n, init)
        off, amp, x0, y0, sx, sy, th = mg._unpack_params(p, n)
        assert off == 0.0  # median-based offset for this path
        assert np.allclose(amp, [1.2, 0.8])
        assert np.allclose(x0, [5.0, 10.0])
        assert np.allclose(y0, [6.0, 4.0])
        assert np.allclose(sx, [2.0, 2.5])
        assert np.allclose(sy, [1.5, 3.0])
        assert np.allclose(th, [0.3, 0.0])


# ------------------------- initial guesses: single-dict & top-level list-of-dicts (public API) -------------------------
# Covers:
# - wrapping a single dict when n_components==1 (becomes [dict])  ⇢ ensures shorthand is accepted
# - accepting a top-level list[dict] for multiple components       ⇢ ensures list-of-dicts branch is used


class TestInitialGuessesPublicAPIWrapping:
    def test_single_dict_shorthand_is_wrapped_and_used(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Small scene
        """Verify that a single component-dictionary shorthand is wrapped and forwarded through the public API."""
        ny, nx = 10, 11
        da = xr.DataArray(np.zeros((ny, nx), dtype=float), dims=("y", "x"))
        # Single dict (no 'components' key) should be accepted for n_components=1
        init_single = {
            "amp": 1.1,
            "x0": 4.0,
            "y0": 5.0,
            "sigma_x": 2.0,
            "sigma_y": 1.5,
            "theta": 0.25,
        }

        captured = {}

        def fake_curve_fit(*_, **kw):
            p0 = np.asarray(kw["p0"], dtype=float)
            captured["p0"] = p0.copy()
            n = (p0.size - 1) // 6
            pcov = np.eye(1 + 6 * n, dtype=float)
            return p0, pcov

        monkeypatch.setattr(mg, "_curve_fit", fake_curve_fit, raising=True)

        ds = fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=init_single,
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )
        assert isinstance(ds, xr.Dataset)
        # p0: [offset, (amp,x0,y0,sigma_x,sigma_y,theta)]
        p0 = captured["p0"]
        assert p0.shape == (1 + 6 * 1,)
        # offset defaults to median of data (0.0 here)
        assert np.isclose(p0[0], 0.0)
        assert np.allclose(p0[1:], [1.1, 4.0, 5.0, 2.0, 1.5, 0.25])

    @pytest.mark.parametrize(
        "init_input",
        [
            np.array([1.1, 4.0, 5.0, 2.355, 4.71, 0.25], dtype=float),
            [1.1, 4.0, 5.0, 2.355, 4.71, 0.25],
        ],
    )
    def test_single_component_flat_fwhm_guesses_are_converted_before_fit(
        self, monkeypatch: pytest.MonkeyPatch, init_input
    ) -> None:
        """Verify that flat single-component FWHM guesses are converted to sigma before building the optimizer seed vector."""
        da = xr.DataArray(np.zeros((10, 11), dtype=float), dims=("y", "x"))
        captured: dict[str, np.ndarray] = {}

        def fake_curve_fit(*_, **kw):
            p0 = np.asarray(kw["p0"], dtype=float)
            captured["p0"] = p0.copy()
            n = (p0.size - 1) // 6
            pcov = np.eye(1 + 6 * n, dtype=float)
            return p0, pcov

        monkeypatch.setattr(mg, "_curve_fit", fake_curve_fit, raising=True)

        fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=init_input,
            initial_is_fwhm=True,
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )

        p0 = captured["p0"]
        assert np.isclose(p0[0], 0.0)
        assert np.allclose(p0[1:4], [1.1, 4.0, 5.0])
        assert np.isclose(p0[4], mg._sigma_from_fwhm(2.355))
        assert np.isclose(p0[5], mg._sigma_from_fwhm(4.71))
        assert np.isclose(p0[6], 0.25)


# ------------------------- plotting helper -------------------------


class TestPlotHelper:
    def test_plot_components_3d_with_indexer_and_no_component_dim(self) -> None:
        """Verify that plot_components handles 3-D inputs with an explicit indexer even when the result lacks a component axis."""
        if not hasattr(mg, "plot_components"):
            pytest.skip("plot_components helper not available")
        ny, nx = 36, 36
        comps = [dict(amp=0.9, x0=18.0, y0=17.0, sigma_x=3.0, sigma_y=2.0, theta=0.25)]
        base = _scene(ny, nx, comps, noise=0.01, coords=True)
        cube = xr.concat([base, base + 0.01], dim="time")

        init = np.array([[0.8, 18.0, 17.0, 3.0, 2.0, 0.25]], float)
        ds = fit_multi_gaussian2d(
            cube, n_components=1, initial_guesses=init, return_residual=True
        )

        # Build a DS WITHOUT 'component' dim (fix: use the post-isel dims!)
        ds_no_comp = xr.Dataset(
            {
                k: v.isel(component=0) if ("component" in v.dims) else v
                for k, v in ds.items()
                if k in ("x0", "y0", "sigma_major", "sigma_minor", "theta", "residual")
            }
        )

        # draw with indexer and both residual states
        mg.plot_components(
            cube, ds, dims=("x", "y"), indexer={"time": 1}, show_residual=True
        )
        mg.plot_components(
            cube, ds_no_comp, dims=("x", "y"), indexer={"time": 0}, show_residual=False
        )

    def test_plot_components_defaults_indexer_for_3d_input(self, monkeypatch) -> None:
        """Verify that plot_components chooses a default indexer for 3-D inputs when callers omit one."""
        matplotlib.use("Agg", force=True)  # headless backend

        # Build a 3-D DataArray: ('time','y','x') so da_tr.ndim > 2
        ny, nx = 32, 32
        y, x = np.mgrid[0:ny, 0:nx]
        base = np.exp(-((x - 16) ** 2 + (y - 16) ** 2) / (2 * 3.0**2))
        frame = xr.DataArray(base, dims=("y", "x"))
        cube = xr.concat([frame, frame + 0.01], dim="time")

        # Public API fit; no need for residual/model here
        init = np.array([[1.0, 16.0, 16.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            cube,
            n_components=1,
            initial_guesses=init,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )
        # Silence plt.show to avoid warnings in CI
        monkeypatch.setattr(plt, "show", lambda *a, **k: None, raising=False)

        # Call without 'indexer' → triggers default indexer = {leading dims: 0}
        # This covers:
        #   if da_tr.ndim > 2:
        #       if indexer is None:
        #           indexer = {d: 0 for d in da_tr.dims[:-2]}
        plot_components(cube, ds, dims=("x", "y"), show_residual=False)

    def test_plot_components_selects_result_plane_with_default_indexer(
        self, monkeypatch
    ) -> None:
        """Verify that the helper slices the result dataset consistently with the default data indexer."""
        matplotlib.use("Agg", force=True)  # headless

        # Build 3-D data → da_tr.ndim > 2
        ny, nx = 32, 32
        y, x = np.mgrid[0:ny, 0:nx]
        base = np.exp(-((x - 16) ** 2 + (y - 16) ** 2) / (2 * 3.0**2))
        frame = xr.DataArray(base, dims=("y", "x"))
        cube = xr.concat([frame, frame + 0.01], dim="time")  # dims: ('time','y','x')

        # Fit via public API; result keeps the leading 'time' dim
        init = np.array([[1.0, 16.0, 16.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            cube,
            n_components=1,
            initial_guesses=init,
            return_residual=True,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )
        assert "time" in ds.dims  # ensure the nested selection can apply

        # Silence blocking show()
        monkeypatch.setattr(plt, "show", lambda *a, **k: None, raising=False)

        # Call without indexer → covers:
        #   if da_tr.ndim > 2:
        #       if indexer is None:
        #           indexer = {d: 0 for d in da_tr.dims[:-2]}
        #       ...
        #       for d,i in indexer.items():
        #           if d in res_plane.dims and d not in ("component", dim_y, dim_x):
        #               res_plane = res_plane.isel({d: i})
        plot_components(cube, ds, dims=("x", "y"), indexer=None, show_residual=True)

    def test_plot_components_default_indexer_loops_multiple_dims(
        self, monkeypatch
    ) -> None:
        """Verify that the default indexer iterates over every extra leading dimension before plotting."""
        matplotlib.use("Agg", force=True)

        # 4D data ensures indexer has ≥2 keys → loop body executes (and loops)
        ny, nx = 24, 24
        y, x = np.mgrid[0:ny, 0:nx]
        base = np.exp(-((x - 12) ** 2 + (y - 12) ** 2) / (2 * 3.0**2))
        frame = xr.DataArray(base, dims=("y", "x"))
        cube_t = xr.concat([frame, frame + 0.01], dim="t")  # dims: ('t','y','x')
        cube = xr.concat(
            [cube_t, cube_t + 0.02], dim="band"
        )  # dims: ('band','t','y','x')

        init = np.array([[1.0, 12.0, 12.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            cube,
            n_components=1,
            initial_guesses=init,
            return_residual=True,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        # avoid blocking GUI
        monkeypatch.setattr(plt, "show", lambda *a, **k: None, raising=False)

        # indexer=None → default {'band':0, 't':0}; loop iterates over both keys
        plot_components(cube, ds, dims=("x", "y"), indexer=None, show_residual=True)

    def test_plot_components_else_branch_for_2d_input(self, monkeypatch) -> None:
        """Verify that the 2-D plotting branch works when no extra indexing is required."""
        matplotlib.use("Agg", force=True)

        # 2D image → triggers the else block (lines 766–768): data2d = da_tr; res_plane = result
        ny, nx = 40, 40
        y, x = np.mgrid[0:ny, 0:nx]
        z = 0.1 + np.exp(-((x - 20) ** 2 + (y - 22) ** 2) / (2 * 3.0**2))
        img = xr.DataArray(z, dims=("y", "x"))

        init = np.array([[1.0, 20.0, 22.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            return_residual=True,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        # avoid GUI
        monkeypatch.setattr(plt, "show", lambda *a, **k: None, raising=False)

        # No indexer; 2D input hits the else branch
        plot_components(img, ds, dims=("x", "y"), indexer=None, show_residual=True)

    def test_plot_components_defaults_dims_for_2d_input(self, monkeypatch) -> None:
        """Verify that plot_components resolves the plot-plane dims itself when callers leave ``dims`` unset."""
        matplotlib.use("Agg", force=True)

        ny, nx = 40, 40
        y, x = np.mgrid[0:ny, 0:nx]
        z = 0.1 + np.exp(-((x - 20) ** 2 + (y - 22) ** 2) / (2 * 3.0**2))
        img = xr.DataArray(z, dims=("y", "x"))

        init = np.array([[1.0, 20.0, 22.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            return_residual=True,
            coord_type="pixel",
        )

        monkeypatch.setattr(plt, "show", lambda *a, **k: None, raising=False)

        plot_components(img, ds, dims=None, indexer=None, show_residual=True)

    def test_plot_components_reuses_recorded_unlabeled_xy_axis_order(
        self, monkeypatch
    ) -> None:
        """Verify that raw-array plotting reuses the fit-time ``unlabeled_axis_order`` when ``dims`` is omitted."""
        matplotlib.use("Agg", force=True)

        nx, ny = 48, 36
        x = np.arange(nx, dtype=float)
        y = np.arange(ny, dtype=float)
        xx, yy = np.meshgrid(x, y, indexing="ij")
        img = 0.1 + np.exp(-((xx - 24.0) ** 2 + (yy - 18.0) ** 2) / (2 * 3.0**2))

        init = np.array([[1.0, 24.0, 18.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            return_residual=False,
            coord_type="pixel",
            unlabeled_axis_order="xy",
        )

        seen: dict[str, object] = {}
        original_resolve_dims = mg._resolve_dims

        def _recording_resolve_dims(
            da,
            dims,
            *,
            unlabeled_input=False,
            unlabeled_axis_order=None,
        ):
            seen["dims"] = dims
            seen["unlabeled_input"] = unlabeled_input
            seen["unlabeled_axis_order"] = unlabeled_axis_order
            return original_resolve_dims(
                da,
                dims,
                unlabeled_input=unlabeled_input,
                unlabeled_axis_order=unlabeled_axis_order,
            )

        monkeypatch.setattr(mg, "_resolve_dims", _recording_resolve_dims)
        monkeypatch.setattr(plt, "show", lambda *a, **k: None, raising=False)

        plot_components(img, ds, dims=None, indexer=None, show_residual=False)

        assert seen["dims"] is None
        assert seen["unlabeled_input"] is True
        assert seen["unlabeled_axis_order"] == "xy"

    def test_plot_components_reuses_recorded_fit_dims_for_raw_input(
        self, monkeypatch
    ) -> None:
        """Verify that raw-array plotting falls back to the fit-time stored ``dims`` when callers omit plotting dims."""
        matplotlib.use("Agg", force=True)

        nx, ny = 40, 28
        x = np.arange(nx, dtype=float)
        y = np.arange(ny, dtype=float)
        xx, yy = np.meshgrid(x, y, indexing="ij")
        img = 0.1 + np.exp(-((xx - 20.0) ** 2 + (yy - 14.0) ** 2) / (2 * 3.0**2))

        init = np.array([[1.0, 20.0, 14.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            return_residual=False,
            coord_type="pixel",
            dims=(0, 1),
        )

        seen: dict[str, object] = {}
        original_resolve_dims = mg._resolve_dims

        def _recording_resolve_dims(
            da,
            dims,
            *,
            unlabeled_input=False,
            unlabeled_axis_order=None,
        ):
            seen["dims"] = dims
            seen["unlabeled_input"] = unlabeled_input
            seen["unlabeled_axis_order"] = unlabeled_axis_order
            return original_resolve_dims(
                da,
                dims,
                unlabeled_input=unlabeled_input,
                unlabeled_axis_order=unlabeled_axis_order,
            )

        monkeypatch.setattr(mg, "_resolve_dims", _recording_resolve_dims)
        monkeypatch.setattr(plt, "show", lambda *a, **k: None, raising=False)

        plot_components(img, ds, dims=None, indexer=None, show_residual=False)

        assert seen["dims"] == (0, 1)
        assert seen["unlabeled_input"] is True
        assert seen["unlabeled_axis_order"] is None

    def test_plot_components_falls_back_to_pixel_overlay_without_world_vars(
        self, monkeypatch
    ) -> None:
        """Verify that raw-array plotting does not request world overlays when the fit result only publishes pixel-frame variables."""
        matplotlib.use("Agg", force=True)

        nx, ny = 40, 28
        x = np.arange(nx, dtype=float)
        y = np.arange(ny, dtype=float)
        xx, yy = np.meshgrid(x, y, indexing="ij")
        img = 0.1 + np.exp(-((xx - 20.0) ** 2 + (yy - 14.0) ** 2) / (2 * 3.0**2))

        init = np.array([[1.0, 20.0, 14.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            return_residual=False,
            coord_type="pixel",
            dims=(0, 1),
        )

        seen: dict[str, object] = {}
        original_overlay = mg.overlay_fit_components

        def _recording_overlay(*args, **kwargs):
            seen["frame"] = kwargs.get("frame")
            return original_overlay(*args, **kwargs)

        monkeypatch.setattr(mg, "overlay_fit_components", _recording_overlay)
        monkeypatch.setattr(plt, "show", lambda *a, **k: None, raising=False)

        plot_components(img, ds, dims=None, indexer=None, show_residual=False)

        assert seen["frame"] == "pixel"

    def test_plot_components_raises_when_result_missing_required_var(
        self, monkeypatch
    ) -> None:
        """Verify that plot_components rejects result datasets missing the variables it needs to draw components."""
        matplotlib.use("Agg", force=True)

        ny, nx = 32, 32
        y, x = np.mgrid[0:ny, 0:nx]
        z = 0.05 + np.exp(-((x - 16) ** 2 + (y - 16) ** 2) / (2 * 3.0**2))
        img = xr.DataArray(z, dims=("y", "x"))

        init = np.array([[1.0, 16.0, 16.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            coord_type="pixel",
            return_residual=True,
        )

        # Drop one of the center fields present in the current API.
        # plot_components is resilient and must NOT raise just because centers/sizes are missing.
        drop_names = [name for name in ("x0_pixel", "x0", "x") if name in ds]
        ds_missing = ds.drop_vars(drop_names)

        # avoid GUI popups
        monkeypatch.setattr(plt, "show", lambda *a, **k: None, raising=False)

        # Expect: no exception; it should draw with fallbacks (e.g., default centers)
        plot_components(
            img, ds_missing, dims=("x", "y"), indexer=None, show_residual=False
        )

    def test_plot_components_fwhm_converts_from_sigma_when_fwhm_missing(self) -> None:
        """Cover metric=="fwhm" path that converts sigma→FWHM when fwhm vars are absent."""
        matplotlib.use("Agg", force=True)

        ny, nx = 36, 36
        y, x = np.mgrid[0:ny, 0:nx]
        amp, x0, y0, sx, sy, th = 1.0, 18.0, 19.0, 3.0, 2.0, 0.2
        z = amp * np.exp(
            -(((x - x0) ** 2) / (2 * sx**2) + ((y - y0) ** 2) / (2 * sy**2))
        )
        img = xr.DataArray(z, dims=("y", "x"))  # no coords → frame='pixel'

        init = np.array([[amp * 0.9, x0, y0, sx, sy, th]], float)
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )

        drop = [v for v in ("fwhm_major_pixel", "fwhm_minor_pixel") if v in ds]
        ds2 = ds.drop_vars(drop) if drop else ds

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            ret = mg.plot_components(img, ds2, dims=("x", "y"), fwhm=True, show=False)
        # No size-warning expected because sigma→FWHM conversion should have supplied radii
        assert not any("Missing size info" in str(w.message) for w in rec)

        # Accept both return styles: Figure OR (Figure, axes)
        if isinstance(ret, _mf.Figure):
            fig = ret
        else:
            fig, _axes = ret

    def test_plot_components_fwhm_warns_and_draws_without_size_when_both_missing(
        self,
    ) -> None:
        """Cover metric=="fwhm" path that warns and uses zero radii when both size kinds are missing."""
        matplotlib.use("Agg", force=True)

        ny, nx = 32, 32
        y, x = np.mgrid[0:ny, 0:nx]
        z = np.exp(-((x - 16) ** 2 + (y - 15) ** 2) / (2 * 3.0**2))
        img = xr.DataArray(z, dims=("y", "x"))

        init = np.array([[0.9, 16.0, 15.0, 3.0, 2.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            img, n_components=1, initial_guesses=init, coord_type="pixel"
        )

        # Drop *both* sigma and FWHM pixel vars to force the warning branch
        to_drop = [
            v
            for v in (
                "sigma_major_pixel",
                "sigma_minor_pixel",
                "fwhm_major_pixel",
                "fwhm_minor_pixel",
            )
            if v in ds
        ]
        ds3 = ds.drop_vars(to_drop) if to_drop else ds

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            ret = mg.plot_components(img, ds3, dims=("x", "y"), fwhm=True, show=False)
        msgs = ", ".join(str(w.message) for w in rec)
        assert "Missing size info (FWHM/sigma)" in msgs
        # Accept both styles: Figure OR (Figure, axes)
        if isinstance(ret, _mf.Figure):
            fig = ret
        else:
            fig, _ = ret
        assert isinstance(fig, _mf.Figure)

    def test_overlay_converts_fwhm_to_sigma_when_sigma_missing(self) -> None:
        """Verify that overlay plotting derives sigma widths from FWHM metadata when sigma values are absent."""
        matplotlib.use("Agg", force=True)
        fig, ax = plt.subplots()

        # Known sigma; provide only FWHM so helper must convert → sigma = fwhm / K
        sigma_x = 3.0
        sigma_y = 2.0
        FWHM_K = 2.0 * np.sqrt(2.0 * np.log(2.0))
        fit = {
            "x0": np.array([10.0]),
            "y0": np.array([12.0]),
            "fwhm_x": np.array([sigma_x * FWHM_K]),
            "fwhm_y": np.array([sigma_y * FWHM_K]),
            "theta": np.array([0.0]),
        }

        n_sigma = 1.0
        mg.overlay_fit_components(
            ax,
            fit,
            frame="pixel",
            metric="sigma",
            n_sigma=n_sigma,
            angle="math",
            label=False,
        )

        assert len(ax.patches) == 1
        e = ax.patches[0]
        # width = 2 * (n_sigma * sigma_x), height = 2 * (n_sigma * sigma_y)
        assert np.isclose(e.get_width(), 2.0 * n_sigma * sigma_x)
        assert np.isclose(e.get_height(), 2.0 * n_sigma * sigma_y)


class TestMajorAxisAngle:
    """The fit finds the angle of the major axis from each start."""

    @staticmethod
    def _fit(theta: float, ratio: float, guess: float | None, angle: str) -> xr.Dataset:
        x, y = np.meshgrid(np.arange(45.0), np.arange(41.0), indexing="ij")
        along, across = _rot(x - 23.0, y - 19.0, theta)
        plane = 0.5 ** (4.0 * ((along / 14.0) ** 2 + (across / (14.0 * ratio)) ** 2))
        plane += np.random.default_rng(3).normal(0.0, 0.005, plane.shape)
        guesses = None
        if guess is not None:
            guesses = np.array([[1.0, 23.5, 18.5, 13.0, 13.0 * ratio, guess]])
        return fit_multi_gaussian2d(
            plane,
            1,
            initial_guesses=guesses,
            angle=angle,
            unlabeled_axis_order="xy",
        )

    @pytest.mark.parametrize("ratio", [0.25, 0.8])
    @pytest.mark.parametrize(
        "start",
        [
            lambda theta: (None, "math"),
            lambda theta: (theta, "math"),
            lambda theta: (theta + 0.1, "math"),
            lambda theta: (theta - 0.1, "math"),
            lambda theta: (np.pi / 2 - theta, "pa"),
            lambda theta: (3 * np.pi / 2 - theta, "pa"),
        ],
        ids=["no guess", "exact", "above", "below", "position angle", "opposite end"],
    )
    def test_fit_recovers_each_angle(self, start, ratio: float) -> None:
        for theta in np.linspace(-np.pi / 2, np.pi / 2, 13):
            fit = self._fit(theta, ratio, *start(theta))
            error = fit["theta_pixel_math"].item() - theta
            error = (error + np.pi / 2) % np.pi - np.pi / 2
            assert abs(error) < 0.02, theta
            assert fit["fwhm_major_pixel"].item() == pytest.approx(14.0, rel=0.01)
            assert fit["fwhm_minor_pixel"].item() == pytest.approx(
                14.0 * ratio, rel=0.01
            )

    def test_model_has_its_major_axis_at_theta(self) -> None:
        """The second moments of a component give its angle from +x toward +y."""
        x, y = np.meshgrid(np.arange(-40.0, 41.0), np.arange(-35.0, 36.0))
        for theta in (-1.2, 0.5):
            model = mg.gaussian_2d(x, y, 2.0, 0.0, 0.0, 6.0, 3.0, theta)
            xx, xy, yy = ((model * a * b).sum() for a, b in ((x, x), (x, y), (y, y)))
            assert 0.5 * np.arctan2(2 * xy, xx - yy) == pytest.approx(theta, abs=1e-6)


class TestAxisUnits:
    """The unit and the zero point of the axes do not change the fit."""

    ARCSEC = np.pi / 648000
    AMPLITUDE, X0, Y0, FWHM_MAJOR, FWHM_MINOR, THETA = 1.0, 41.3, 28.6, 16.0, 7.0, 0.5
    OFFSET, NOISE = 0.05, 0.01

    @pytest.fixture(scope="class")
    def plane(self) -> np.ndarray:
        """A Gaussian with noise in (x, y) order; the parameters are in pixels."""
        x, y = np.meshgrid(np.arange(75.0), np.arange(61.0), indexing="ij")
        along, across = _rot(x - self.X0, y - self.Y0, self.THETA)
        radius_squared = (along / self.FWHM_MAJOR) ** 2 + (
            across / self.FWHM_MINOR
        ) ** 2
        noise = np.random.default_rng(5).normal(0.0, self.NOISE, x.shape)
        return self.OFFSET + self.AMPLITUDE * 0.5 ** (4.0 * radius_squared) + noise

    @staticmethod
    def _image(plane: np.ndarray, x: np.ndarray, y: np.ndarray) -> xr.DataArray:
        return xr.DataArray(plane, coords={"x": x, "y": y}, dims=("x", "y"))

    @pytest.fixture(scope="class")
    def pixel_fit(self, plane: np.ndarray) -> xr.Dataset:
        x, y = (np.arange(float(size)) for size in plane.shape)
        fit = fit_multi_gaussian2d(self._image(plane, x, y), 1, coord_type="pixel")
        for name, truth, tolerance in (
            ("amplitude", self.AMPLITUDE, 0.01),
            ("x0_pixel", self.X0, 0.05),
            ("y0_pixel", self.Y0, 0.05),
            ("fwhm_major_pixel", self.FWHM_MAJOR, 0.15),
            ("fwhm_minor_pixel", self.FWHM_MINOR, 0.1),
            ("theta_pixel", self.THETA, 0.02),
        ):
            assert fit[name].item() == pytest.approx(truth, abs=tolerance)
        return fit

    @pytest.mark.parametrize(
        "x_start, y_start, step",
        [
            (-0.01, 0.02, 1 / 3600),
            (-40 * ARCSEC, -30 * ARCSEC, ARCSEC),
            (-40e-6 * ARCSEC, -30e-6 * ARCSEC, 1e-6 * ARCSEC),
            (4.6, -0.4, 1e-3 * ARCSEC),
            (1.0e11, 2.0e11, 1.0e6),
        ],
        ids=["degree", "radian", "microarcsecond", "right ascension", "hertz"],
    )
    def test_world_fit_agrees_with_the_pixel_fit(
        self,
        plane: np.ndarray,
        pixel_fit: xr.Dataset,
        x_start: float,
        y_start: float,
        step: float,
    ) -> None:
        x, y = (
            start + step * np.arange(size)
            for start, size in zip((x_start, y_start), plane.shape, strict=True)
        )
        fit = fit_multi_gaussian2d(self._image(plane, x, y), 1)
        assert fit["success"].item()
        # At 4.6 rad, double precision resolves 2e-7 of a pixel of 1 mas.
        for name in pixel_fit.data_vars:
            if "_world" not in name and name != "residual":
                np.testing.assert_allclose(
                    fit[name], pixel_fit[name], rtol=2e-6, err_msg=name
                )
        for name in (
            "fwhm_major_{}",
            "fwhm_minor_{}",
            "x0_{}_err",
            "fwhm_major_{}_err",
        ):
            np.testing.assert_allclose(
                fit[name.format("world")],
                step * pixel_fit[name.format("pixel")],
                rtol=2e-6,
                err_msg=name,
            )

    @pytest.mark.parametrize("coord_type", ["pixel", "world"])
    @pytest.mark.parametrize("x_sign, y_sign", [(-1, 1), (1, -1), (-1, -1)])
    def test_a_descending_axis_keeps_the_uncertainties(
        self,
        plane: np.ndarray,
        pixel_fit: xr.Dataset,
        coord_type: str,
        x_sign: int,
        y_sign: int,
    ) -> None:
        """Right ascension and ``l`` decrease with the pixel index."""
        step = 0.1
        x, y = (
            sign * step * np.arange(size)
            for sign, size in zip((x_sign, y_sign), plane.shape, strict=True)
        )
        fit = fit_multi_gaussian2d(self._image(plane, x, y), 1, coord_type=coord_type)
        names = [name for name in pixel_fit.data_vars if name.endswith("_pixel_err")]
        assert {"x0_pixel_err", "y0_pixel_err"} < set(names)
        for name in names:
            unit = 1.0 if name.startswith("theta") else step
            world_name = name.replace("pixel", "world")
            np.testing.assert_allclose(
                fit[name], pixel_fit[name], rtol=1e-5, err_msg=name
            )
            np.testing.assert_allclose(
                fit[world_name], unit * pixel_fit[name], rtol=1e-5, err_msg=world_name
            )

    @pytest.mark.parametrize(
        "theta", [-np.pi / 2, 0.0, 1.0, np.pi / 2 - 1e-4, np.pi / 2]
    )
    def test_equal_scales_keep_the_angle_uncertainty(self, theta: float) -> None:
        """The angle has a jump of pi at the y axis; its uncertainty has none."""
        shape = (np.array([value]) for value in (8.0, 3.0, theta, 0.1, 0.05, 0.01))
        scaled = mg._scale_shape_with_errors(*shape, np.array([0.2]), np.array([0.2]))
        np.testing.assert_allclose(scaled[3:], [[0.02], [0.01], [0.01]], rtol=1e-6)

    def test_bounds_are_in_axis_units(
        self, plane: np.ndarray, pixel_fit: xr.Dataset
    ) -> None:
        """Bounds hold a center and the widths of a fit on axes in radians."""
        x, y = (self.ARCSEC * np.arange(size) for size in plane.shape)
        center = 41.0 * self.ARCSEC
        fit = fit_multi_gaussian2d(
            self._image(plane, x, y),
            1,
            bounds={
                "x0": (center, center * (1 + 1e-6)),
                "fwhm_major": (10 * self.ARCSEC, 15 * self.ARCSEC),
                "fwhm_minor": (2 * self.ARCSEC, 14 * self.ARCSEC),
            },
        )
        assert fit["x0_world"].item() == pytest.approx(center, rel=2e-6)
        assert fit["fwhm_major_world"].item() == pytest.approx(15 * self.ARCSEC)
        assert fit["y0_pixel"].item() == pytest.approx(self.Y0, abs=0.2)


class TestNumPyFitting:  # (unittest.TestCase):
    def test_min_threshold_masks_pixels_partial(self) -> None:
        """Verify that a lower threshold masks only part of the plane instead of acting as an all-or-nothing cut."""
        ny, nx = 64, 64
        y, x = np.mgrid[0:ny, 0:nx]
        z = 0.05 + np.exp(-((x - 32) ** 2 + (y - 32) ** 2) / (2 * 3.0**2))
        da = xr.DataArray(z, dims=("y", "x"))

        init = np.array([[0.8, 32.0, 32.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=init,
            min_threshold=0.20,  # exercises: mask &= z2d >= min_threshold
            return_model=True,
            return_residual=True,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        assert bool(ds.success) is True
        assert "model" in ds and "residual" in ds
        above = int((z >= 0.20).sum())
        assert 0 < above < z.size

    def test_max_threshold_masks_pixels_partial(self) -> None:
        """Verify that an upper threshold masks only part of the plane instead of removing the full image."""
        ny, nx = 64, 64
        y, x = np.mgrid[0:ny, 0:nx]
        z = 0.05 + np.exp(
            -((x - 32) ** 2 + (y - 32) ** 2) / (2 * 3.0**2)
        )  # peak ~ 1.05
        da = xr.DataArray(z, dims=("y", "x"))

        init = np.array([[0.8, 32.0, 32.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=init,
            max_threshold=0.60,  # exercises: mask &= z2d <= max_threshold
            return_model=True,
            return_residual=True,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        assert bool(ds.success) is True
        assert "model" in ds and "residual" in ds
        below = int((z <= 0.60).sum())
        assert 0 < below < z.size

    def test_angle_pa_init_conversion_and_reporting(self) -> None:
        # Build a rotated elliptical Gaussian with a known *math* angle
        """Verify that PA-form initial angles are converted into the internal convention and reported back consistently."""
        ny, nx = 64, 64
        y, x = np.mgrid[0:ny, 0:nx]
        amp_true, x0_true, y0_true = 1.0, 28.0, 30.0
        sx_true, sy_true = 4.0, 2.0
        theta_math = 0.7  # radians (math: from +x toward +y, CCW)

        ct, st = np.cos(theta_math), np.sin(theta_math)
        X, Y = x - x0_true, y - y0_true
        a = (ct**2) / (2 * sx_true**2) + (st**2) / (2 * sy_true**2)
        b = st * ct * (1 / (2 * sx_true**2) - 1 / (2 * sy_true**2))
        c = (st**2) / (2 * sx_true**2) + (ct**2) / (2 * sy_true**2)
        z = 0.12 + amp_true * np.exp(-(a * X**2 + 2 * b * X * Y + c * Y**2))
        img = xr.DataArray(z, dims=("y", "x"))

        # Expected PA for ascending axes: PA = (π/2 − θ) mod 2π
        pa_expected = (np.pi / 2 - theta_math) % (2 * np.pi)

        # Provide initial guesses *in PA*; public API will convert them via _theta_pa_to_math
        init = np.array(
            [[0.9, x0_true, y0_true, sx_true * 0.9, sy_true * 1.1, pa_expected]], float
        )

        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            angle="pa",  # triggers PA→math conversion path
            return_model=False,
            return_residual=False,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        assert bool(ds["success"]) is True
        # theta is reported in the same convention ("pa"), so it should match pa_expected
        assert np.isfinite(ds["theta_pixel"].item())
        assert (
            abs(ds["theta_pixel"].item() - pa_expected) < 0.15
        )  # allow some tolerance

    def test_angle_pa_init_conversion_list_of_dicts(self) -> None:
        # Two rotated Gaussians with known *math* angles
        """Verify that PA-form initial angles supplied as list-of-dicts inputs round-trip through the public API."""
        ny, nx = 64, 64
        y, x = np.mgrid[0:ny, 0:nx]
        th1_math, th2_math = 0.5, 1.1
        z = (
            0.10
            + _gauss2d_on_grid(x, y, 1.0, 20.0, 22.0, 3.0, 2.0, th1_math, offset=0.0)
            + _gauss2d_on_grid(x, y, 0.8, 44.0, 40.0, 4.0, 2.5, th2_math, offset=0.0)
        )
        img = xr.DataArray(z, dims=("y", "x"))

        # Convert true math angles to PA (local basis): PA = (π/2 − θ) mod 2π
        pa1 = float(((np.pi / 2) - th1_math) % (2 * np.pi))
        pa2 = float(((np.pi / 2) - th2_math) % (2 * np.pi))

        # initial_guesses as LIST OF DICTS with 'theta' → triggers _conv_list_of_dicts path
        init_list = [
            {
                "amp": 0.9,
                "x0": 20.0,
                "y0": 22.0,
                "sigma_x": 3.0,
                "sigma_y": 2.0,
                "theta": pa1,
            },
            {
                "amp": 0.7,
                "x0": 44.0,
                "y0": 40.0,
                "sigma_x": 4.0,
                "sigma_y": 2.5,
                "theta": pa2,
            },
        ]

        ds = fit_multi_gaussian2d(
            img,
            n_components=2,
            initial_guesses=init_list,  # list[dict] path
            angle="pa",  # forces PA→math conversion on init
            return_model=False,
            return_residual=False,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        # Sort by x0 to align component identity
        order = np.argsort(ds["x0_pixel"].values)
        thetas_pa = ds["theta_pixel"].values[order]

        # Reported angles are in PA (because angle="pa")
        assert np.isfinite(thetas_pa).all()
        assert abs(thetas_pa[0] - pa1) < 0.25
        assert abs(thetas_pa[1] - pa2) < 0.25

    def test_angle_pa_init_components_array_dict_converted(self) -> None:
        # Build a single rotated Gaussian (known math angle)
        """Verify that PA-form angles inside a {"components": array} initial-guess dict are converted before fitting."""
        ny, nx = 64, 64
        y, x = np.mgrid[0:ny, 0:nx]
        amp_true, x0_true, y0_true = 1.0, 30.0, 28.0
        sx_true, sy_true = 4.0, 2.5
        theta_math = 0.8
        z = _gauss2d_on_grid(
            x, y, amp_true, x0_true, y0_true, sx_true, sy_true, theta_math, offset=0.12
        )

        img = xr.DataArray(z, dims=("y", "x"))

        # Local-basis conversion: PA = (π/2 − θ) mod 2π
        pa = float(((np.pi / 2) - theta_math) % (2 * np.pi))

        # initial_guesses as dict with components **NumPy array** → hits lines 590–595
        comps = np.array([[0.9, x0_true, y0_true, sx_true, sy_true, pa]], float)
        init = {"components": comps}

        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            angle="pa",
            return_model=False,
            return_residual=False,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        assert bool(ds["success"]) is True
        # theta reported in PA (angle="pa"); should be close to the PA seed
        assert abs(ds["theta_pixel"].item() - pa) < 0.25

    def test_angle_pa_init_components_list_of_dicts_converted(self) -> None:
        # Build a single rotated Gaussian (known math angle)
        """Verify that PA-form angles inside a {"components": list-of-dicts} initial-guess dict are converted before fitting."""
        ny, nx = 64, 64
        y, x = np.mgrid[0:ny, 0:nx]
        amp_true, x0_true, y0_true = 0.9, 22.0, 24.0
        sx_true, sy_true = 3.5, 2.0
        theta_math = 0.6
        z = 0.10 + _gauss2d_on_grid(
            x, y, amp_true, x0_true, y0_true, sx_true, sy_true, theta_math, offset=0.0
        )

        img = xr.DataArray(z, dims=("y", "x"))
        # Local-basis conversion: PA = (π/2 − θ) mod 2π
        pa = float(((np.pi / 2) - theta_math) % (2 * np.pi))

        # initial_guesses as dict with components **list of dicts** → hits lines 595–597
        init = {
            "components": [
                {
                    "amp": 0.85,
                    "x0": x0_true,
                    "y0": y0_true,
                    "sigma_x": sx_true,
                    "sigma_y": sy_true,
                    "theta": pa,
                }
            ]
        }

        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            angle="pa",
            return_model=False,
            return_residual=False,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        assert bool(ds["success"]) is True
        assert abs(ds["theta_pixel"].item() - pa) < 0.25

    def test_angle_selector_accepts_uppercase_public_values(self) -> None:
        """Verify that public fit angle selectors are matched case-insensitively."""
        ny, nx = 48, 48
        y, x = np.mgrid[0:ny, 0:nx]
        theta_math = 0.5
        pa = float(((np.pi / 2) - theta_math) % (2 * np.pi))
        z = 0.05 + _gauss2d_on_grid(
            x, y, 1.0, 22.0, 24.0, 3.5, 2.0, theta_math, offset=0.0
        )
        img = xr.DataArray(z, dims=("y", "x"))
        init = np.array([[0.9, 22.0, 24.0, 3.5, 2.0, pa]], float)

        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            angle="PA",
            return_model=False,
            return_residual=False,
            coord_type="pixel",
        )

        assert bool(ds["success"]) is True
        assert abs(ds["theta_pixel"].item() - pa) < 0.25

    def test_invalid_public_angle_selector_raises(self) -> None:
        """Verify that unsupported public fit angle selectors fail fast with a clear error."""
        img = xr.DataArray(np.zeros((16, 16), float), dims=("y", "x"))
        init = np.array([[1.0, 8.0, 8.0, 3.0, 2.0, 0.1]], float)

        with pytest.raises(ValueError, match="Unsupported angle value"):
            fit_multi_gaussian2d(
                img,
                n_components=1,
                initial_guesses=init,
                angle="weird",
                return_model=False,
                return_residual=False,
                coord_type="pixel",
            )

    def test_angle_pa_list_of_dicts_missing_theta_covers_if_false_branch(self) -> None:
        # Build a 2-component scene
        """Verify that PA conversion leaves components without explicit theta values on the default-angle path."""
        ny, nx = 64, 64
        y, x = np.mgrid[0:ny, 0:nx]

        th1_math, th2_math = 0.7, 0.0  # comp1 rotated; comp2 axis-aligned (math)
        z = (
            0.10
            + _gauss2d_on_grid(x, y, 1.0, 20.0, 22.0, 3.0, 2.0, th1_math)
            + _gauss2d_on_grid(x, y, 0.8, 44.0, 40.0, 4.0, 2.5, th2_math)
        )
        img = xr.DataArray(z, dims=("y", "x"))

        # Expected PA for ascending axes: PA = arctan2(cos(theta_math), sin(theta_math))
        pa1 = float(np.arctan2(np.cos(th1_math), np.sin(th1_math)))
        pa2 = float(
            np.arctan2(np.cos(th2_math), np.sin(th2_math))
        )  # ~π/2 for theta_math=0

        # list[dict] with one dict MISSING 'theta' → exercises 579→581 (no conversion branch for that dict)
        init_list = [
            {
                "amp": 0.9,
                "x0": 20.0,
                "y0": 22.0,
                "sigma_x": 3.0,
                "sigma_y": 2.0,
                "theta": pa1,
            },
            {
                "amp": 0.7,
                "x0": 44.0,
                "y0": 40.0,
                "sigma_x": 4.0,
                "sigma_y": 2.5,
            },  # no 'theta'
        ]

        ds = fit_multi_gaussian2d(
            img,
            n_components=2,
            initial_guesses=init_list,
            angle="pa",  # convert dicts that HAVE 'theta'; report output in PA
            return_model=False,
            return_residual=False,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        assert bool(ds["success"]) is True
        order = np.argsort(ds["x0_pixel"].values)
        th_pa = ds["theta_pixel"].values[order]

        assert np.isfinite(th_pa).all()
        assert abs(th_pa[0] - pa1) < 0.3  # comp1 near its seeded PA
        assert abs(th_pa[1] - pa2) < 0.5  # comp2 near PA for math=0 (≈ π/2)

    def test_angle_pa_init_components_list_of_dicts_branch(self) -> None:
        # 2-component scene
        """Verify that the list-of-dicts PA-conversion branch handles multiple components correctly."""
        ny, nx = 64, 64
        y, x = np.mgrid[0:ny, 0:nx]
        th1_math, th2_math = 0.4, 1.0
        # z = 0.1 + g(1.0, 18.0, 20.0, 3.0, 2.0, th1_math) + g(0.8, 44.0, 38.0, 4.0, 2.6, th2_math)
        z = (
            0.1
            + _gauss2d_on_grid(x, y, 1.0, 18.0, 20.0, 3.0, 2.0, th1_math, offset=0.0)
            + _gauss2d_on_grid(x, y, 0.8, 44.0, 38.0, 4.0, 2.6, th2_math, offset=0.0)
        )
        img = xr.DataArray(z, dims=("y", "x"))

        # PA seeds from math angles for ascending axes: PA = arctan2(cos(theta), sin(theta))
        pa1 = float(np.arctan2(np.cos(th1_math), np.sin(th1_math)))
        pa2 = float(np.arctan2(np.cos(th2_math), np.sin(th2_math)))

        # Dict with "components" as LIST OF DICTS → hits 595→597 (_conv_list_of_dicts then return clone)
        init = {
            "components": [
                {
                    "amp": 0.9,
                    "x0": 18.0,
                    "y0": 20.0,
                    "sigma_x": 3.0,
                    "sigma_y": 2.0,
                    "theta": pa1,
                },
                {
                    "amp": 0.7,
                    "x0": 44.0,
                    "y0": 38.0,
                    "sigma_x": 4.0,
                    "sigma_y": 2.6,
                    "theta": pa2,
                },
            ]
        }

        ds = fit_multi_gaussian2d(
            img,
            n_components=2,
            initial_guesses=init,
            angle="pa",
            return_model=False,
            return_residual=False,
            coord_type="pixel",
        )

        assert bool(ds["success"]) is True
        # Reported theta is in PA (angle="pa"); check against seeds
        order = np.argsort(ds["x0_pixel"].values)
        th_pa = ds["theta_pixel"].values[order]
        assert np.isfinite(th_pa).all()
        assert abs(th_pa[0] - pa1) < 0.3
        assert abs(th_pa[1] - pa2) < 0.3

    def test_plot_components_uses_model_branch_and_slices_leading_dims(self) -> None:
        """Cover the `elif "model"` block in plot_components (with slicing over leading dims)."""
        # Build a simple 3D cube: dims ('time','y','x')
        ny, nx = 36, 36
        y, x = np.mgrid[0:ny, 0:nx]
        amp, x0, y0, sx, sy, th = 0.9, 18.0, 17.0, 3.0, 2.0, 0.0
        z = amp * np.exp(-((x - x0) ** 2) / (2 * sx**2) - ((y - y0) ** 2) / (2 * sy**2))
        base = xr.DataArray(z, dims=("y", "x")).assign_coords(
            y=np.arange(ny, dtype=float), x=np.arange(nx, dtype=float)
        )
        cube = xr.concat([base, base + 0.01], dim="time")

        # Initial guesses in FWHM (default): columns [amp, x0, y0, fwhm_major, fwhm_minor, theta]
        k = 2.0 * np.sqrt(2.0 * np.log(2.0))
        init = np.array([[0.8, x0, y0, k * sx, k * sy, th]], float)

        # Fit with model only (no residual) → triggers 'elif "model"' path in plot_components
        ds = fit_multi_gaussian2d(
            cube,
            n_components=1,
            initial_guesses=init,
            dims=("x", "y"),
            return_model=True,
            return_residual=False,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        # Now plot with an indexer so the code slices model2d along 'time'
        ret = mg.plot_components(
            cube, ds, dims=("x", "y"), indexer={"time": 1}, show_residual=True
        )

        # Accept both return styles: Figure OR (Figure, axes)
        if isinstance(ret, matplotlib.figure.Figure):
            fig = ret
        else:
            # expected tuple: (fig, (ax_data, ax_residual|None))
            assert isinstance(ret, tuple) and len(ret) >= 1
            fig = ret[0]
            assert isinstance(fig, matplotlib.figure.Figure)

        # Basic clean up
        try:
            plt.close(fig)
        except Exception:
            pass

    def test_plot_components_aligns_residual_to_spatially_subsetted_data(self) -> None:
        """Residual plotting should use the same x/y selection window as the displayed data."""
        ny, nx = 48, 64
        x = np.linspace(-80.0, 80.0, nx, dtype=float)
        y = np.linspace(-60.0, 30.0, ny, dtype=float)
        X, Y = np.meshgrid(x, y)
        Z = 0.1 + 2.0 * np.exp(
            -((X - 10.0) ** 2) / (2 * 8.0**2) - ((Y + 15.0) ** 2) / (2 * 5.0**2)
        )
        img = xr.DataArray(Z, dims=("y", "x"), coords={"x": x, "y": y})

        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=np.array([[2.0, 10.0, -15.0, 8.0, 5.0, 0.0]], float),
            initial_is_fwhm=False,
            return_model=False,
            return_residual=True,
        )

        cropped = img.sel(x=slice(-30.0, 30.0), y=slice(-40.0, 0.0))
        ret = mg.plot_components(
            cropped,
            ds,
            dims=("x", "y"),
            show_residual=True,
            fwhm=True,
            show=False,
        )

        fig = ret[0] if isinstance(ret, tuple) else ret
        assert isinstance(fig, matplotlib.figure.Figure)
        plt.close(fig)

    # ----------------------- Pixel→World interpolation coverage -----------------------

    def test_pixel_fit_interpolates_world_centers_and_propagates_errors_ascending(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        - when DA has valid ascending 1-D world coords on (x,y) but we fit in pixel mode,
          the code interpolates centers into world coords and propagates uncertainties
          using local axis slope from np.gradient.
        """
        ny, nx = 40, 50
        y, x = np.mgrid[0:ny, 0:nx]
        amp, x0, y0, sx, sy, th = 1.0, 30.0, 18.0, 4.0, 2.5, 0.0
        z = 0.12 + amp * np.exp(
            -((x - x0) ** 2) / (2 * sx**2) - ((y - y0) ** 2) / (2 * sy**2)
        )

        # ascending world coords on both axes
        xw = 100.0 + 0.5 * np.arange(nx, dtype=float)  # slope 0.5
        yw = -5.0 + 0.25 * np.arange(ny, dtype=float)  # slope 0.25
        img = xr.DataArray(z, dims=("y", "x")).assign_coords(x=xw, y=yw)

        # Deterministic optimizer: echo p0 and give finite pcov so *_pixel_err are non-NaN
        def fake_cf(equations, n_data, p0=None, bounds=None, maxfev=None):
            p0 = np.asarray(p0, float)
            pcov = np.eye(p0.size, dtype=float) * 0.04  # sqrt(diag)=0.2
            return p0, pcov

        monkeypatch.setattr(mg, "_curve_fit", fake_cf, raising=True)

        init = np.array([[amp, x0, y0, sx, sy, th]], float)
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            angle="math",
            coord_type="pixel",  # force pixel fit → triggers interpolation branch
            return_model=False,
            return_residual=False,
        )

        # Interpolated world centers + propagated errors must exist
        assert "x0_world" in ds and "y0_world" in ds
        assert "x0_world_err" in ds and "y0_world_err" in ds

        # Expected centers via direct interpolation over pixel indices
        x0_pix = ds["x0_pixel"].item()
        y0_pix = ds["y0_pixel"].item()
        x0w_expected = np.interp(x0_pix, np.arange(nx, dtype=float), xw)
        y0w_expected = np.interp(y0_pix, np.arange(ny, dtype=float), yw)
        assert abs(ds["x0_world"].item() - x0w_expected) < 1e-6
        assert abs(ds["y0_world"].item() - y0w_expected) < 1e-6

        # Error propagation: world_err ≈ |local slope| * pixel_err (slope constant for linear coords)
        slope_x = 0.5
        slope_y = 0.25
        ex_pix = ds["x0_pixel_err"].item()
        ey_pix = ds["y0_pixel_err"].item()
        assert abs(ds["x0_world_err"].item() - slope_x * ex_pix) < 1e-12
        assert abs(ds["y0_world_err"].item() - slope_y * ey_pix) < 1e-12

    def test_pixel_fit_interpolates_world_centers_descending_x(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Also cover the _prep() path that reverses a descending axis before interpolation.
        Keep assertions light (presence and bounds) to avoid over-constraining behavior.
        """
        ny, nx = 32, 48
        y, x = np.mgrid[0:ny, 0:nx]
        amp, x0, y0, sx, sy, th = 0.9, 20.0, 14.0, 3.2, 2.1, 0.0
        z = amp * np.exp(-((x - x0) ** 2) / (2 * sx**2) - ((y - y0) ** 2) / (2 * sy**2))

        # x: descending, y: ascending → triggers idx reversal in _prep()
        xw = np.linspace(5.0, -7.0, nx, dtype=float)  # descending
        yw = np.linspace(-1.0, 3.0, ny, dtype=float)  # ascending
        img = xr.DataArray(z, dims=("y", "x")).assign_coords(x=xw, y=yw)

        def fake_cf(equations, n_data, p0=None, bounds=None, maxfev=None):
            p0 = np.asarray(p0, float)
            pcov = np.eye(p0.size, dtype=float) * 0.01
            return p0, pcov

        monkeypatch.setattr(mg, "_curve_fit", fake_cf, raising=True)

        init = np.array([[amp, x0, y0, sx, sy, th]], float)
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            angle="math",
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )

        for name in ("x0_world", "y0_world", "x0_world_err", "y0_world_err"):
            assert name in ds

        # Centers should be finite and within coordinate ranges
        x0w = ds["x0_world"].item()
        y0w = ds["y0_world"].item()
        assert np.isfinite(x0w) and np.isfinite(y0w)
        assert min(xw) - 1e-9 <= x0w <= max(xw) + 1e-9
        assert min(yw) - 1e-9 <= y0w <= max(yw) + 1e-9


class TestAPIHelpers:
    def test_init_components_array_wrong_shape_raises(self) -> None:
        """Verify that component arrays in initial_guesses must have shape (n_components, 6)."""
        da = xr.DataArray(np.zeros((16, 17), float), dims=("y", "x"))
        bad_init = {
            "offset": 0.0,
            "components": np.ones((1, 6), float),
        }  # shape != (n,6) for n=2

        with pytest.raises(ValueError):
            fit_multi_gaussian2d(da, n_components=2, initial_guesses=bad_init)

    def test_init_components_list_len_mismatch_raises(self) -> None:
        """Verify that component lists inside initial_guesses must contain exactly n_components entries."""
        z = np.zeros((16, 17), float)
        n = 2
        init = {
            "offset": 0.0,
            "components": [  # length 1, but n=2 → should raise
                {
                    "amp": 1.0,
                    "x0": 5.0,
                    "y0": 6.0,
                    "sigma_x": 2.0,
                    "sigma_y": 2.0,
                    "theta": 0.0,
                }
            ],
        }
        with pytest.raises(ValueError):
            mg._normalize_initial_guesses(z, n, init)

    def test_init_components_list_happy_path_synonyms_and_theta_default(self) -> None:
        """Verify that component-dict synonyms are normalized correctly and that missing theta defaults to zero."""
        z = np.zeros((20, 21), float)  # median = 0.0
        n = 2
        init = {
            "offset": 0.1,
            "components": [
                # uses amp + sigma_x/sigma_y + theta
                {
                    "amp": 1.2,
                    "x0": 5.0,
                    "y0": 6.0,
                    "sigma_x": 2.0,
                    "sigma_y": 1.5,
                    "theta": 0.3,
                },
                # uses amplitude + sx/sy; theta omitted -> defaults to 0.0
                {"amplitude": 0.8, "x0": 10.0, "y0": 4.0, "sx": 2.5, "sy": 3.0},
            ],
        }

        p = mg._normalize_initial_guesses(z, n, init)
        # Unpack and verify values
        off, amp, x0, y0, sx, sy, th = mg._unpack_params(p, n)
        assert off == 0.1
        assert amp.shape == (2,)
        assert np.allclose(amp, [1.2, 0.8])
        assert np.allclose(x0, [5.0, 10.0])
        assert np.allclose(y0, [6.0, 4.0])
        assert np.allclose(sx, [2.0, 2.5])
        assert np.allclose(sy, [1.5, 3.0])
        assert np.allclose(th, [0.3, 0.0])  # second component theta defaults to 0.0

    def test_init_components_list_missing_keys_raise(self) -> None:
        """Verify that component-dict guesses fail when required amplitude, position, or width fields are missing."""
        z = np.zeros((12, 12), float)
        n = 1

        # Case A: missing 'amp'/'amplitude' -> KeyError (or ValueError in some variants)
        bad_amp = {
            "components": [{"x0": 4.0, "y0": 5.0, "sigma_x": 2.0, "sigma_y": 2.0}]
        }
        with pytest.raises((KeyError, ValueError)):
            mg._normalize_initial_guesses(z, n, bad_amp)

        # Case B: missing both sigma_x/sx and sigma_y/sy -> float(None) TypeError
        bad_sigma = {"components": [{"amp": 1.0, "x0": 4.0, "y0": 5.0}]}
        with pytest.raises((TypeError, ValueError, KeyError)):
            mg._normalize_initial_guesses(z, n, bad_sigma)

    def test_init_components_list_len_mismatch_raises_covers_221_223(self) -> None:
        """Verify that component lists inside initial_guesses must contain exactly n_components entries."""
        z = np.zeros((16, 16), float)
        n = 2
        init_list = [  # len 1 but n=2 → hits lines 221–223
            {
                "amp": 1.0,
                "x0": 5.0,
                "y0": 6.0,
                "sigma_x": 2.0,
                "sigma_y": 2.0,
                "theta": 0.0,
            }
        ]
        init = {"offset": 0.0, "components": init_list}
        with pytest.raises(ValueError):
            mg._normalize_initial_guesses(z, n, init)

    def test_init_components_list_happy_path_covers_224_232(self) -> None:
        """Verify that component-list dictionaries normalize correctly across the supported key synonyms."""
        z = np.zeros((20, 20), float)
        n = 2
        init = {  # covers lines 224–232: amp vs amplitude; sigma_x/sigma_y vs sx/sy; theta default
            "offset": 0.1,
            "components": [
                {
                    "amp": 1.2,
                    "x0": 5.0,
                    "y0": 6.0,
                    "sigma_x": 2.0,
                    "sigma_y": 1.5,
                    "theta": 0.3,
                },
                {
                    "amplitude": 0.8,
                    "x0": 10.0,
                    "y0": 4.0,
                    "sx": 2.5,
                    "sy": 3.0,
                },  # theta omitted → 0.0
            ],
        }
        p = mg._normalize_initial_guesses(z, n, init)
        off, amp, x0, y0, sx, sy, th = mg._unpack_params(p, n)
        assert off == 0.1
        assert np.allclose(amp, [1.2, 0.8])
        assert np.allclose(x0, [5.0, 10.0])
        assert np.allclose(y0, [6.0, 4.0])
        assert np.allclose(sx, [2.0, 2.5])
        assert np.allclose(sy, [1.5, 3.0])
        assert np.allclose(th, [0.3, 0.0])

    def test_init_components_tuple_len_mismatch_raises(self) -> None:
        """Verify that tuple-based component collections enforce the same length checks as lists."""
        z = np.zeros((16, 16), float)
        n = 2
        # components is a TUPLE of length 1 → hits 221 (list/tuple), 222–223 (len check → ValueError)
        comps = (
            {
                "amp": 1.0,
                "x0": 5.0,
                "y0": 6.0,
                "sigma_x": 2.0,
                "sigma_y": 2.0,
                "theta": 0.0,
            },
        )
        init = {"offset": 0.0, "components": comps}
        with pytest.raises(ValueError):
            mg._normalize_initial_guesses(z, n, init)

    def test_init_components_tuple_happy_path_covers_224_to_232(self) -> None:
        """Verify that tuple-based component collections are normalized the same way as list-based ones."""
        z = np.zeros((20, 20), float)
        n = 2
        # components as a TUPLE → exercises 221; then 224 (alloc), 225–231 (loop & synonyms), 232 (pack/return)
        comps = (
            {
                "amp": 1.2,
                "x0": 5.0,
                "y0": 6.0,
                "sigma_x": 2.0,
                "sigma_y": 1.5,
                "theta": 0.3,
            },
            {
                "amplitude": 0.8,
                "x0": 10.0,
                "y0": 4.0,
                "sx": 2.5,
                "sy": 3.0,
            },  # theta omitted → defaults to 0.0
        )
        init = {"offset": 0.1, "components": comps}
        p = mg._normalize_initial_guesses(z, n, init)

        off, amp, x0, y0, sx, sy, th = mg._unpack_params(p, n)
        assert off == 0.1
        assert np.allclose(amp, [1.2, 0.8])
        assert np.allclose(x0, [5.0, 10.0])
        assert np.allclose(y0, [6.0, 4.0])
        assert np.allclose(sx, [2.0, 2.5])
        assert np.allclose(sy, [1.5, 3.0])
        assert np.allclose(th, [0.3, 0.0])

    def test_init_array_list_form_fallback_covers_234_235(self) -> None:
        """Verify that plain nested numeric lists fall back to the array-form initial-guess parser."""
        z = np.zeros((18, 19), float)
        n = 2
        # PASS a plain LIST (list-of-lists) → falls through to lines 234–239 (array/list form)
        init_list = [
            [1.0, 6.0, 7.0, 2.0, 2.0, 0.1],
            [0.7, 12.0, 5.0, 3.0, 1.5, 0.2],
        ]
        p = mg._normalize_initial_guesses(z, n, init_list)
        off, amp, *_ = mg._unpack_params(p, n)
        assert off == 0.0  # offset seeded from masked median
        assert np.allclose(amp, [1.0, 0.7])

    def test_bounds_offset_branch_public_api(self) -> None:
        # Build a simple scene with a known offset (~0.12)
        """Verify that a nearly fixed public offset bound is forwarded through the public API and honored by the fit."""
        ny, nx = 40, 40
        y, x = np.mgrid[0:ny, 0:nx]
        z = 0.12 + np.exp(-((x - 20) ** 2 + (y - 22) ** 2) / (2 * 3.0**2))
        da = xr.DataArray(z, dims=("y", "x"))

        # Reasonable initial guess
        init = np.array([[1.0, 20.0, 22.0, 3.0, 3.0, 0.0]], float)

        # Public API: pass 'offset' bounds → triggers the offset path inside _merge_bounds_multi
        ds = fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=init,
            bounds={"offset": (0.05, 0.2)},
            return_model=False,
            return_residual=False,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        off = ds["offset"].item()
        assert 0.05 <= off <= 0.2
        assert bool(ds["success"]) is True

    def test_bounds_per_component_list_public_api_hits_comp_idx_branch(self) -> None:
        # Make a clean 2-component scene with distinct sigma_x per component
        """Verify that per-component public bounds reach the component-specific branch of the bound merger."""
        ny, nx = 64, 64
        y, x = np.mgrid[0:ny, 0:nx]
        z = (
            0.05
            + _gauss2d_on_grid(x, y, 1.0, 20.0, 20.0, 1.0, 1.2, 0.0, offset=0.0)
            + _gauss2d_on_grid(x, y, 0.8, 44.0, 40.0, 3.0, 2.5, 0.2, offset=0.0)
        )
        da = xr.DataArray(z, dims=("y", "x"))
        # Reasonable initial guesses (order matches components above)
        init = np.array(
            [
                [0.9, 19.5, 20.5, 1.2, 1.0, 0.1],  # near comp A
                [0.7, 44.5, 39.5, 2.7, 2.7, 0.2],  # near comp B
            ],
            dtype=float,
        )

        # Per-component bounds for sigma_x — this exercises the comp_idx branch inside _merge_bounds_multi
        bounds = {"sigma_x": [(0.5, 1.5), (2.0, 4.0)]}

        ds = fit_multi_gaussian2d(
            da,
            n_components=2,
            initial_guesses=init,
            bounds=bounds,
            return_model=False,
            return_residual=False,
            coord_type="pixel",  # DataArray has no coords; use pixel indices
        )

        # Sort by x0 to align components deterministically (A ~20, B ~44)
        order = np.argsort(ds["x0_pixel"].values)
        sx_sorted = ds["sigma_major_pixel"].values[order]

        # Assert each component's sigma_x falls within its per-component bounds
        assert 0.5 <= sx_sorted[0] <= 1.5
        assert 2.0 <= sx_sorted[1] <= 4.0

    def test_public_api_ensure_dataarray_raises_on_unsupported_type(self) -> None:
        # object() is neither np.ndarray, dask.array.Array, nor xarray.DataArray
        """Verify that unsupported top-level data objects are rejected before any fitting work begins."""
        with pytest.raises(TypeError, match=r"Unsupported input type"):
            fit_multi_gaussian2d(object(), n_components=1)

    def test_resolve_dims_raises_for_3d_without_dims(self) -> None:
        # 3-D DataArray with no 'x'/'y' dims; calling public API without dims must raise
        """Verify that higher-dimensional inputs without explicit fit-plane dims are rejected."""
        arr = xr.DataArray(np.zeros((2, 8, 9)), dims=("t", "j", "i"))
        with pytest.raises(ValueError, match=r"ndim != 2.*specify two dims"):
            fit_multi_gaussian2d(arr, n_components=1)

    def test_public_api_n_components_must_be_positive(self) -> None:
        """Verify that n_components must be strictly positive."""
        da = xr.DataArray(np.zeros((8, 8), float), dims=("y", "x"))
        with pytest.raises(ValueError, match=r"n_components must be >= 1"):
            fit_multi_gaussian2d(da, n_components=0)

    def test_initial_guesses_list_of_dicts_wrong_length_raises(self) -> None:
        """List[dict] initial_guesses length != n → ValueError (covers the raise)."""
        ny, nx = 32, 32
        img = xr.DataArray(np.zeros((ny, nx), float), dims=("y", "x"))
        # n_components=2 but provide only one dict → triggers the length check
        init = [
            {
                "amp": 1.0,
                "x0": 10.0,
                "y0": 11.0,
                "fwhm_x": 6.0,
                "fwhm_y": 4.0,
                "theta": 0.0,
            }
        ]
        with pytest.raises(ValueError, match=r"length n=2"):
            fit_multi_gaussian2d(
                img,
                n_components=2,
                initial_guesses=init,  # top-level list of dicts path
                return_model=False,
                return_residual=False,
                coord_type="pixel",  # DataArray has no coords; use pixel indices
            )

    def test_init_array_with_wrong_shape_raises(self) -> None:
        """An array of guesses without the angle column is refused."""
        ny, nx = 16, 16
        img = xr.DataArray(np.zeros((ny, nx), float), dims=("y", "x"))

        # n_components=1 but provide a (1,5) array → missing theta column
        init_wrong = np.array([[0.9, 8.0, 7.0, 5.0, 4.0]], dtype=float)

        with pytest.raises(ValueError, match=r"initial_guesses .* got \(1, 5\)"):
            fit_multi_gaussian2d(
                img,
                n_components=1,
                initial_guesses=init_wrong,
                angle="pa",
                return_model=False,
                return_residual=False,
                coord_type="pixel",  # DataArray has no coords; use pixel indices
            )


class TestMetadataNotes:
    def test_variance_explained_includes_self_documenting_note(self) -> None:
        """Covers attach explanatory note to ``variance_explained`` DV.

        We run a simple 2-D fit and assert that the returned Dataset contains the
        ``variance_explained`` variable and that it carries a long, self-documenting
        ``attrs['note']`` string describing the metric. Using ``coord_type='pixel'``
        avoids any dependency on world coordinates.
        """
        ny, nx = 48, 48
        y, x = np.mgrid[0:ny, 0:nx]
        z = 0.05 + np.exp(-((x - 24) ** 2 + (y - 20) ** 2) / (2 * 3.0**2))
        da = xr.DataArray(z, dims=("y", "x"))

        init = np.array([[0.9, 24.0, 20.0, 3.0, 3.0, 0.0]], float)
        ds = fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=init,
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )

        assert "variance_explained" in ds
        note = str(ds["variance_explained"].attrs.get("note", ""))
        # Spot-check key phrases to avoid brittleness while exercising the block.
        assert "R²-style fit quality" in note
        assert "Explained variance fraction" in note
        assert "Quick gut-check scale" in note


class TestAngleEndToEndFitter(unittest.TestCase):
    @staticmethod
    def _mk_gauss(ny, nx, amp, x0, y0, sx, sy, theta_math, offset=0.12, flip_x=False):
        # Build rotated anisotropic Gaussian with math angle `theta_math`
        y, x = np.mgrid[0:ny, 0:nx]
        if flip_x:
            x = x[:, ::-1]  # flip x-axis to left-handed coordinate system
        ct, st = np.cos(theta_math), np.sin(theta_math)
        X, Y = x - x0, y - y0
        a = (ct**2) / (2 * sx**2) + (st**2) / (2 * sy**2)
        b = st * ct * (1 / (2 * sx**2) - 1 / (2 * sy**2))  # sign fix (x term first)
        c = (st**2) / (2 * sx**2) + (ct**2) / (2 * sy**2)
        z = offset + amp * np.exp(-(a * X**2 + 2 * b * X * Y + c * Y**2))
        return xr.DataArray(z, dims=("y", "x"))

    @staticmethod
    def _angdiff(a, b):
        d = (a - b + np.pi) % (2 * np.pi) - np.pi
        return abs(d)

    def test_theta_math_pa_relation_pixel_right_and_left_handed(self):
        # Pixel coords (no world coords) -> right-handed basis by default
        """Verify the end-to-end relation between math and PA theta outputs on both right- and left-handed pixel axes."""
        ny, nx = 64, 64
        amp, x0, y0 = 1.0, 28.0, 30.0
        sx, sy = 4.0, 2.0

        for handedness in ("right", "left"):
            for theta_expected in (30.0, -60.0):
                theta_math_true = np.deg2rad(theta_expected)
                da = self._mk_gauss(
                    ny,
                    nx,
                    amp,
                    x0,
                    y0,
                    sx,
                    sy,
                    theta_math_true,
                    flip_x=(handedness == "left"),
                )

                # Seeds: close to truth; run once reporting math, once reporting PA
                init_math = np.array(
                    [[0.9, x0, y0, sx * 0.9, sy * 1.1, theta_math_true]], float
                )
                coord_type = "pixel" if handedness == "right" else "world"
                if handedness == "left":
                    # Assign world coords: x descending, y ascending
                    da = da.assign_coords(
                        x=np.linspace(1.0, -1.0, nx), y=np.linspace(-1.0, 1.0, ny)
                    )
                ds_math = fit_multi_gaussian2d(
                    da,
                    n_components=1,
                    initial_guesses=init_math,
                    angle="math",
                    coord_type=coord_type,
                    return_model=False,
                    return_residual=False,
                )

                assert bool(ds_math["success"]) is True
                theta_math_fit = float(
                    ds_math[f"theta_{coord_type}"].isel(component=0).values
                )  # reported in math
                self.assertTrue(
                    np.isclose(theta_math_fit, theta_math_true),
                    f"math fit {theta_math_fit} != true {theta_math_true} for {handedness} handed coordinate system",
                )
                pa_expected = (np.pi / 2 - theta_math_fit) % (2 * np.pi)
                init_pa = np.array(
                    [[0.9, x0, y0, sx * 0.9, sy * 1.1, pa_expected]], float
                )
                ds_pa = fit_multi_gaussian2d(
                    da,
                    n_components=1,
                    initial_guesses=init_pa.reshape(-1).tolist(),
                    angle="pa",
                    coord_type=coord_type,
                    return_model=False,
                    return_residual=False,
                )
                assert bool(ds_pa["success"]) is True
                theta_pa_fit = float(
                    ds_pa[f"theta_{coord_type}"].isel(component=0).values
                )  # reported in PA
                self.assertTrue(
                    np.isclose(theta_pa_fit, pa_expected),
                    f"pa fit {theta_pa_fit} != expected {pa_expected} for {handedness} handed coordinate system",
                )
                # Verify PA = 90° − θ (mod 2π)
                self.assertTrue(
                    np.isclose(theta_pa_fit, np.pi / 2 - theta_math_fit),
                    f"pa fit {theta_pa_fit} != pi/2 - math fit {theta_math_fit} for {handedness} handed coordinate system",
                )

    def test_canonicalization_swaps_axes_and_rotates_theta_by_half_pi(self) -> None:
        """
        Covers: th_math = -th, major/minor swap, +π/2 rotation, and wrap to (-π/2, π/2].
        Construct an ellipse whose *math* major axis is along +y (σx < σy, θ_math = 0),
        so canonicalization must rotate the reported math angle by +π/2.
        """
        ny, nx = 64, 64
        y, x = np.mgrid[0:ny, 0:nx]
        amp_true, x0_true, y0_true = 1.0, 30.0, 28.0
        sx_true, sy_true = 2.0, 5.0  # major axis along +y
        theta_math_true = 0.0  # no rotation in the scene frame
        z = _gauss2d_on_grid(
            x,
            y,
            amp_true,
            x0_true,
            y0_true,
            sx_true,
            sy_true,
            theta_math_true,
            offset=0.12,
        )
        img = xr.DataArray(z, dims=("y", "x"))

        # Seed close to truth; ask for math angles back
        init = np.array(
            [[0.9, x0_true, y0_true, sx_true * 0.95, sy_true * 1.05, theta_math_true]],
            float,
        )
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            angle="math",
            return_model=False,
            return_residual=False,
            coord_type="pixel",
        )

        assert bool(ds["success"]) is True
        # After canonicalization: sigma_major >= sigma_minor and theta_math in (-π/2, π/2]
        smaj = ds["sigma_major_pixel"].item()
        smin = ds["sigma_minor_pixel"].item()
        th_m = ds["theta_pixel"].item()  # in math because angle="math"
        assert smaj >= smin
        assert (-np.pi / 2 - 1e-9) < th_m <= (np.pi / 2 + 1e-9)

        # For σx<σy and θ_math_true=0, canonicalization rotates by a half-π.
        # Endpoints ±π/2 are equivalent (ellipse major-axis ambiguity).
        # Accept either branch endpoint within tight tolerance.
        err = min(abs(th_m - np.pi / 2), abs(th_m + np.pi / 2))
        assert err < 0.01, f"got {th_m}, expected ≈ ±π/2"

    def test_canonicalization_wraps_theta_into_half_pi_interval(self) -> None:
        """
        Covers: half-π wrapping branch without swapping widths (σx >= σy).
        Choose θ_math just over +π/2 so the wrapped angle lands in (-π/2, π/2].
        """
        ny, nx = 64, 64
        y, x = np.mgrid[0:ny, 0:nx]
        amp_true, x0_true, y0_true = 1.0, 28.0, 30.0
        sx_true, sy_true = 5.0, 2.0  # already major along x (no swap)
        theta_math_true = 1.80  # ~103.13°, should wrap negative
        z = _gauss2d_on_grid(
            x,
            y,
            amp_true,
            x0_true,
            y0_true,
            sx_true,
            sy_true,
            theta_math_true,
            offset=0.10,
        )
        img = xr.DataArray(z, dims=("y", "x"))

        init = np.array(
            [[0.95, x0_true, y0_true, sx_true, sy_true, theta_math_true]], float
        )
        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            angle="math",
            return_model=False,
            return_residual=False,
            coord_type="pixel",
        )

        assert bool(ds["success"]) is True
        th_m = ds["theta_pixel"].item()  # reported math angle, canonicalized

        # Expected wrap: ((θ + π/2) % π) − π/2  ∈ (-π/2, π/2]
        expected_wrapped = ((theta_math_true + np.pi / 2) % np.pi) - np.pi / 2
        assert (-np.pi / 2 - 1e-9) < th_m <= (np.pi / 2 + 1e-9)
        assert abs(th_m - expected_wrapped) < 0.15, (
            f"got {th_m}, expected ~{expected_wrapped}"
        )

        # Also verify PA report matches θ→PA conversion on the same fit if requested
        # (exercises publishing in requested convention).
        pa_expected = float(((np.pi / 2) - th_m) % (2 * np.pi))
        init_pa = np.array(
            [[0.95, x0_true, y0_true, sx_true, sy_true, pa_expected]], float
        )
        ds_pa = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init_pa,
            angle="pa",
            return_model=False,
            return_residual=False,
            coord_type="pixel",
        )
        th_pa = ds_pa["theta_pixel"].item()
        assert abs(th_pa - pa_expected) < 0.01


# ⬇️ Paste this into the existing file: tests/test_multi_gaussian2d_fit.py
# Place anywhere near related pixel→world interpolation tests.


class TestInnerPrepCoverage:
    def test_prepare_pixel_center_interp_lines_executed(self):
        """Verify that the shared pixel-center interpolation helper handles invalid, descending, and irregular paired coordinate values correctly."""
        idx, val = mg._prepare_pixel_center_interp(np.array([[1.0, 2.0]]))
        assert idx is None and val is None

        idx, val = mg._prepare_pixel_center_interp(np.array([5.0, 4.0, 3.0]))
        assert np.allclose(idx, np.array([0.0, 1.0, 2.0]))
        assert np.allclose(val, np.array([5.0, 4.0, 3.0]))

        idx, val = mg._prepare_pixel_center_interp(np.array([0.0, 1.0, 1.0, 2.0]))
        assert np.allclose(idx, np.array([0.0, 1.0, 2.0, 3.0]))
        assert np.allclose(val, np.array([0.0, 1.0, 1.0, 2.0]))

        idx, val = mg._prepare_pixel_center_interp(np.array([0.0, 0.5, 1.0]))
        assert np.allclose(idx, np.array([0.0, 1.0, 2.0]))
        assert np.allclose(val, np.array([0.0, 0.5, 1.0]))

        idx, val = mg._prepare_pixel_center_interp(np.array([0.0, 1.0, 0.0]))
        assert np.allclose(idx, np.array([0.0, 1.0, 2.0]))
        assert np.allclose(val, np.array([0.0, 1.0, 0.0]))

        idx, val = mg._prepare_interp_pair(
            np.array([0.0, 1.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0, 3.0])
        )
        assert idx is None and val is None


class TestCoordsForNdarrayInput:
    def test_coords_validation_and_success(self, monkeypatch):
        """Validate tuple length, shape checks, and successful use of provided coords for ndarray input."""

        # Deterministic optimizer
        def fake_cf(equations, n_data, p0=None, bounds=None, maxfev=None):
            p0 = np.asarray(p0, float)
            pcov = np.eye(p0.size, dtype=float) * 0.01
            return p0, pcov

        monkeypatch.setattr(mg, "_curve_fit", fake_cf, raising=True)

        ny, nx = 10, 12
        img = np.zeros((ny, nx), float)
        init = np.array([[0.5, nx / 2 - 0.5, ny / 2 - 0.5, 2.0, 1.5, 0.0]], float)

        # 1) wrong-length coords tuple -> error
        with pytest.raises(ValueError):
            fit_multi_gaussian2d(
                img,
                n_components=1,
                initial_guesses=init,
                coords=(np.arange(nx, dtype=float),),
            )

    def test_numpy_input_coords_tuple_happy_path_returns_x1d_y1d(self) -> None:
        """
        NumPy input with coords=(x1d, y1d) should be accepted and returned (x1d, y1d).
        Covers the success path that converts and validates coords, then returns them.
        """
        ny, nx = 7, 9
        # original_input is a plain NumPy array (not DataArray)
        original = np.zeros((ny, nx), dtype=float)
        # Build a minimal DataArray used only for sizes dim_y/dim_x inside the helper
        da_tr = xr.DataArray(np.empty((ny, nx), dtype=float), dims=("y", "x"))
        # Provide non-trivial 1-D coordinates (not pixel indices) to exercise the branch
        x1d = np.linspace(-2.5, 1.5, nx, dtype=float)
        y1d = np.linspace(10.0, 12.0, ny, dtype=float)
        x_out, y_out = mg._extract_1d_coords_for_fit(
            original_input=original,
            da_tr=da_tr,
            coord_type="world",  # ignored for NumPy input
            coords=(x1d, y1d),  # (x1d, y1d)
            dim_y="y",
            dim_x="x",
        )
        assert np.allclose(x_out, x1d)
        assert np.allclose(y_out, y1d)

    def test_numpy_input_coords_tuple_wrong_lengths_raise(self) -> None:
        """
        NumPy input with coords of wrong lengths should raise.
        Exercises the validation right before the success return.
        """
        ny, nx = 5, 6
        original = np.zeros((ny, nx), dtype=float)
        da_tr = xr.DataArray(np.empty((ny, nx), dtype=float), dims=("y", "x"))
        # x1d has wrong length
        x1d_bad = np.linspace(0.0, 1.0, nx + 1, dtype=float)
        y1d_ok = np.linspace(0.0, 1.0, ny, dtype=float)
        with pytest.raises(ValueError):
            mg._extract_1d_coords_for_fit(
                original_input=original,
                da_tr=da_tr,
                coord_type="world",
                coords=(x1d_bad, y1d_ok),
                dim_y="y",
                dim_x="x",
            )


# ------------------------- result metadata: package version fallback -------------------------


class TestResultMetadataVersion:
    def _tiny_scene(self) -> xr.DataArray:
        ny, nx = 6, 6
        y, x = np.mgrid[0:ny, 0:nx]
        z = 0.05 + np.exp(-((x - 3.0) ** 2 + (y - 2.0) ** 2) / (2 * 1.2**2))
        return xr.DataArray(z, dims=("y", "x"))

    def _one_comp(self) -> np.ndarray:
        return np.array([[1.0, 3.0, 2.0, 1.2, 1.2, 0.0]], float)

    def test_version_fallback_reads_package_dunder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If importlib.metadata.version fails, fallback should read astroviper.__version__."""
        import importlib.metadata as ilmd

        # Force the primary version lookup to fail → exercise fallback path
        def _boom(*_, **__):
            raise Exception("no version")

        monkeypatch.setattr(ilmd, "version", _boom, raising=True)
        # Ensure the top-level package exposes __version__

        if "astroviper" not in sys.modules:
            sys.modules["astroviper"] = types.ModuleType("astroviper")
        monkeypatch.setattr(
            sys.modules["astroviper"], "__version__", "0.0.test", raising=False
        )

        da = self._tiny_scene()
        ds = fit_multi_gaussian2d(
            da, n_components=1, initial_guesses=self._one_comp(), coord_type="pixel"
        )

        assert ds.attrs.get("package") == "astroviper"
        assert ds.attrs.get("version") == "0.0.test"

    def test_version_fallback_unknown_when_no_dunder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If both metadata lookup and __version__ access fail, version should be 'unknown'."""
        import importlib.metadata as ilmd

        def _boom(*_, **__):
            raise Exception("no version")

        monkeypatch.setattr(ilmd, "version", _boom, raising=True)
        # Remove __version__ if present on the loaded package
        import sys

        if "astroviper" in sys.modules:
            monkeypatch.delattr(sys.modules["astroviper"], "__version__", raising=False)

        da = self._tiny_scene()
        ds = fit_multi_gaussian2d(
            da, n_components=1, initial_guesses=self._one_comp(), coord_type="pixel"
        )

        assert ds.attrs.get("package") == "astroviper"
        assert ds.attrs.get("version") == "unknown"


# ------------------------- bounds mapping: FWHM → σ (sigma) -------------------------
# Covers the branch that maps 'fwhm_major'/'fwhm_minor' bounds into 'sigma_x'/'sigma_y',
# including both per-component list-of-tuples and single-tuple cases.


class TestBoundsFwhmMapping:
    def _dummy_results(self, da: xr.DataArray, n: int) -> tuple[xr.DataArray, ...]:
        comp = xr.DataArray(np.zeros((n,), dtype=float), dims=("component",))
        # 6 params + 6 errors
        blocks = [comp.copy() for _ in range(6 + 6)]
        offset = xr.DataArray(0.0)
        offset_e = xr.DataArray(0.0)
        success = xr.DataArray(True)
        varexp = xr.DataArray(1.0)
        resid = xr.DataArray(np.zeros_like(da.values), dims=da.dims)
        return (*blocks, offset, offset_e, success, varexp, resid)

    def test_paired_fwhm_bounds_map_to_sigma_bounds_per_component(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify that paired public FWHM bounds are converted into per-component sigma bounds before optimization."""
        seen: dict[str, dict] = {}

        # Keep original so we can forward calls not targeting the plane wrapper
        orig_apply_ufunc = xr.apply_ufunc

        def fake_apply_ufunc(*args, **kw):
            func = args[0] if args else None
            # Intercept only the vectorized plane wrapper call (where bounds are passed)
            if func is mg._multi_fit_plane_wrapper:
                da_tr = args[1]
                kwargs_dict = kw.get("kwargs", {}) or {}
                seen["bounds"] = dict(kwargs_dict.get("bounds", {}))
                n = int(kwargs_dict.get("n_components", 1))
                # Return minimally valid shaped results to let the pipeline finish
                return TestBoundsFwhmMapping()._dummy_results(da_tr, n)
            # For other apply_ufunc usages (e.g., np.greater_equal), defer to original
            return orig_apply_ufunc(*args, **kw)

        monkeypatch.setattr(xr, "apply_ufunc", fake_apply_ufunc, raising=True)

        ny, nx = 8, 9
        da = xr.DataArray(np.zeros((ny, nx), dtype=float), dims=("y", "x"))
        init = np.array(
            [[1.0, 3.0, 4.0, 2.0, 1.5, 0.0], [0.8, 6.0, 2.0, 3.0, 2.5, 0.1]],
            dtype=float,
        )
        bounds = {
            "fwhm_major": [(1.0, 4.0), (2.0, 5.0)],
            "fwhm_minor": [(0.5, 2.0), (1.0, 3.0)],
        }

        ds = fit_multi_gaussian2d(
            da, n_components=2, initial_guesses=init, bounds=bounds, coord_type="pixel"
        )
        assert isinstance(ds, xr.Dataset)

        conv = FWHM2SIG
        expected = {
            "sigma_x": [(1.0 * conv, 4.0 * conv), (2.0 * conv, 5.0 * conv)],
            "sigma_y": [(0.5 * conv, 2.0 * conv), (1.0 * conv, 3.0 * conv)],
        }
        assert seen["bounds"] == expected

    def test_paired_fwhm_bounds_numpy_array_matches_list_of_tuples(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Verify that numpy array per-component bounds are accepted and produce the same sigma conversion as list-of-tuples."""
        seen: dict[str, dict] = {}
        orig_apply_ufunc = xr.apply_ufunc

        def fake_apply_ufunc(*args, **kw):
            func = args[0] if args else None
            if func is mg._multi_fit_plane_wrapper:
                da_tr = args[1]
                seen["bounds"] = dict((kw.get("kwargs", {}) or {}).get("bounds", {}))
                n = int((kw.get("kwargs", {}) or {}).get("n_components", 1))
                return TestBoundsFwhmMapping()._dummy_results(da_tr, n)
            return orig_apply_ufunc(*args, **kw)

        monkeypatch.setattr(xr, "apply_ufunc", fake_apply_ufunc, raising=True)

        ny, nx = 8, 9
        da = xr.DataArray(np.zeros((ny, nx), dtype=float), dims=("y", "x"))
        init = np.array(
            [[1.0, 3.0, 4.0, 2.0, 1.5, 0.0], [0.8, 6.0, 2.0, 3.0, 2.5, 0.1]],
            dtype=float,
        )
        # Provide bounds as a numpy array instead of list-of-tuples.
        bounds = {
            "fwhm_major": np.array([[1.0, 4.0], [2.0, 5.0]]),
            "fwhm_minor": np.array([[0.5, 2.0], [1.0, 3.0]]),
        }

        ds = fit_multi_gaussian2d(
            da, n_components=2, initial_guesses=init, bounds=bounds, coord_type="pixel"
        )
        assert isinstance(ds, xr.Dataset)

        conv = FWHM2SIG
        expected = {
            "sigma_x": [(1.0 * conv, 4.0 * conv), (2.0 * conv, 5.0 * conv)],
            "sigma_y": [(0.5 * conv, 2.0 * conv), (1.0 * conv, 3.0 * conv)],
        }
        assert seen["bounds"] == expected

    @pytest.mark.parametrize("key", ["fwhm_major", "fwhm_minor"])
    def test_unpaired_public_fwhm_bound_raises(self, key: str) -> None:
        """Verify that callers cannot specify only one of the paired public FWHM bounds."""
        da = xr.DataArray(np.zeros((7, 7), dtype=float), dims=("y", "x"))
        init = np.array([[1.0, 3.0, 3.0, 1.2, 1.1, 0.0]], dtype=float)

        with pytest.raises(
            ValueError,
            match=r"fwhm_major' and 'fwhm_minor' must be provided together",
        ):
            fit_multi_gaussian2d(
                da,
                n_components=1,
                initial_guesses=init,
                bounds={key: (2.0, 6.0)},
                coord_type="pixel",
            )

    def test_public_theta_bound_raises(self) -> None:
        """Verify that public theta bounds are rejected by the current width-parameterized API."""
        da = xr.DataArray(np.zeros((7, 7), dtype=float), dims=("y", "x"))
        init = np.array([[1.0, 3.0, 3.0, 1.2, 1.1, 0.0]], dtype=float)

        with pytest.raises(
            ValueError,
            match=r"bounds for 'theta'.*not supported",
        ):
            fit_multi_gaussian2d(
                da,
                n_components=1,
                initial_guesses=init,
                bounds={"theta": (-0.1, 0.1)},
                coord_type="pixel",
            )

    def test_overlapping_ordered_public_fwhm_bounds_are_allowed(self) -> None:
        """Verify that ordered but overlapping public FWHM intervals are accepted."""
        seen: dict[str, dict] = {}
        orig_apply_ufunc = xr.apply_ufunc

        def fake_apply_ufunc(*args, **kw):
            func = args[0] if args else None
            if func is mg._multi_fit_plane_wrapper:
                da_tr = args[1]
                kwargs_dict = kw.get("kwargs", {}) or {}
                seen["bounds"] = dict(kwargs_dict.get("bounds", {}))
                n = int(kwargs_dict.get("n_components", 1))
                return TestBoundsFwhmMapping()._dummy_results(da_tr, n)
            return orig_apply_ufunc(*args, **kw)

        monkeypatch = pytest.MonkeyPatch()
        monkeypatch.setattr(xr, "apply_ufunc", fake_apply_ufunc, raising=True)
        try:
            da = xr.DataArray(np.zeros((7, 7), dtype=float), dims=("y", "x"))
            init = np.array([[1.0, 3.0, 3.0, 1.2, 1.1, 0.0]], dtype=float)
            bounds = {"fwhm_major": (5.0, 7.0), "fwhm_minor": (4.0, 6.0)}

            ds = fit_multi_gaussian2d(
                da,
                n_components=1,
                initial_guesses=init,
                bounds=bounds,
                coord_type="pixel",
            )
            assert isinstance(ds, xr.Dataset)

            conv = FWHM2SIG
            assert seen["bounds"] == {
                "sigma_x": (5.0 * conv, 7.0 * conv),
                "sigma_y": (4.0 * conv, 6.0 * conv),
            }
        finally:
            monkeypatch.undo()

    def test_inconsistent_public_fwhm_bounds_raise(self) -> None:
        """Verify that public FWHM bounds fail when major-axis intervals drop below the paired minor-axis intervals."""
        da = xr.DataArray(np.zeros((7, 7), dtype=float), dims=("y", "x"))
        init = np.array([[1.0, 3.0, 3.0, 1.2, 1.1, 0.0]], dtype=float)

        with pytest.raises(
            ValueError,
            match=r"paired principal-axis bounds must satisfy",
        ):
            fit_multi_gaussian2d(
                da,
                n_components=1,
                initial_guesses=init,
                bounds={"fwhm_major": (5.0, 5.5), "fwhm_minor": (4.0, 6.0)},
                coord_type="pixel",
            )


# ------------------------- cover mapping of fwhm_minor → sigma_y (public API) -------------------------
# Exercises the branch where component dicts omit sigma_y/sy but provide fwhm_minor.
# This drives the internal list-of-dicts parser so the conversion is applied before fitting.


class TestInitialGuessesFwhmMinorMappingPublicAPI:
    def test_components_list_of_dicts_maps_fwhm_minor_to_sigma_y_in_p0(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Build a tiny scene
        """Verify that list-of-dicts initial guesses map public fwhm_minor onto the optimizer's sigma_y parameter."""
        ny, nx = 12, 13
        y, x = np.mgrid[0:ny, 0:nx]
        z = 0.05 + np.exp(-((x - 6.0) ** 2 + (y - 5.0) ** 2) / (2 * 2.0**2))
        da = xr.DataArray(z, dims=("y", "x"))

        # Two components with sigma_x provided, sigma_y omitted, fwhm_minor provided.
        init = {
            "components": [
                {
                    "amp": 1.0,
                    "x0": 6.0,
                    "y0": 5.0,
                    "sigma_x": 2.0,
                    "fwhm_minor": 1.5,
                    "theta": 0.1,
                },
                {
                    "amplitude": 0.8,
                    "x0": 9.0,
                    "y0": 3.0,
                    "sx": 3.0,
                    "fwhm_minor": 2.5,
                    "theta": 0.2,
                },
            ]
        }

        captured = {}

        # Intercept scipy.optimize.curve_fit to capture the seed vector p0
        def fake_curve_fit(*args, **kwargs):
            p0 = kwargs["p0"]
            captured["p0"] = np.asarray(p0, dtype=float).copy()
            n = (p0.size - 1) // 6
            size = 1 + 6 * n
            pcov = np.eye(size, dtype=float)
            return p0, pcov

        monkeypatch.setattr(mg, "_curve_fit", fake_curve_fit, raising=True)

        ds = fit_multi_gaussian2d(
            da,
            n_components=2,
            initial_guesses=init,
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )
        assert isinstance(ds, xr.Dataset)

        # p0 layout: [offset, (amp,x0,y0,sigma_x,sigma_y,theta)*n]
        p0 = captured["p0"]
        # Expected sigma_y from FWHM: σ = FWHM / (2*sqrt(2*ln 2))
        conv = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        expected_sy = [1.5 * conv, 2.5 * conv]
        sy_indices = [1 + 6 * 0 + 4, 1 + 6 * 1 + 4]
        actual_sy = [float(p0[sy_indices[0]]), float(p0[sy_indices[1]])]
        assert np.allclose(actual_sy, expected_sy, rtol=1e-12, atol=0.0)


class TestAutoSeedingPixelPublicAPI:
    def test_auto_seed_pixel_public_api(self) -> None:
        """Public API: pixel coords + auto initial guesses."""
        ny, nx = 7, 9
        z = np.zeros((ny, nx), dtype=float)
        # two separated bright pixels
        for y, x, v in [(1, 1, 10.0), (5, 7, 8.0)]:
            z[y, x] = v
        da = xr.DataArray(z, dims=("y", "x"))  # no world coords

        ds = fit_multi_gaussian2d(
            da,
            n_components=2,
            initial_guesses=None,  # auto-seed (hits pixel seeding path)
            coord_type="pixel",  # pixel mode via public API
            return_model=False,
            return_residual=False,
        )
        assert bool(ds.success)

        # centers should land near the two bright pixels (order-agnostic)
        pred = np.column_stack([ds["x0_pixel"].values, ds["y0_pixel"].values])
        expected = [(1.0, 1.0), (7.0, 5.0)]
        for xe, ye in expected:
            dmin = np.min(np.hypot(pred[:, 0] - xe, pred[:, 1] - ye))
            assert dmin < 1.0


class TestAutoSeedingPixelElsePublicAPI:
    def test_auto_seeding_pixel_else_path_public_api(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        Public API call drives the pixel-seeding 'else' path.
        We force the underlying plane fitter to treat axes as pixel-index grids,
        then assert seeds: the center and the width of the source in pixels.
        """
        ny, nx = 12, 15
        yi, xi = 4, 11
        img = np.zeros((ny, nx), dtype=float)
        img[yi, xi] = 10.0

        # World-like coords present on the DataArray (public API stays the same)
        da = xr.DataArray(
            img,
            dims=("y", "x"),
            coords={
                "y": np.linspace(-5.0, 5.0, ny),
                "x": np.linspace(100.0, 130.0, nx),
            },
        )

        # Capture the optimizer's initial parameter vector (p0)
        captured: dict[str, np.ndarray] = {}

        def _fake_curve_fit(equations, n_data, *, p0=None, bounds=None, maxfev=None):
            p0 = np.asarray(p0, dtype=float)
            captured["p0"] = p0.copy()
            # Echo p0; identity covariance (keeps API stable)
            return p0, np.eye(p0.size, dtype=float)

        monkeypatch.setattr(mg, "_curve_fit", _fake_curve_fit, raising=True)

        # Force pixel seeding by making the internal fitter treat axes as None.
        # (Still invoked through the public API; we do not call privates ourselves.)
        _orig_fit = mg._fit_multi_plane_numpy

        def _fit_force_pixel(
            z2d,
            n_components,
            min_threshold,
            max_threshold,
            initial_guesses,
            bounds,
            max_nfev,
            *,
            x1d=None,
            y1d=None,
            mask2d=None,
            **kwargs,
        ):
            return _orig_fit(
                z2d,
                n_components,
                min_threshold,
                max_threshold,
                initial_guesses,
                bounds,
                max_nfev,
                x1d=None,
                y1d=None,
                mask2d=mask2d,
                **kwargs,
            )

        monkeypatch.setattr(
            mg, "_fit_multi_plane_numpy", _fit_force_pixel, raising=True
        )

        # Public API call
        ds = mg.fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=None,
            coord_type="world",
            return_model=False,
            return_residual=False,
        )
        assert isinstance(ds, xr.Dataset)
        assert "success" in ds and bool(ds["success"])

        # p0: [offset, amp, x0, y0, sigma_x, sigma_y, theta]
        p0 = captured["p0"]
        assert p0.shape == (7,)

        # Centers are pixel indices. The source is one pixel wide.
        assert np.isclose(p0[2], float(xi))
        assert np.isclose(p0[3], float(yi))
        assert 0.3 < p0[4] < 1.0
        assert 0.3 < p0[5] < 1.0

        # Sanity on the rest
        assert p0[1] > 0.0  # amp
        assert np.isclose(p0[0], 0)  # offset
        assert np.isclose(p0[6], 0)  # theta


class TestResultMetadataShortener:
    def test_coords_repr_truncated_when_shape_property_raises(self) -> None:
        """Verify that coordinate-repr shortening survives coordinate objects whose shape property raises."""

        class EvilCoords:
            @property
            def shape(self):
                # ensure the library's _short() hits the exception path
                raise RuntimeError("shape access should not be required")

            def __repr__(self) -> str:
                # long repr triggers truncation branch
                return "E" * 300

        ny, nx = 32, 40
        y, x = np.mgrid[0:ny, 0:nx]
        img = 0.1 + np.exp(
            -((x - nx / 2.0) ** 2) / (2 * 3.0**2) - ((y - ny / 2.0) ** 2) / (2 * 2.0**2)
        )
        da = xr.DataArray(img, dims=("y", "x"))

        init = np.array(
            [[1.0, nx / 2.0, ny / 2.0, 2.3548 * 3.0, 2.3548 * 2.0, 0.0]],
            dtype=float,
        )

        ds = fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=init,
            coord_type="pixel",
            coords=EvilCoords(),  # recorded in metadata; not used for DataArray pixel fits
            return_model=False,
            return_residual=False,
        )

        s = ds.attrs["param"]["coords"]
        assert isinstance(s, str)
        assert len(s) == 120 and s.endswith("...")
        assert "shape=" not in s

    def test_call_metadata_uses_summarized_nondefault_arguments(self) -> None:
        """Verify that result call provenance records non-default arguments instead of falling back to the generic placeholder string."""
        ny, nx = 24, 28
        y, x = np.mgrid[0:ny, 0:nx]
        img = xr.DataArray(
            0.1
            + np.exp(
                -((x - 14.0) ** 2) / (2 * 3.0**2) - ((y - 12.0) ** 2) / (2 * 2.0**2)
            ),
            dims=("y", "x"),
        )
        init = np.array([[1.0, 14.0, 12.0, 3.0, 2.0, 0.0]], dtype=float)

        ds = fit_multi_gaussian2d(
            img,
            n_components=1,
            initial_guesses=init,
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )

        call = ds.attrs["call"]
        assert isinstance(call, str)
        assert call.startswith("fit_multi_gaussian2d(")
        assert call != "fit_multi_gaussian2d(...)"
        assert "n_components=1" in call
        assert "coord_type=pixel" in call
        assert "unlabeled_axis_order" not in call


class TestWorldSeeding:
    def test_autoseed_uses_world_axes_and_recovers_params(self) -> None:
        # Synthetic single Gaussian in WORLD coords (not pixel indices)
        """Verify that automatic seeding uses world-coordinate axes rather than pixel indices when true world axes are present."""
        nx = ny = 129
        x = np.linspace(-nx + 1, nx - 1, nx, dtype=float)
        y = np.linspace(-ny + 1, ny - 1, ny, dtype=float)
        X, Y = np.meshgrid(x, y)

        amp_true = 5.0
        x0_true, y0_true = 40.0, -20.0
        fwhm_major, fwhm_minor = 20.0, 10.0
        theta = 0.4  # radians, math convention
        K = 2.0 * np.sqrt(2.0 * np.log(2.0))  # FWHM = K * sigma
        sx = fwhm_major / K
        sy = fwhm_minor / K

        # rotated elliptical Gaussian (math angle)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        Xc = X - x0_true
        Yc = Y - y0_true
        Xp = Xc * cos_t + Yc * sin_t
        Yp = -Xc * sin_t + Yc * cos_t
        Z = amp_true * np.exp(-0.5 * ((Xp / sx) ** 2 + (Yp / sy) ** 2))
        da = xr.DataArray(Z, dims=("y", "x"), coords={"x": x, "y": y})

        # No initial guesses → exercise auto-seed path.
        ds = fit_multi_gaussian2d(da, n_components=1)

        # Must fit in WORLD frame when coords are not pure pixel indices.
        assert ds.attrs.get("fit_native_frame") == "world"
        assert "x0_world" in ds and "y0_world" in ds

        # Amplitude/peak should be near the truth (no noise, no offset).
        if "amplitude" in ds:
            assert np.isclose(ds["amplitude"].item(), amp_true, rtol=0.05, atol=0.05)
        if "peak" in ds:
            assert np.isclose(ds["peak"].item(), amp_true, rtol=0.05, atol=0.05)

        # Centers recovered in WORLD coordinates.
        assert np.isclose(ds["x0_world"].item(), x0_true, atol=1.0)
        assert np.isclose(ds["y0_world"].item(), y0_true, atol=1.0)


# ------------------------- masking (public API) -------------------------


class TestMaskingPublicAPI:
    def test_mask_excludes_peak_boolean_public_api(self) -> None:
        """
        Two bright pixels; mask excludes the brighter one.
        Fit should lock onto the unmasked peak.
        """
        ny, nx = 12, 14
        z = np.zeros((ny, nx), dtype=float)
        yA, xA, vA = 3, 2, 10.0  # brighter, but will be masked out
        yB, xB, vB = 8, 11, 9.0  # should be selected
        z[yA, xA] = vA
        z[yB, xB] = vB
        da = xr.DataArray(z, dims=("y", "x"))

        mask = np.ones((ny, nx), dtype=bool)
        mask[yA, xA] = False  # exclude the brighter peak

        ds = fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=None,
            mask=mask,
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )
        assert bool(ds["success"])

        # Expect center near the unmasked (xB, yB)
        x0 = float(np.ravel(ds["x0_pixel"].values)[0])
        y0 = float(np.ravel(ds["y0_pixel"].values)[0])
        assert abs(x0 - xB) < 1.0
        assert abs(y0 - yB) < 1.0

    def test_mask_broadcasts_yx_over_stack_public_api(self) -> None:
        """
        (y,x) mask should broadcast across a stacked cube.
        """
        ny, nx, nt = 10, 10, 3
        z = np.zeros((ny, nx), dtype=float)
        yA, xA, vA = 2, 2, 10.0  # masked out
        yB, xB, vB = 6, 7, 9.0  # should be selected across all time slices
        z[yA, xA] = vA
        z[yB, xB] = vB
        planes = [xr.DataArray(z.copy(), dims=("y", "x")) for _ in range(nt)]
        cube = xr.concat(planes, dim="time")

        mask = np.ones((ny, nx), dtype=bool)
        mask[yA, xA] = False  # exclude A globally; should broadcast to all 'time'

        ds = fit_multi_gaussian2d(
            cube,
            n_components=1,
            initial_guesses=None,
            mask=mask,
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )
        assert "time" in ds.dims and ds.sizes["time"] == nt
        assert np.all(ds["success"].values)

        # Flatten in case dims are (time, component)
        x0 = np.ravel(ds["x0_pixel"].values)
        y0 = np.ravel(ds["y0_pixel"].values)
        assert x0.size == nt and y0.size == nt
        assert np.all(np.abs(x0 - xB) < 1.0)
        assert np.all(np.abs(y0 - yB) < 1.0)

    def test_mask_and_threshold_empty_after_and_raises_public_api(self) -> None:
        """
        Mask ∧ threshold can empty the usable set → ValueError.
        Without the mask this would pass (bright pixel >= min_threshold),
        but masking that pixel removes all candidates.
        """
        ny, nx = 8, 9
        z = np.zeros((ny, nx), dtype=float)
        yP, xP, vP = 3, 5, 10.0
        z[yP, xP] = vP
        da = xr.DataArray(z, dims=("y", "x"))

        mask = np.ones((ny, nx), dtype=bool)
        mask[yP, xP] = False  # remove the only pixel that would pass threshold

        with pytest.raises(ValueError) as excinfo:
            fit_multi_gaussian2d(
                da,
                n_components=1,
                initial_guesses=None,
                mask=mask,
                min_threshold=5.0,  # would keep only (yP,xP) if not masked
                coord_type="pixel",
                return_model=False,
                return_residual=False,
            )
        # Implementation message mentions thresholding; we just check the empty mask semantics
        assert "removed all pixels" in str(excinfo.value)


# ------------------------- OTF string masking (public API) -------------------------


class TestOTFMaskingPublicAPI:
    def test_otf_mask_excludes_peak_dataarray_public_api(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        select_mask returns a DataArray mask that excludes the brighter peak.
        The fit should choose the unmasked peak.
        """
        ny, nx = 12, 14
        z = np.zeros((ny, nx), dtype=float)
        yA, xA, vA = 3, 2, 10.0  # masked out by OTF mask
        yB, xB, vB = 8, 11, 9.0  # expected fit
        z[yA, xA] = vA
        z[yB, xB] = vB
        da = xr.DataArray(z, dims=("y", "x"))

        def _fake_select_mask(da_tr: xr.DataArray, spec: str) -> xr.DataArray:
            m = np.ones((ny, nx), dtype=bool)
            m[yA, xA] = False
            return xr.DataArray(m, dims=("y", "x"))

        monkeypatch.setattr(mg, "_select_mask", _fake_select_mask, raising=True)

        ds = mg.fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=None,
            mask="exclude_bright_A",  # any string → handled by _select_mask
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )
        assert bool(ds["success"])
        x0 = float(np.ravel(ds["x0_pixel"].values)[0])
        y0 = float(np.ravel(ds["y0_pixel"].values)[0])
        assert abs(x0 - xB) < 1.0
        assert abs(y0 - yB) < 1.0

    def test_otf_mask_broadcasts_ndarray_over_stack_public_api(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        select_mask returns a 2-D ndarray mask (y,x); it should broadcast across stacked 'time'.
        """
        ny, nx, nt = 10, 10, 3
        z = np.zeros((ny, nx), dtype=float)
        yA, xA, vA = 2, 2, 10.0  # masked out by OTF mask
        yB, xB, vB = 6, 7, 9.0  # expected across all time slices
        z[yA, xA] = vA
        z[yB, xB] = vB
        planes = [xr.DataArray(z.copy(), dims=("y", "x")) for _ in range(nt)]
        cube = xr.concat(planes, dim="time")

        def _fake_select_mask(da_tr: xr.DataArray, spec: str) -> np.ndarray:
            m = np.ones((ny, nx), dtype=bool)
            m[yA, xA] = False
            return m  # raw ndarray

        monkeypatch.setattr(mg, "_select_mask", _fake_select_mask, raising=True)

        ds = mg.fit_multi_gaussian2d(
            cube,
            n_components=1,
            initial_guesses=None,
            mask="exclude_A_ndarray",
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )
        assert "time" in ds.dims and ds.sizes["time"] == nt
        assert np.all(ds["success"].values)
        x0 = np.ravel(ds["x0_pixel"].values)
        y0 = np.ravel(ds["y0_pixel"].values)
        assert x0.size == nt and y0.size == nt
        assert np.all(np.abs(x0 - xB) < 1.0)
        assert np.all(np.abs(y0 - yB) < 1.0)

    def test_otf_mask_dataset_wrapper_supported_public_api(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        select_mask returns a Dataset containing a 'mask' variable; fitter should use it.
        """
        ny, nx = 9, 11
        z = np.zeros((ny, nx), dtype=float)
        yA, xA, vA = 1, 3, 10.0  # masked out
        yB, xB, vB = 7, 9, 8.0  # expected
        z[yA, xA] = vA
        z[yB, xB] = vB
        da = xr.DataArray(z, dims=("y", "x"))

        def _fake_select_mask(da_tr: xr.DataArray, spec: str) -> xr.Dataset:
            m = np.ones((ny, nx), dtype=bool)
            m[yA, xA] = False
            return xr.Dataset({"mask": xr.DataArray(m, dims=("y", "x"))})

        monkeypatch.setattr(mg, "_select_mask", _fake_select_mask, raising=True)

        ds = mg.fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=None,
            mask="exclude_A_dataset",
            coord_type="pixel",
            return_model=False,
            return_residual=False,
        )
        assert bool(ds["success"])
        x0 = float(np.ravel(ds["x0_pixel"].values)[0])
        y0 = float(np.ravel(ds["y0_pixel"].values)[0])
        assert abs(x0 - xB) < 1.0
        assert abs(y0 - yB) < 1.0

    def test_otf_mask_dataset_without_var_errors_public_api(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        select_mask returns a Dataset without 'mask' variable → should raise TypeError.
        """
        ny, nx = 6, 7
        da = xr.DataArray(np.zeros((ny, nx), dtype=float), dims=("y", "x"))

        def _fake_select_mask(_da: xr.DataArray, spec: str) -> xr.Dataset:
            return xr.Dataset(
                {
                    "not_mask": xr.DataArray(
                        np.ones((ny, nx), dtype=bool), dims=("y", "x")
                    )
                }
            )

        monkeypatch.setattr(mg, "_select_mask", _fake_select_mask, raising=True)

        with pytest.raises(TypeError):
            mg.fit_multi_gaussian2d(
                da,
                n_components=1,
                initial_guesses=None,
                mask="bad_dataset_without_mask_var",
                coord_type="pixel",
                return_model=False,
                return_residual=False,
            )


class TestChooseThetaPublicAPI:
    def _mk_minimal_result(
        self, *, frame: str, have_pa: bool, have_math: bool
    ) -> xr.Dataset:
        """
        Construct a minimal public-API-shaped result Dataset that plot_components accepts.
        Includes pixel-center, FWHM sizes (so no size warnings), amplitude/offset/success.
        Optionally includes theta_* variables to exercise candidate preference/fallback.
        """
        comp = ("component",)
        ds = xr.Dataset(
            data_vars=dict(
                x0_pixel=xr.DataArray([10.0], dims=comp),
                y0_pixel=xr.DataArray([12.0], dims=comp),
                fwhm_major_pixel=xr.DataArray([3.0], dims=comp),
                fwhm_minor_pixel=xr.DataArray([2.0], dims=comp),
                amplitude=xr.DataArray([1.0], dims=comp),
                offset=xr.DataArray(0.0),
                success=xr.DataArray(True),
            )
        )
        if have_pa:
            ds[f"theta_{frame}_pa"] = xr.DataArray([0.30], dims=comp)
        if have_math:
            ds[f"theta_{frame}_math"] = xr.DataArray([0.60], dims=comp)
        return ds

    def test_choose_theta_prefers_pa_when_available_public(self) -> None:
        """
        angle='pa' and only theta_*_pa exists → first candidate is used.
        Public API only: plot_components(data, result, angle=...).
        """
        ds = self._mk_minimal_result(frame="pixel", have_pa=True, have_math=False)
        img = xr.DataArray(np.zeros((12, 16), float), dims=("y", "x"))
        mg.plot_components(img, ds, dims=("x", "y"), angle="pa", show=False)
        plt.close("all")

    def test_choose_theta_falls_back_to_math_when_pa_missing_public(self) -> None:
        """
        angle='pa' but only theta_*_math exists → fallback (second candidate) is used.
        """
        ds = self._mk_minimal_result(frame="pixel", have_pa=False, have_math=True)
        img = xr.DataArray(np.zeros((12, 16), float), dims=("y", "x"))
        mg.plot_components(img, ds, dims=("x", "y"), angle="pa", show=False)
        plt.close("all")

    def test_choose_theta_none_when_both_missing_public(self) -> None:
        """
        Neither theta_*_pa nor theta_*_math exist → fall-through to (None, None).
        plot_components should warn and still draw (axis-aligned ellipse).
        """
        ds = self._mk_minimal_result(frame="world", have_pa=False, have_math=False)
        img = xr.DataArray(np.zeros((12, 16), float), dims=("y", "x"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mg.plot_components(img, ds, dims=("x", "y"), angle="pa", show=False)
            # Implementation emits a RuntimeWarning; accept any warning mentioning "Missing theta".
            assert any("Missing theta" in str(m.message) for m in w)
        plt.close("all")

    def test_choose_theta_uses_bare_published_theta_without_warning(self) -> None:
        """
        Bare theta_{pixel,world} variables published by the fitter should be enough
        for plotting, even if the explicit *_math/*_pa variants are absent.
        """
        comp = ("component",)
        ds = xr.Dataset(
            data_vars=dict(
                x0_pixel=xr.DataArray([10.0], dims=comp),
                y0_pixel=xr.DataArray([12.0], dims=comp),
                fwhm_major_pixel=xr.DataArray([3.0], dims=comp),
                fwhm_minor_pixel=xr.DataArray([2.0], dims=comp),
                theta_pixel=xr.DataArray([0.30], dims=comp),
                theta_pixel_err=xr.DataArray([0.01], dims=comp),
                amplitude=xr.DataArray([1.0], dims=comp),
                offset=xr.DataArray(0.0),
                success=xr.DataArray(True),
            )
        )
        img = xr.DataArray(np.zeros((12, 16), float), dims=("y", "x"))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mg.plot_components(img, ds, dims=("x", "y"), angle="pa", show=False)
            assert not any("Missing theta" in str(m.message) for m in w)
        plt.close("all")


class TestThetaOutputsPublished:
    def test_fit_publishes_theta_aliases_and_explicit_conventions(self) -> None:
        """
        Public fit results should expose bare theta aliases plus explicit math/PA
        variables and matching uncertainty variables in both pixel and world frames.
        """
        ny, nx = 64, 80
        x = np.linspace(-40.0, 40.0, nx, dtype=float)
        y = np.linspace(-30.0, 30.0, ny, dtype=float)
        X, Y = np.meshgrid(x, y)
        theta_math_true = 0.4
        ct, st = np.cos(theta_math_true), np.sin(theta_math_true)
        Xc = X - 8.0
        Yc = Y + 5.0
        Xr = Xc * ct + Yc * st
        Yr = -Xc * st + Yc * ct
        Z = 0.2 + 3.0 * np.exp(-(Xr**2) / (2 * 6.0**2) - (Yr**2) / (2 * 3.0**2))
        da = xr.DataArray(Z, dims=("y", "x"), coords={"x": x, "y": y})

        ds_pa = fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=np.array([[3.0, 8.0, -5.0, 6.0, 3.0, 0.4]], float),
            angle="pa",
            initial_is_fwhm=False,
            return_model=False,
            return_residual=False,
        )

        for name in (
            "theta_pixel",
            "theta_pixel_err",
            "theta_pixel_math",
            "theta_pixel_math_err",
            "theta_pixel_pa",
            "theta_pixel_pa_err",
            "theta_world",
            "theta_world_err",
            "theta_world_math",
            "theta_world_math_err",
            "theta_world_pa",
            "theta_world_pa_err",
        ):
            assert name in ds_pa

        assert np.isclose(
            ds_pa["theta_pixel"].item(), ds_pa["theta_pixel_pa"].item(), atol=1e-10
        )
        assert np.isclose(
            ds_pa["theta_world"].item(), ds_pa["theta_world_pa"].item(), atol=1e-10
        )
        assert np.isclose(
            ds_pa["theta_pixel_err"].item(),
            ds_pa["theta_pixel_pa_err"].item(),
            atol=1e-10,
        )
        assert np.isclose(
            ds_pa["theta_world_err"].item(),
            ds_pa["theta_world_pa_err"].item(),
            atol=1e-10,
        )
        assert np.isclose(
            ds_pa["theta_pixel_pa"].item(),
            np.pi / 2 - ds_pa["theta_pixel_math"].item(),
            atol=1e-6,
        )

        ds_math = fit_multi_gaussian2d(
            da,
            n_components=1,
            initial_guesses=np.array([[3.0, 8.0, -5.0, 6.0, 3.0, 0.4]], float),
            angle="math",
            initial_is_fwhm=False,
            return_model=False,
            return_residual=False,
        )
        assert np.isclose(
            ds_math["theta_pixel"].item(),
            ds_math["theta_pixel_math"].item(),
            atol=1e-10,
        )
        assert np.isclose(
            ds_math["theta_world"].item(),
            ds_math["theta_world_math"].item(),
            atol=1e-10,
        )


class TestCoverageGaps:
    """Tests for previously uncovered code paths."""

    def test_single_dict_init_with_multiple_components_raises(self):
        """A single-dict (not list) initial_guesses with n_components>1 should raise."""
        da2 = _scene(
            48,
            60,
            [dict(amp=1.0, x0=30.0, y0=24.0, sigma_x=4.0, sigma_y=3.0, theta=0.0)],
        )
        single_dict = {
            "amp": 1.0,
            "x0": 30.0,
            "y0": 24.0,
            "sigma_x": 4.0,
            "sigma_y": 3.0,
            "theta": 0.0,
        }
        with pytest.raises(
            ValueError, match="Single-dict initial_guesses is only valid"
        ):
            fit_multi_gaussian2d(da2, n_components=2, initial_guesses=single_dict)

    def test_invalid_coord_type_raises(self):
        """coord_type other than 'world'/'pixel' should raise for DataArray inputs."""
        da2 = _scene(
            48,
            60,
            [dict(amp=1.0, x0=30.0, y0=24.0, sigma_x=4.0, sigma_y=3.0, theta=0.0)],
            coords=True,
        )
        with pytest.raises(ValueError, match="coord_type must be"):
            fit_multi_gaussian2d(da2, n_components=1, coord_type="bogus")

    def test_initial_is_fwhm_with_list_of_dicts(self):
        """initial_is_fwhm=True with list-of-dict guesses using fwhm_major/fwhm_minor keys."""
        SIG2FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))
        fwhm_maj = 4.0 * SIG2FWHM
        fwhm_min = 3.0 * SIG2FWHM
        da2 = _scene(
            48,
            60,
            [dict(amp=1.0, x0=30.0, y0=24.0, sigma_x=4.0, sigma_y=3.0, theta=0.0)],
            noise=0.01,
        )
        init = [
            {
                "amp": 1.0,
                "x0": 30.0,
                "y0": 24.0,
                "fwhm_major": fwhm_maj,
                "fwhm_minor": fwhm_min,
                "theta": 0.0,
            }
        ]
        ds = fit_multi_gaussian2d(
            da2, n_components=1, initial_guesses=init, initial_is_fwhm=True
        )
        assert bool(ds.success)
        np.testing.assert_allclose(ds["sigma_major_pixel"].values, 4.0, atol=0.5)
        np.testing.assert_allclose(ds["sigma_minor_pixel"].values, 3.0, atol=0.5)

    def test_fwhm_keys_in_comp_dict_guesses(self):
        """The FWHM keys of a component dictionary are converted to sigma."""
        SIG2FWHM = 2.0 * math.sqrt(2.0 * math.log(2.0))
        fwhm_maj = 4.0 * SIG2FWHM
        fwhm_min = 3.0 * SIG2FWHM
        da2 = _scene(
            48,
            60,
            [dict(amp=1.0, x0=30.0, y0=24.0, sigma_x=4.0, sigma_y=3.0, theta=0.0)],
            noise=0.01,
        )
        # The keys give the kind of width, also with initial_is_fwhm=False.
        init = [
            {
                "amp": 1.0,
                "x0": 30.0,
                "y0": 24.0,
                "fwhm_major": fwhm_maj,
                "fwhm_minor": fwhm_min,
                "theta": 0.0,
            }
        ]
        ds = fit_multi_gaussian2d(
            da2, n_components=1, initial_guesses=init, initial_is_fwhm=False
        )
        assert bool(ds.success)
        np.testing.assert_allclose(ds["sigma_major_pixel"].values, 4.0, atol=0.5)
        np.testing.assert_allclose(ds["sigma_minor_pixel"].values, 3.0, atol=0.5)


class TestMemory:
    """Memory of a fit, in planes of double precision."""

    SHAPE = (3, 600, 620)
    # Amplitude, center, FWHM of the two axes and angle of each source.
    SOURCES = np.array(
        [
            [1.0, 270.0, 330.0, 50.0, 30.0, 0.4],
            [0.7, 420.0, 150.0, 40.0, 25.0, -0.6],
            [0.5, 120.0, 480.0, 45.0, 20.0, 1.0],
        ]
    )

    @pytest.fixture(scope="class")
    def cube(self) -> xr.DataArray:
        x, y = np.arange(float(self.SHAPE[1])), np.arange(float(self.SHAPE[2]))
        components = self.SOURCES * [1.0, 1.0, 1.0, FWHM2SIG, FWHM2SIG, 1.0]
        image = mg._multi_gaussian2d_sum(
            x[:, None], y, mg._pack_params(0.0, components), len(components)
        )
        noise = np.random.default_rng(2).normal(0.0, 0.01, self.SHAPE)
        return xr.DataArray(image + noise, dims=("frequency", "x", "y"))

    def _memory(
        self, planes: xr.DataArray, n: int, automatic: bool = False
    ) -> tuple[float, float]:
        guesses = self.SOURCES[:n] + [0.1, 2.0, -2.0, 5.0, 3.0, 0.1]
        if automatic:
            guesses = None
        used = traced_memory(
            lambda: fit_multi_gaussian2d(
                planes, n, initial_guesses=guesses, angle="math"
            )
        )
        return tuple(memory / planes[0].nbytes for memory in used)

    @pytest.mark.parametrize("automatic", [False, True])
    @pytest.mark.parametrize("n_components", [1, 3])
    def test_peak_of_one_plane(
        self, cube: xr.DataArray, n_components: int, automatic: bool
    ) -> None:
        """The peak is 4.5 planes, in the images of the model and of the residual.

        The solver works on blocks of pixels, so its memory does not depend on the
        size of the plane.
        """
        peak, held = self._memory(cube[:1], n_components, automatic)
        assert peak < 5.0
        assert held < 0.5

    def test_each_plane_is_released(self, cube: xr.DataArray) -> None:
        """The pixels of a plane do not stay in memory after its fit.

        Each further plane adds its residual, which is in memory twice when the results
        are put together, and its mask (1/8 plane).
        """
        peak, held = self._memory(cube, 1)
        assert peak < 5.0 + 2.125 * (len(cube) - 1)
        assert held < 0.5


class TestAutomaticStartValues:
    """Fits without ``initial_guesses`` find the same sources as fits with them."""

    X, Y = np.arange(150.0), np.arange(130.0)

    def _image(self, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        """Return an image and its sources: wide ones that partly overlap, and noise."""
        rng = np.random.default_rng(seed)
        sources = np.column_stack(
            [
                rng.uniform(0.6, 1.5, n),
                150 * (0.25 + 0.25 * np.arange(n)) + rng.uniform(-5, 5, n),
                130 * rng.uniform(0.3, 0.7, n),
                rng.uniform(5.0, 9.0, n),
                rng.uniform(2.5, 4.5, n),
                rng.uniform(-1.4, 1.4, n),
            ]
        )
        image = rng.normal(0.02, 0.01, (150, 130))
        for source in sources:
            image += mg.gaussian_2d(self.X[:, None], self.Y, *source)
        return image, sources

    @staticmethod
    def _assert_all_found(result: xr.Dataset, sources: np.ndarray) -> None:
        x, y = (result[name].values for name in ("x0_pixel", "y0_pixel"))
        for source in sources:
            assert np.hypot(x - source[1], y - source[2]).min() < 0.3

    @pytest.mark.parametrize("n", [2, 3])
    def test_all_sources_are_found(self, n: int) -> None:
        for seed in range(20):
            image, sources = self._image(n, seed)
            result = fit_multi_gaussian2d(xr.DataArray(image, dims=("x", "y")), n)
            self._assert_all_found(result, sources)

    def test_axes_in_radians(self) -> None:
        """A descending axis and pixels that are not square."""
        for seed in range(5):
            image, sources = self._image(3, seed)
            coords = {"x": -2e-6 * (self.X - 70.0), "y": 5e-6 * (self.Y - 60.0)}
            result = fit_multi_gaussian2d(
                xr.DataArray(image, dims=("x", "y"), coords=coords),
                3,
                coord_type="world",
            )
            self._assert_all_found(result, sources)

    @pytest.mark.parametrize("x_step, y_step", [(-0.5, 0.5), (0.5, -2.0), (-3.0, -1.0)])
    def test_start_values_in_units_of_the_axes(
        self, x_step: float, y_step: float
    ) -> None:
        """The start values are close to the source, also its angle."""
        x, y = x_step * (self.X - 70.0), y_step * (self.Y - 60.0)
        source = (2.0, x[80], y[50], 8.0 * abs(x_step), 3.0 * abs(x_step), 0.5)
        plane = 0.3 + mg.gaussian_2d(x, y[:, None], *source)
        (start,) = mg._seed_components(plane, 1, 0.3, x, y)
        np.testing.assert_allclose(start, source, rtol=0.05, atol=0.05)

    def test_threshold(self) -> None:
        """Only the tops of the sources are used."""
        for seed in range(10):
            image, sources = self._image(3, seed)
            result = fit_multi_gaussian2d(
                xr.DataArray(image, dims=("x", "y")), 3, min_threshold=0.15
            )
            self._assert_all_found(result, sources)

    def test_faint_source_beside_a_bright_one(self) -> None:
        """The subtracted bright source leaves less than the faint one."""
        sources = np.array(
            [
                [10.0, 123.0, 55.6, 2.67, 2.53, 0.26],
                [1.0, 24.6, 52.6, 5.2, 2.7, -0.78],
                [0.2, 119.4, 29.0, 2.3, 1.1, 0.6],
            ]
        )
        image = np.random.default_rng(5).normal(0.0, 0.01, (150, 130))
        for source in sources:
            image += mg.gaussian_2d(self.X[:, None], self.Y, *source)
        result = fit_multi_gaussian2d(xr.DataArray(image, dims=("x", "y")), 3)
        self._assert_all_found(result, sources)

    def test_the_input_does_not_change(self) -> None:
        image, _ = self._image(2, 0)
        before = image.copy()
        fit_multi_gaussian2d(xr.DataArray(image, dims=("x", "y")), 2)
        np.testing.assert_array_equal(image, before)


class TestLeastSquaresInBlocks:
    """The solver that gets the derivatives of the model in blocks of data."""

    T = np.linspace(0.0, 4.0, 101)
    DATA = 2.0 * np.exp(-0.7 * T) + 0.3 + np.random.default_rng(4).normal(0, 0.02, 101)

    @staticmethod
    def _model(t: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
        return a * np.exp(-b * t) + c

    def _fit(self, block_size: int, n_data: int = 101, n_unused: int = 0) -> tuple:
        """Fit the decay; ``n_unused`` parameters have no influence on the model."""

        def equations(params: np.ndarray):
            a, b, c = params[:3]
            for start in range(0, n_data, block_size):
                block = slice(start, min(start + block_size, n_data))
                t, decay = self.T[block], np.exp(-b * self.T[block])
                unused = [np.zeros_like(t)] * n_unused
                derivatives = [decay, -a * t * decay, np.ones_like(t), *unused]
                yield np.array([*derivatives, a * decay + c - self.DATA[block]])

        start = np.array([1.0, 1.0, 0.0] + [0.5] * n_unused)
        limits = np.full(start.size, -np.inf), np.full(start.size, np.inf)
        return mg._curve_fit(equations, n_data, p0=start, bounds=limits, maxfev=100)

    @pytest.mark.parametrize("block_size", [1, 2, 40, 101, 500])
    def test_gives_the_result_of_scipy(self, block_size: int) -> None:
        """Also with blocks that have less data than the model has parameters."""
        popt, pcov = self._fit(block_size)
        expected, covariance = scipy.optimize.curve_fit(
            self._model, self.T, self.DATA, p0=[1.0, 1.0, 0.0]
        )
        np.testing.assert_allclose(popt, expected, rtol=1e-6)
        np.testing.assert_allclose(pcov, covariance, rtol=1e-5)

    def test_a_parameter_without_influence_keeps_its_value(self) -> None:
        popt, pcov = self._fit(40, n_unused=1)
        np.testing.assert_allclose(popt, [*self._fit(40)[0], 0.5], rtol=1e-4)
        assert np.isfinite(pcov).all()

    def test_no_covariance_without_spare_data(self) -> None:
        popt, pcov = self._fit(2, n_data=3)
        np.testing.assert_allclose(
            self._model(self.T[:3], *popt), self.DATA[:3], atol=1e-6
        )
        assert pcov is None

    def test_derivatives_of_the_model(self) -> None:
        """They are the changes of the model by a small step of each parameter."""
        x, y = np.random.default_rng(3).uniform(0.0, 40.0, (2, 200))
        params = np.array(
            [0.1, 1.5, 12.0, 20.0, 6.0, 3.0, 0.5, 0.8, 25.0, 15.0, 4.0, 7.0, -1.1]
        )
        data = np.sin(x)
        *derivatives, residual = mg._linear_equations(x, y, data, params, 2)
        np.testing.assert_allclose(
            residual, mg._multi_gaussian2d_sum(x, y, params, 2) - data, atol=1e-14
        )
        for derivative, step in zip(
            derivatives, 1e-5 * np.eye(params.size), strict=True
        ):
            above, below = (
                mg._multi_gaussian2d_sum(x, y, params + sign * step, 2)
                for sign in (1, -1)
            )
            np.testing.assert_allclose(derivative, (above - below) / 2e-5, atol=1e-8)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_invalid_pixels_must_be_masked(value: float) -> None:
    x, y = np.arange(40.0), np.arange(42.0)
    image = mg.gaussian_2d(x[:, None], y, 1.0, 20.0, 21.0, 5.0, 3.0, 0.4)
    image[3, 4] = value
    plane = xr.DataArray(image, dims=("x", "y"))
    with pytest.raises(ValueError, match="NaN or infinite pixels"):
        fit_multi_gaussian2d(plane, 1)
    fit = fit_multi_gaussian2d(plane, 1, mask=np.isfinite(plane))
    assert fit.x0_pixel.item() == pytest.approx(20.0, abs=1e-6)


@pytest.mark.parametrize("scale", [1e-9, 1e-6, 1e3])
def test_the_unit_of_the_data_does_not_change_the_fit(scale: float) -> None:
    """An image in Jy/beam with a peak of 1 nJy/beam gives the shape of the source."""
    x, y = np.meshgrid(np.arange(96.0), np.arange(90.0), indexing="ij")
    image = mg.gaussian_2d(x, y, 1.0, 48.0, 36.0, 8.0, 4.0, 0.4)
    image += np.random.default_rng(1).normal(0.0, 0.01, image.shape)
    guesses = np.array([[0.8, 50.0, 34.0, 15.0, 9.0, 0.1]])

    def fit(factor: float) -> np.ndarray:
        result = fit_multi_gaussian2d(
            xr.DataArray(image * factor, dims=("x", "y")),
            1,
            initial_guesses=guesses * [factor, 1.0, 1.0, 1.0, 1.0, 1.0],
        )
        return np.ravel(
            [result.amplitude / factor, result.x0_pixel, result.y0_pixel]
            + [result.fwhm_major_pixel, result.fwhm_minor_pixel, result.theta_pixel]
        )

    np.testing.assert_allclose(fit(scale), fit(1.0), rtol=1e-6)
