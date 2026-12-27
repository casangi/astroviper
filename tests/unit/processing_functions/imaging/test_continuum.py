"""Unit tests for continuum processing algorithms and validation."""

import sys
import warnings
from types import ModuleType

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.image_analysis import spectral_products
from astroviper.processing_functions.imaging.config_check import CONTINUUM_SINGLE_FIELD
from astroviper.processing_functions.imaging.gridders.anti_alias.degrid_visibility_grid import (
    degrid_visibility_grid_single_field,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    as_gridding_kernel,
    make_gridding_kernel,
)
from astroviper.processing_functions.imaging.imager_continuum_mvc_single_field import (
    ImagerContinuumMvcSingleField,
)
from astroviper.processing_functions.imaging.imager_registry import imager_name
from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    divide_taylor_polynomials,
    restore_continuum_image,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
    convert_primary_beam_to_reference_frequency,
)
from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
    add_uv_sampling_grid_continuum_single_field,
)
from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
    make_auto_mask_continuum,
)
from astroviper.processing_functions.imaging.model_update.continuum_model import (
    accumulate_continuum_model,
)
from astroviper.processing_functions.imaging.primary_beam.primary_beam_taylor import (
    fit_mfs_primary_beam_taylor,
    fit_mvc_primary_beam_taylor,
)
from astroviper.processing_functions.imaging.residual_update.make_residual_visibility_grid import (
    form_residual_grid_from_cache,
)
from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
    add_visibility_grid_continuum_single_field,
    add_visibility_grid_single_field,
)
from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
    make_visibility_model_continuum_single_field,
)
from astroviper.processing_functions.imaging.residual_update.mvc_taylor_normal_equations import (
    finalize_mvc_taylor_normal_equations,
    make_mvc_taylor_normal_equation_contributions,
)
from astroviper.processing_functions.imaging.residual_update.prepare_continuum_model import (
    apply_mvc_primary_beam_convention,
    prepare_model_uv_continuum_single_field,
    prepare_model_uv_mvc_single_field,
)
from astroviper.processing_functions.imaging.residual_update_continuum_single_field import (
    residual_update_continuum_single_field,
)
from astroviper.processing_functions.imaging.utils import Key
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    calculate_frequency_boundaries,
    get_frequency_map,
)
from astroviper.processing_functions.imaging.weight_statistics import (
    mfs_channel_imaging_weight_sums,
)
from astroviper.utils.io.continuum_cache import MVC_LOCAL_BEAM_STATIC_VARIABLES
from astroviper.utils.io.planes_without_fit import (
    NO_FIT_BEAM,
)
from tests.utils.continuum_images import (
    analyze_restored_for_numerics,
    convert_mvc_cubes_to_taylor_normal_equations,
    expected_spectral_mask,
    make_continuum_image,
    restore_continuum_for_numerics,
)


def test_psf_taylor_gridding_uses_output_views_and_reuses_order_zero_weights(
    monkeypatch,
):
    """Each Taylor order is gridded in place without a full temporary plane."""
    weights = np.ones((1, 1, 2, 1), dtype=np.float64, order="C")
    measurement_set = xr.Dataset(
        {
            "WEIGHT_IMAGING": (
                ("time", "baseline", "frequency", "polarization"),
                weights,
            ),
            "UVW": (
                ("time", "baseline", "uvw_label"),
                np.zeros((1, 1, 3), dtype=np.float64),
            ),
        },
        coords={"frequency": [90.0, 110.0]},
        attrs={
            "data_groups": {
                "base": {
                    "weight_imaging": "WEIGHT_IMAGING",
                    "uvw": "UVW",
                }
            }
        },
    )
    image = xr.Dataset(
        coords={
            "time": [0.0],
            "polarization": ["I"],
            "l": np.arange(4) * -1.0e-5,
            "m": np.arange(4) * 1.0e-5,
        },
        attrs={"type": "image_dataset", "data_groups": {"residual": {}}},
    )
    calls = []

    def fake_grid(grid, normalization, *args, **kwargs):
        order = len(calls)
        calls.append((grid, args[5]))
        grid[...] += order + 1
        normalization[...] = 7.0 + order

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp."
        "anti_alias_grid_uv_sampling",
        fake_grid,
    )

    add_uv_sampling_grid_continuum_single_field(
        measurement_set,
        as_gridding_kernel(
            np.ones(400)  # support-7 half kernel table, oversampling 100
        ),
        image,
        n_psf_taylor_terms=3,
        reference_frequency=100.0,
        fft_padding=1.0,
    )

    output_grid = image["UV_SAMPLING"].data
    assert len(calls) == 3
    assert all(np.shares_memory(grid, output_grid) for grid, _ in calls)
    assert calls[0][1] is weights
    np.testing.assert_array_equal(output_grid[:, 0], 1.0)
    np.testing.assert_array_equal(output_grid[:, 1], 2.0)
    np.testing.assert_array_equal(output_grid[:, 2], 3.0)
    np.testing.assert_array_equal(image["UV_SAMPLING_NORMALIZATION"], 7.0)


def _model_dataset(value, *, include_primary_beam=False):
    model = xr.DataArray(
        np.full((1, 2, 1, 2, 2), value, dtype=np.float64),
        dims=("time", "taylor_term", "polarization", "l", "m"),
        attrs={"description": "persistent model attributes"},
    )
    data_vars = {"SKY_MODEL": model}
    if include_primary_beam:
        data_vars["PRIMARY_BEAM"] = xr.DataArray(
            np.ones((1, 1, 1, 2, 2), dtype=np.float64),
            dims=("time", "frequency", "polarization", "l", "m"),
        )
    return xr.Dataset(
        data_vars,
        attrs={"data_groups": {"model": {"sky": "SKY_MODEL"}}},
    )


def test_accumulate_continuum_model_takes_the_initial_mvc_state():
    """The initial MVC state retains its Taylor model and effective beam."""
    initial = _model_dataset(2.0, include_primary_beam=True)

    actual = accumulate_continuum_model(
        initial,
        model_state_variables=ImagerContinuumMvcSingleField.model_state_variables,
    )

    assert set(actual.data_vars) == {"SKY_MODEL", "PRIMARY_BEAM"}
    np.testing.assert_array_equal(actual["SKY_MODEL"], initial["SKY_MODEL"])
    assert np.shares_memory(actual["SKY_MODEL"].values, initial["SKY_MODEL"].values)


def _mfs_grid_dataset(grid_value, normalization_value=4.0):
    """Construct a registered, globally reduced MFS Taylor UV grid."""
    dims = ("time", "taylor_term", "polarization", "u", "v")
    normalization_dims = ("time", "taylor_term", "polarization")
    return xr.Dataset(
        {
            "VISIBILITY": xr.DataArray(
                np.full((1, 2, 1, 2, 2), grid_value, dtype=np.complex128),
                dims=dims,
            ),
            "VISIBILITY_NORMALIZATION": xr.DataArray(
                np.full((1, 2, 1), normalization_value, dtype=np.float64),
                dims=normalization_dims,
            ),
        },
        attrs={
            "data_groups": {
                "residual": {
                    "visibility": "VISIBILITY",
                    "visibility_normalization": "VISIBILITY_NORMALIZATION",
                }
            }
        },
    )


def test_cached_mfs_grid_subtracts_model_but_preserves_normalization():
    """Cached-grid MFS forms GWVobs-GWDmodel without subtracting weight sums."""
    observed = _mfs_grid_dataset(5.0)
    model = _mfs_grid_dataset(1.5)

    assert form_residual_grid_from_cache(observed, model, grid_kind="MFS") is None

    np.testing.assert_array_equal(model.VISIBILITY, 3.5)
    np.testing.assert_array_equal(model.VISIBILITY_NORMALIZATION, 4.0)
    np.testing.assert_array_equal(observed.VISIBILITY, 5.0)
    assert model.attrs["visibility_grid_source"] == "cached_observed_minus_model"


def test_cached_mfs_grid_ignores_model_normalization():
    """Zero predicted samples may reduce its sum; the observed sum must win."""
    residual = _mfs_grid_dataset(1.5, normalization_value=3.0)
    form_residual_grid_from_cache(
        _mfs_grid_dataset(5.0, normalization_value=4.0), residual, grid_kind="MFS"
    )

    np.testing.assert_array_equal(residual.VISIBILITY, 3.5)
    np.testing.assert_array_equal(residual.VISIBILITY_NORMALIZATION, 4.0)


def test_cached_mvc_frequency_grid_subtracts_model_plane_by_plane():
    """MVC cache subtraction preserves every task-local channel and weight sum."""
    dims = ("time", "frequency", "polarization", "u", "v")
    normalization_dims = ("time", "frequency", "polarization")
    attrs = {
        "data_groups": {
            "residual": {
                "visibility": "VISIBILITY",
                "visibility_normalization": "VISIBILITY_NORMALIZATION",
            }
        }
    }
    coordinates = {"frequency": [1.0e9, 1.1e9]}
    observed = xr.Dataset(
        {
            "VISIBILITY": xr.DataArray(
                np.asarray([4.0, 7.0], dtype=np.complex128).reshape(1, 2, 1, 1, 1),
                dims=dims,
                coords=coordinates,
            ),
            "VISIBILITY_NORMALIZATION": xr.DataArray(
                np.asarray([2.0, 3.0]).reshape(1, 2, 1),
                dims=normalization_dims,
                coords=coordinates,
            ),
        },
        attrs=attrs,
    )
    model = observed.copy(deep=True)
    model["VISIBILITY"].data[...] = np.asarray([1.0, 2.5]).reshape(1, 2, 1, 1, 1)
    model["VISIBILITY_NORMALIZATION"].data[...] = 1.0

    form_residual_grid_from_cache(observed, model, grid_kind="MVC")

    np.testing.assert_allclose(
        model.VISIBILITY.values.ravel(),
        np.asarray([3.0, 4.5]),
    )
    np.testing.assert_array_equal(
        model.VISIBILITY_NORMALIZATION,
        observed.VISIBILITY_NORMALIZATION,
    )


def test_cached_grid_accepts_distinct_observed_and_model_groups():
    """Each cached-grid input resolves its explicitly named data group."""
    observed = _mfs_grid_dataset(5.0)
    model = _mfs_grid_dataset(1.5)
    observed.attrs["data_groups"]["observed"] = observed.attrs["data_groups"].pop(
        "residual"
    )
    model.attrs["data_groups"]["predicted"] = model.attrs["data_groups"].pop("residual")

    form_residual_grid_from_cache(
        observed,
        model,
        image_data_group_in_observed="observed",
        image_data_group_in_model="predicted",
    )

    np.testing.assert_array_equal(model.VISIBILITY, 3.5)
    np.testing.assert_array_equal(model.VISIBILITY_NORMALIZATION, 4.0)


def test_accumulate_continuum_model_adds_later_increment_positionally():
    """A later increment reproduces the former driver-side model addition."""
    previous = _model_dataset(0.0)
    previous.SKY_MODEL.loc[{"taylor_term": 0}] = 2.0
    previous.SKY_MODEL.loc[{"taylor_term": 1}] = 20.0
    increment = _model_dataset(0.0)
    increment.SKY_MODEL.loc[{"taylor_term": 0}] = 0.5
    increment.SKY_MODEL.loc[{"taylor_term": 1}] = 5.0

    actual = accumulate_continuum_model(
        increment,
        previous_model_xds=previous,
    )

    np.testing.assert_array_equal(actual.SKY_MODEL.isel(taylor_term=0), 2.5)
    np.testing.assert_array_equal(actual.SKY_MODEL.isel(taylor_term=1), 25.0)
    np.testing.assert_array_equal(previous.SKY_MODEL.isel(taylor_term=0), 2.0)
    np.testing.assert_array_equal(previous.SKY_MODEL.isel(taylor_term=1), 20.0)
    assert actual["SKY_MODEL"].attrs == previous["SKY_MODEL"].attrs


def test_continuum_prediction_degrids_and_accumulates_each_taylor_plane(monkeypatch):
    """Taylor planes are degridded separately and combined in visibility space."""
    ms_xds = xr.Dataset(
        coords={"time": [0.0], "frequency": [0.9e9, 1.1e9], "polarization": ["XX"]}
    )
    model_grid = np.empty((1, 2, 1, 2, 2), dtype=np.complex128)
    model_grid[:, 0, ...] = 2.0
    model_grid[:, 1, ...] = 3.0
    model_xds = xr.Dataset(
        {
            "MODEL_UV": (
                ("time", "taylor_term", "polarization", "u", "v"),
                model_grid,
            )
        },
        coords={"taylor_term": [0, 1], "l": [0.0, 1.0], "m": [0.0, 1.0]},
        attrs={"data_groups": {"model": {"visibility": "MODEL_UV"}}},
    )
    captured = []

    def fake_degrid(
        ms_arg,
        kernel,
        geometry,
        grid,
        time_map,
        frequency_map,
        polarization_map,
        **kwargs,
    ):
        captured.append(
            {
                "ms_xds": ms_arg,
                "geometry": geometry,
                "grid": grid.copy(),
                "frequency_map": frequency_map.copy(),
                "kwargs": kwargs,
            }
        )
        if "VISIBILITY_MODEL" not in ms_arg:
            ms_arg["VISIBILITY_MODEL"] = xr.DataArray(
                np.empty((1, 1, 2, 1), dtype=np.complex128),
                dims=("time", "baseline_id", "frequency", "polarization"),
            )
        ms_arg["VISIBILITY_MODEL"].values[...] = grid[0, 0, 0, 0, 0]

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.gridders.anti_alias.degrid_visibility_grid."
        "degrid_visibility_grid_single_field",
        fake_degrid,
    )
    make_visibility_model_continuum_single_field(
        {"partition": ms_xds},
        model_xds,
        as_gridding_kernel(np.ones(400)),
        n_taylor_terms=2,
        reference_frequency=1.0e9,
        ms_data_group_in_name="corrected",
    )
    assert len(captured) == 2
    np.testing.assert_array_equal(captured[0]["grid"], model_grid[:, 0:1, ...])
    np.testing.assert_array_equal(captured[1]["grid"], model_grid[:, 1:2, ...])
    for call in captured:
        np.testing.assert_array_equal(call["frequency_map"], [0, 0])
        assert call["ms_xds"] is ms_xds
        assert call["geometry"] is model_xds
        assert call["kwargs"]["ms_data_group_in_name"] == "corrected"
    np.testing.assert_allclose(ms_xds.VISIBILITY_MODEL[0, 0, :, 0], [1.7, 2.3])


def test_primary_beam_correction_restores_every_taylor_term():
    """PB correction uses the model-first convention for every Taylor term."""
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        clean_beam_kernel_ft,
        primary_beam_corrected_plane,
    )

    image = make_continuum_image(continuum_mode="mvc")
    primary_beam = np.linspace(0.25, 1.0, 64).reshape(1, 1, 8, 8)
    image["PRIMARY_BEAM"].data[...] = primary_beam
    model = image.SKY_MODEL.values.copy()
    residual = image.SKY_RESIDUAL.values.copy()
    beam = image.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values

    result, _ = restore_continuum_for_numerics(
        image,
        restoration_output="both",
        primary_beam_limit=0.2,
        continuum_mode="mvc",
    )
    corrected = result["SKY_PRIMARY_BEAM_CORRECTED_RESTORED"]
    assert corrected.dims == ("time", "taylor_term", "polarization", "l", "m")

    kernel_ft = clean_beam_kernel_ft(beam[0, 0], 8, 8, 1.0e-5, model.dtype, 1)
    for term in range(image.sizes["taylor_term"]):
        expected = primary_beam_corrected_plane(
            primary_beam[0, 0],
            0.2,
            model[0, term, 0],
            residual[0, term, 0],
            kernel_ft=kernel_ft,
        )
        np.testing.assert_allclose(corrected.values[0, term, 0], expected)
        old_post_restore_division = (
            result.SKY_RESTORED.values[0, term, 0] / primary_beam[0, 0]
        )
        assert not np.allclose(corrected.values[0, term, 0], old_post_restore_division)


def test_corrected_only_continuum_restoration_matches_the_both_product_path():
    """Corrected-only and dual-output restoration use corrected spectral terms."""
    both_image = make_continuum_image(continuum_mode="mvc")
    both_image = both_image.drop_dims("taylor_term").assign_coords(
        taylor_term=np.arange(3)
    )
    image_dims = ("time", "taylor_term", "polarization", "l", "m")
    model = np.zeros((1, 3, 1, 8, 8))
    model[0, :, 0, 4, 4] = (2.0, 17.0, 4.0)
    residual = np.empty_like(model)
    residual[:, 0] = 0.25
    residual[:, 1] = 0.50
    residual[:, 2] = 0.75
    both_image["SKY_MODEL"] = (image_dims, model)
    both_image["SKY_RESIDUAL"] = (image_dims, residual)
    primary_beam = np.linspace(0.25, 1.0, 64).reshape(1, 1, 8, 8)
    both_image["PRIMARY_BEAM"].data[...] = primary_beam
    both_image["PRIMARY_BEAM_TAYLOR"] = xr.zeros_like(both_image.SKY_MODEL)
    both_image.PRIMARY_BEAM_TAYLOR.loc[{"taylor_term": 0}] = (
        both_image.PRIMARY_BEAM.isel(frequency=0, drop=True)
        if "frequency" in both_image.PRIMARY_BEAM.dims
        else both_image.PRIMARY_BEAM
    )
    both_image.PRIMARY_BEAM_TAYLOR.loc[{"taylor_term": 1}] = -0.1
    corrected_only_image = both_image.copy(deep=True)

    both, _ = restore_continuum_for_numerics(
        both_image,
        primary_beam_limit=0.2,
        restoration_output="both",
        continuum_mode="mvc",
    )
    corrected_only, _ = restore_continuum_for_numerics(
        corrected_only_image,
        primary_beam_limit=0.2,
        restoration_output="primary_beam_corrected",
        continuum_mode="mvc",
    )

    assert "SKY_RESTORED" in both
    assert "SKY_RESTORED" not in corrected_only
    np.testing.assert_array_equal(
        corrected_only.SKY_PRIMARY_BEAM_CORRECTED_RESTORED,
        both.SKY_PRIMARY_BEAM_CORRECTED_RESTORED,
    )
    both = analyze_restored_for_numerics(both)
    corrected_only = analyze_restored_for_numerics(corrected_only)
    np.testing.assert_array_equal(corrected_only.ALPHA, both.ALPHA)
    np.testing.assert_array_equal(corrected_only.ALPHA_ERROR, both.ALPHA_ERROR)
    np.testing.assert_array_equal(corrected_only.BETA, both.BETA)
    expected_alpha = both.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(
        taylor_term=1
    ) / both.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(taylor_term=0)
    valid = expected_spectral_mask(
        both.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(taylor_term=0),
        both.SKY_RESIDUAL.isel(taylor_term=0),
        both.PRIMARY_BEAM.isel(taylor_term=0),
    )
    assert valid.any()
    np.testing.assert_array_equal(corrected_only.ALPHA, expected_alpha.where(valid))
    expected_beta = both.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(
        taylor_term=2
    ) / both.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(
        taylor_term=0
    ) - 0.5 * expected_alpha * (expected_alpha - 1.0)
    np.testing.assert_array_equal(corrected_only.BETA, expected_beta.where(valid))
    apparent_ratio = both.SKY_RESTORED.isel(taylor_term=1) / both.SKY_RESTORED.isel(
        taylor_term=0
    )
    assert not np.allclose(
        corrected_only.ALPHA.values[valid], apparent_ratio.values[valid]
    )
    assert corrected_only.attrs["data_groups"]["primary_beam_corrected_restored"][
        "sky"
    ] == ("SKY_PRIMARY_BEAM_CORRECTED_RESTORED")


def test_spectral_product_mask_uses_flat_noise_residual_per_polarization():
    """A bright residual in Stokes I must not mask a negative Stokes Q source."""
    image = make_continuum_image().reindex(polarization=["I", "Q"])
    image["SKY_MODEL"] = xr.zeros_like(image.SKY_MODEL)
    image["SKY_RESIDUAL"] = xr.zeros_like(image.SKY_RESIDUAL)
    image.SKY_MODEL.values[0, :, :, 4, 4] = [[20.0, -20.0], [-14.0, 14.0]]
    image.PRIMARY_BEAM.values[:] = 1
    image.PRIMARY_BEAM_TAYLOR.values[:] = 0
    image.PRIMARY_BEAM_TAYLOR.values[:, 0] = 1
    image.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values[:, 1] = (
        image.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values[:, 0]
    )
    restore_continuum_image(image)
    image.SKY_RESIDUAL.values[0, 0, :, 0, 0] = [300, 1]
    products = spectral_products(image)
    alpha = products.ALPHA.isel(time=0, frequency=0, l=4, m=4)
    assert np.isnan(alpha.sel(polarization="I"))
    assert alpha.sel(polarization="Q").item() == pytest.approx(-0.7)


def test_spectral_index_error_is_finite_when_taylor_one_is_zero():
    image = make_continuum_image()
    image.SKY_MODEL.values[:] = 0
    image.SKY_RESIDUAL.values[:] = 0
    restore_continuum_image(image)
    image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.values[:, 0] = 10
    image.SKY_RESIDUAL.values[:, 0] = 1
    image.SKY_RESIDUAL.values[:, 1] = 2
    products = spectral_products(image)
    np.testing.assert_array_equal(products.ALPHA, 0.0)
    np.testing.assert_allclose(products.ALPHA_ERROR, 0.2)


def test_mfs_restoration_divides_primary_beam_taylor_polynomial_before_restore():
    """MFS restores intrinsic coefficients obtained from J(x) = A(x) I(x)."""
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        restore_image_arrays,
    )

    image = make_continuum_image()
    image = image.drop_dims("taylor_term").assign_coords(taylor_term=np.arange(3))
    dims = ("time", "taylor_term", "polarization", "l", "m")
    beam_coefficients = np.empty((1, 3, 1, 8, 8), dtype=np.float64)
    beam_coefficients[:, 0] = np.linspace(0.3, 1.0, 64).reshape(1, 1, 8, 8)
    beam_coefficients[:, 1] = -0.15 * beam_coefficients[:, 0]
    beam_coefficients[:, 2] = 0.04 * beam_coefficients[:, 0]
    intrinsic_model = np.zeros_like(beam_coefficients)
    intrinsic_model[0, :, 0, 4, 4] = (2.0, -0.6, 0.25)
    intrinsic_residual = np.empty_like(beam_coefficients)
    intrinsic_residual[:, 0] = 0.10
    intrinsic_residual[:, 1] = -0.02
    intrinsic_residual[:, 2] = 0.01

    def multiply_taylor(left, right):
        product = np.zeros_like(right)
        for order in range(right.shape[1]):
            for beam_order in range(order + 1):
                product[:, order] += left[:, beam_order] * right[:, order - beam_order]
        return product

    image["SKY_MODEL"] = (dims, multiply_taylor(beam_coefficients, intrinsic_model))
    image["SKY_RESIDUAL"] = (
        dims,
        multiply_taylor(beam_coefficients, intrinsic_residual),
    )
    image["PRIMARY_BEAM_TAYLOR"] = (dims, beam_coefficients)
    image.attrs["data_groups"]["residual"]["primary_beam_taylor"] = (
        "PRIMARY_BEAM_TAYLOR"
    )

    result, _ = restore_continuum_for_numerics(
        image,
        primary_beam_limit=0.2,
        restoration_output="both",
        continuum_mode="mfs",
    )

    expected_products, _ = restore_image_arrays(
        intrinsic_residual,
        intrinsic_model,
        np.repeat(
            image.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values[:, None],
            3,
            axis=1,
        ),
        1.0e-5,
        output="apparent",
    )
    np.testing.assert_allclose(
        result.SKY_PRIMARY_BEAM_CORRECTED_RESTORED,
        expected_products["apparent"],
    )
    expected_residual = divide_taylor_polynomials(
        image.SKY_RESIDUAL,
        image.PRIMARY_BEAM_TAYLOR,
        0.2,
    )
    np.testing.assert_allclose(expected_residual, intrinsic_residual)
    expected_alpha = result.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(
        taylor_term=1
    ) / result.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(taylor_term=0)
    result = analyze_restored_for_numerics(result)
    valid = expected_spectral_mask(
        result.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(taylor_term=0),
        result.SKY_RESIDUAL.isel(taylor_term=0),
        result.PRIMARY_BEAM.isel(taylor_term=0),
    )
    assert valid.any()
    np.testing.assert_allclose(
        result.ALPHA, expected_alpha.where(valid), equal_nan=True
    )


def test_mfs_taylor_division_excludes_zero_beam_at_zero_limit():
    """MFS correction never divides by zero even when its cutoff is zero."""
    dims = ("time", "taylor_term", "polarization", "l", "m")
    apparent = xr.DataArray(np.ones((1, 2, 1, 2, 2)), dims=dims)
    beam = xr.ones_like(apparent)
    beam.data[:, 0, :, 0, 0] = 0.0
    beam.data[:, 0, :, 0, 1] = np.nan

    divided = divide_taylor_polynomials(apparent, beam, limit=0.0)
    model_divided = divide_taylor_polynomials(
        apparent,
        beam,
        limit=0.0,
        outside_value=0.0,
    )

    assert np.isnan(divided.values[..., 0, 0]).all()
    assert np.isnan(divided.values[..., 0, 1]).all()
    assert (model_divided.values[..., 0, 0] == 0.0).all()
    assert (model_divided.values[..., 0, 1] == 0.0).all()
    assert np.isfinite(divided.values[..., 1, :]).all()


# The PSF beam of make_continuum_image is (3e-5, 2e-5, 0.3) rad on 1e-5 rad
# pixels; this target contains it.
PSF_BEAM_PIXELS = (3.0, 2.0, 0.3)
TARGET_BEAM_PIXELS = (5.0, 3.5, 0.6)
TARGET_BEAM = [5.0e-5, 3.5e-5, 0.6]


def _continuum_target_image(dtype, continuum_mode="mfs"):
    """Two Taylor terms on 32 x 32 pixels: noise residuals, two model point
    sources and primary-beam Taylor terms that cross the 0.2 cutoff. The PSF
    beam stays float64, as the PSF fit gives it."""
    image = make_continuum_image(image_shape=(32, 32), continuum_mode=continuum_mode)
    radius = np.hypot(
        *np.meshgrid(np.arange(32) - 16.0, np.arange(32) - 16.0, indexing="ij")
    )
    power = np.clip(1.0 - radius / 20.0, 0.0, None)
    model = np.zeros((1, 2, 1, 32, 32))
    model[0, :, 0, 12, 19] = (2.0, -0.6)
    model[0, :, 0, 18, 10] = (1.0, 0.3)
    planes = {
        "SKY_MODEL": model,
        "SKY_RESIDUAL": 0.01 * np.random.default_rng(7).standard_normal(model.shape),
        "PRIMARY_BEAM_TAYLOR": np.stack([power, -0.2 * power])[None, :, None],
        "PRIMARY_BEAM": power[None, None],
    }
    for name, values in planes.items():
        image[name] = image[name].copy(data=values.astype(dtype))
    return image


def _apply(planes, transform):
    """Every ``(l, m)`` plane multiplied by ``transform`` on the rfft2 grid, in
    float64."""
    planes = np.asarray(planes, dtype=np.float64)
    return np.fft.irfft2(np.fft.rfft2(planes) * transform, s=planes.shape[-2:])


def _target_kernel_and_transform():
    from astroviper.processing_functions.imaging.imaging_conclude.restore import (
        clean_beam_kernel_ft,
    )
    from tests.unit.processing_functions.imaging.imaging_conclude.test_restore import (
        _correcting_transform,
    )

    return (
        clean_beam_kernel_ft(TARGET_BEAM, 32, 32, 1.0e-5, np.float64, 1),
        _correcting_transform(32, 32, PSF_BEAM_PIXELS, TARGET_BEAM_PIXELS),
    )


def _assert_close(value, expected, dtype):
    np.testing.assert_array_equal(np.isnan(value), np.isnan(expected))
    tolerance = 1e-6 if dtype == np.float32 else 1e-12
    error = np.nanmax(np.abs(np.asarray(value, dtype=np.float64) - expected))
    assert error <= tolerance * np.nanmax(np.abs(expected))


@pytest.mark.parametrize("n_taylor_terms", [1, 2])
@pytest.mark.parametrize("output", ["primary_beam_corrected", "both"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mfs_restore_to_a_target_convolves_the_taylor_divided_residual(
    n_taylor_terms, output, dtype
):
    """``TaylorDivide(M) * B_T + TaylorDivide(R)_0 * K``, finite inside the
    cutoff and NaN outside: the divided residual, zero outside the cutoff, is
    convolved after the division, as the divided model is. ALPHA_ERROR and its
    validity come from the unconvolved residuals."""
    image = _continuum_target_image(dtype).isel(taylor_term=slice(n_taylor_terms))
    kernel_ft, transform = _target_kernel_and_transform()
    primary_beam_taylor = image.PRIMARY_BEAM_TAYLOR.astype(np.float64)
    # Preserve the stored beam precision at the cutoff in the float64 reference.
    limit = float(dtype(0.2))
    divided_model, divided_residual = (
        divide_taylor_polynomials(
            image[name].astype(np.float64), primary_beam_taylor, limit, **options
        ).values
        for name, options in (
            ("SKY_MODEL", {"outside_value": 0.0}),
            ("SKY_RESIDUAL", {}),
        )
    )
    finite = np.isfinite(divided_residual)
    expected = np.where(
        finite,
        _apply(divided_model, kernel_ft)
        + _apply(np.where(finite, divided_residual, 0.0), transform),
        np.nan,
    )

    result, _ = restore_continuum_for_numerics(
        image,
        restoration_output=output,
        restoring_beam=TARGET_BEAM,
        continuum_mode="mfs",
    )

    corrected = result.SKY_PRIMARY_BEAM_CORRECTED_RESTORED
    inside = np.broadcast_to(primary_beam_taylor.values[:, :1] > limit, corrected.shape)
    assert np.isfinite(corrected.values[inside]).all()
    assert np.isnan(corrected.values[~inside]).all()
    _assert_close(corrected, expected, dtype)
    if n_taylor_terms == 1:
        assert "ALPHA" not in result
        return

    assert "ALPHA_ERROR" not in result
    result = analyze_restored_for_numerics(result)
    alpha = corrected.isel(taylor_term=1, drop=True) / corrected.isel(
        taylor_term=0, drop=True
    )
    rzero = result.SKY_RESIDUAL.isel(taylor_term=0, drop=True)
    rone = result.SKY_RESIDUAL.isel(taylor_term=1, drop=True)
    expected_error = np.sqrt(rone**2 + (alpha * rzero) ** 2) / abs(
        corrected.isel(taylor_term=0, drop=True)
    )
    zero = corrected.isel(taylor_term=0, drop=True)
    valid = expected_spectral_mask(zero, rzero, result.PRIMARY_BEAM.isel(taylor_term=0))
    expected_error = expected_error.where(valid)
    np.testing.assert_allclose(
        result.ALPHA_ERROR, expected_error, rtol=1e-6, equal_nan=True
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mvc_restore_to_a_target_convolves_the_divided_residual(dtype):
    """``(M / P) * B_T + (R_0 / P) * K``, NaN outside the cutoff."""
    image = _continuum_target_image(dtype, continuum_mode="mvc")
    kernel_ft, transform = _target_kernel_and_transform()
    model = image.SKY_MODEL.values
    residual = image.SKY_RESIDUAL.values
    primary_beam = image.PRIMARY_BEAM.values[:, None].astype(np.float64)
    inside = np.broadcast_to(image.PRIMARY_BEAM.values[:, None] > 0.2, model.shape)

    def divided(planes):
        return np.divide(planes, primary_beam, out=np.zeros(model.shape), where=inside)

    result, _ = restore_continuum_for_numerics(
        image,
        restoration_output="both",
        restoring_beam=TARGET_BEAM,
        continuum_mode="mvc",
    )

    # MVC removes the common beam, then reconstructs the actual apparent polynomial.
    coefficients = image.PRIMARY_BEAM_TAYLOR.values.astype(np.float64)
    positive = np.broadcast_to(primary_beam > 0, model.shape)
    sky_model, sky_residual = (
        np.divide(planes, primary_beam, out=np.zeros(model.shape), where=positive)
        for planes in (model, residual)
    )
    apparent_model, apparent_residual = (
        np.zeros_like(sky_model),
        np.zeros_like(sky_residual),
    )
    for order in range(model.shape[1]):
        for beam_order in range(order + 1):
            apparent_model[:, order] += (
                coefficients[:, beam_order] * sky_model[:, order - beam_order]
            )
            apparent_residual[:, order] += (
                coefficients[:, beam_order] * sky_residual[:, order - beam_order]
            )
    _assert_close(
        result.SKY_RESTORED,
        np.where(
            positive,
            _apply(apparent_model, kernel_ft) + _apply(apparent_residual, transform),
            np.nan,
        ),
        dtype,
    )
    _assert_close(
        result.SKY_PRIMARY_BEAM_CORRECTED_RESTORED,
        np.where(
            inside,
            _apply(divided(model), kernel_ft) + _apply(divided(residual), transform),
            np.nan,
        ),
        dtype,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_mtmfs_restore_to_a_target_corrects_every_principal_residual(dtype):
    """Every Taylor term's principal residual takes the Taylor-zero H."""
    from astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.mtmfs_clean import (
        mtmfs_principal_residual_for_restoration,
    )

    image = _continuum_target_image(dtype).drop_dims("psf_taylor_order")
    psf = np.zeros((1, 3, 1, 32, 32), dtype=dtype)
    psf[0, :, 0, 16, 16] = (1.0, 0.25, 0.5)
    image["POINT_SPREAD_FUNCTION"] = (
        ("time", "psf_taylor_order", "polarization", "l", "m"),
        psf,
    )
    residual = image.SKY_RESIDUAL.copy(deep=True)
    principal = mtmfs_principal_residual_for_restoration(
        image.SKY_RESIDUAL, image.POINT_SPREAD_FUNCTION
    )
    kernel_ft, transform = _target_kernel_and_transform()

    result, _ = restore_continuum_for_numerics(
        image, deconvolver="mtmfs", restoring_beam=TARGET_BEAM, continuum_mode="mfs"
    )

    intrinsic_model = divide_taylor_polynomials(
        image.SKY_MODEL.astype(np.float64),
        image.PRIMARY_BEAM_TAYLOR,
        0.2,
        outside_value=0.0,
    ).values
    intrinsic_residual = divide_taylor_polynomials(
        principal.astype(np.float64), image.PRIMARY_BEAM_TAYLOR, 0.2
    ).values
    finite = np.isfinite(intrinsic_residual)
    target_residual = np.where(
        finite, _apply(np.where(finite, intrinsic_residual, 0.0), transform), np.nan
    )
    _assert_close(
        result.SKY_PRIMARY_BEAM_CORRECTED_RESTORED,
        _apply(intrinsic_model, kernel_ft) + target_residual,
        dtype,
    )
    _assert_close(result.SKY_RESIDUAL, target_residual, dtype)
    xr.testing.assert_identical(image.SKY_RESIDUAL, residual)


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("output", ["apparent", "primary_beam_corrected", "both"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_continuum_target_equal_to_the_psf_beam_gives_the_none_result(
    continuum_mode, output, dtype
):
    restored = [
        restore_continuum_for_numerics(
            _continuum_target_image(dtype, continuum_mode),
            restoration_output=output,
            restoring_beam=restoring_beam,
            continuum_mode=continuum_mode,
        )[0]
        for restoring_beam in (None, [3.0e-5, 2.0e-5, 0.3])
    ]
    names = (
        "SKY_RESTORED",
        "SKY_PRIMARY_BEAM_CORRECTED_RESTORED",
        "ALPHA",
        "ALPHA_ERROR",
        "BEAM_FIT_PARAMS_SKY_RESTORED",
    )
    for name in names:
        assert (name in restored[0]) == (name in restored[1])
        if name in restored[0]:
            np.testing.assert_array_equal(restored[1][name], restored[0][name])


def test_mfs_impossible_target_raises_before_finalization(monkeypatch):
    import importlib

    finalizer = importlib.import_module(
        "astroviper.processing_functions.imaging.imaging_conclude.finalize_image"
    )

    def unexpected(*args, **kwargs):
        pytest.fail("An invalid target must be rejected before finalization")

    monkeypatch.setattr(finalizer, "finalize_image_products", unexpected)
    image = _continuum_target_image(np.float64)
    original = image.copy(deep=True)
    with pytest.raises(ValueError, match="cannot be achieved"):
        restore_continuum_image(
            image,
            restoration_output="primary_beam_corrected",
            restoring_beam=[5e-5, 1.5e-5, 0.3],
            continuum_mode="mfs",
        )
    xr.testing.assert_identical(image, original)


def test_continuum_restored_beam_variable_holds_the_target():
    result, _ = restore_continuum_for_numerics(
        _continuum_target_image(np.float32),
        restoring_beam=TARGET_BEAM,
        continuum_mode="mfs",
    )
    restored_beam = result.BEAM_FIT_PARAMS_SKY_RESTORED
    assert restored_beam.dims == (
        "time",
        "frequency",
        "polarization",
        "beam_params_label",
    )
    assert restored_beam.beam_params_label.values.tolist() == ["major", "minor", "pa"]
    assert restored_beam.dtype == np.float64
    np.testing.assert_array_equal(
        restored_beam, np.broadcast_to(TARGET_BEAM, restored_beam.shape)
    )
    assert restored_beam.attrs == {"type": "beam_fit_params_sky", "units": "rad"}
    restored_group = result.attrs["data_groups"]["restored"]
    assert restored_group["beam_fit_params_sky"] == "BEAM_FIT_PARAMS_SKY_RESTORED"


def _psf_beams(image, beams):
    """``image`` with the PSF beams ``beams``, laid out as its beam variable."""
    image["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"] = (
        image.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.copy(data=np.array(beams))
    )
    return image


def test_continuum_restore_without_a_target_records_the_beam_of_stokes_i():
    """The restore applies the PSF beam of Stokes I to Stokes Q too, whose own
    PSF beam differs, and records it in both."""
    beams = [[[3.0e-5, 2.0e-5, 0.3], [4.0e-5, 2.5e-5, -0.2]]]
    image = _psf_beams(_restore_memory_image(16, 2), beams)

    result, _ = restore_continuum_for_numerics(image, continuum_mode="mfs")

    restored_beam = result.BEAM_FIT_PARAMS_SKY_RESTORED
    assert restored_beam.dims == (
        "time",
        "frequency",
        "polarization",
        "beam_params_label",
    )
    assert restored_beam.beam_params_label.values.tolist() == ["major", "minor", "pa"]
    assert restored_beam.attrs == {"type": "beam_fit_params_sky", "units": "rad"}
    np.testing.assert_array_equal(restored_beam, [[[beams[0][0], beams[0][0]]]])
    restored_group = result.attrs["data_groups"]["restored"]
    assert restored_group["beam_fit_params_sky"] == "BEAM_FIT_PARAMS_SKY_RESTORED"


def test_continuum_restore_without_a_target_records_the_taylor_zero_beam():
    """A beam with a Taylor axis: the restore applies the beam of Taylor term
    zero to term one too, and records it in both."""
    image = _psf_beams(
        make_continuum_image(beam_axis="taylor_term"),
        [[[[3.0e-5, 2.0e-5, 0.3]], [[5.0e-5, 4.0e-5, -1.0]]]],
    )

    result, _ = restore_continuum_for_numerics(image)

    np.testing.assert_array_equal(
        result.BEAM_FIT_PARAMS_SKY_RESTORED,
        [[[[3.0e-5, 2.0e-5, 0.3]]]],
    )


@pytest.mark.parametrize("first_time_fitted", [True, False])
def test_continuum_restore_without_a_target_fills_planes_without_a_fit(
    first_time_fitted,
):
    """Stokes I of time 1 has no fit (zero axes, as a fit of a flagged plane
    has): it holds the beam tclean gives it, that of time 0, or a circle of
    1e-6 arcsec at 0 deg when time 0 has no fit either. The fits of Stokes Q
    play no part."""
    image = _restore_memory_image(16, 2)
    image = xr.concat([image, image.assign_coords(time=[1.0])], dim="time")
    beams = np.array(
        [
            [[3.0e-5, 2.0e-5, 0.3], [4.0e-5, 2.5e-5, -0.2]],
            [[0.0, 0.0, 0.0], [6.0e-5, 5.0e-5, -0.2]],
        ]
    )
    if not first_time_fitted:
        beams[0, 0] = np.nan
    image = _psf_beams(image, beams)

    result, _ = restore_continuum_for_numerics(image, continuum_mode="mfs")

    np.testing.assert_array_equal(
        result.BEAM_FIT_PARAMS_SKY_RESTORED,
        np.broadcast_to(
            beams[0, 0] if first_time_fitted else NO_FIT_BEAM, (2, 1, 2, 3)
        ),
    )


def test_continuum_restoring_beam_in_arcseconds_is_refused_on_a_direct_call():
    """[1.2, 1.0, 0.5] meant as arcseconds, on 32 x 32 pixels of 1e-5 rad."""
    with pytest.raises(ValueError, match="not smaller than the image"):
        restore_continuum_image(
            _continuum_target_image(np.float64),
            restoration_output="both",
            restoring_beam=[1.2, 1.0, 0.5],
            continuum_mode="mfs",
        )


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("output", ["primary_beam_corrected", "both"])
def test_continuum_corrected_restore_to_a_target_refuses_a_cutoff_below_1e_3(
    continuum_mode, output
):
    """Accepted: the cutoff 1e-3, the apparent image alone and no target."""

    def restore(**kwargs):
        return restore_continuum_image(
            _continuum_target_image(np.float64, continuum_mode),
            continuum_mode=continuum_mode,
            **kwargs,
        )

    for limit in (0.0, 1e-4, np.nextafter(1e-3, 0.0)):
        with pytest.raises(ValueError, match="below 1e-3"):
            restore(
                restoration_output=output,
                restoring_beam=TARGET_BEAM,
                primary_beam_limit=limit,
            )
        restore(
            restoration_output="apparent",
            restoring_beam=TARGET_BEAM,
            primary_beam_limit=limit,
        )
        restore(restoration_output=output, primary_beam_limit=limit)
    restore(
        restoration_output=output, restoring_beam=TARGET_BEAM, primary_beam_limit=1e-3
    )


def _restore_memory_image(n, n_polarizations):
    """One Taylor term of float32 n x n planes in every polarization, with a
    primary beam that crosses the 0.2 cutoff."""
    shape = (1, 1, n_polarizations, n, n)
    dims = ("time", "taylor_term", "polarization", "l", "m")
    offset = (np.arange(n) - n // 2) / (0.45 * n)
    power = np.broadcast_to(
        np.exp(-2.0 * (offset[:, None] ** 2 + offset[None, :] ** 2)), shape
    ).astype(np.float32)
    model = np.zeros(shape, dtype=np.float32)
    model[..., n // 3, n // 2] = 1.0
    residual = np.random.default_rng(3).standard_normal(shape, dtype=np.float32)
    return xr.Dataset(
        {
            "SKY_MODEL": (dims, model),
            "SKY_RESIDUAL": (dims, 0.01 * residual),
            "PRIMARY_BEAM_TAYLOR": (dims, power),
            "POINT_SPREAD_FUNCTION": (
                ("time", "psf_taylor_order", "polarization", "l", "m"),
                power.copy(),
            ),
            "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION": (
                ("time", "polarization", "beam_params"),
                np.broadcast_to([3.0e-5, 2.0e-5, 0.3], (1, n_polarizations, 3)),
            ),
        },
        coords={
            "time": [0.0],
            "taylor_term": [0],
            "psf_taylor_order": [0],
            "polarization": ["I", "Q", "U", "V"][:n_polarizations],
            "l": -1.0e-5 * (np.arange(n) - n // 2),
            "m": 1.0e-5 * (np.arange(n) - n // 2),
        },
        attrs={
            "reference_frequency": 1.0e9,
            "continuum_imaging": {"continuum_mode": "mfs"},
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "primary_beam_taylor": "PRIMARY_BEAM_TAYLOR",
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                    "beam_fit_params_point_spread_function": (
                        "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
                    ),
                },
                "model": {"sky": "SKY_MODEL"},
            },
        },
    )


@pytest.mark.parametrize(
    "output,limit_planes", [("primary_beam_corrected", 0.25), ("both", 1.1)]
)
def test_mfs_target_restoration_extra_peak_memory(output, limit_planes):
    """Bound the extra peak memory needed to publish the residual at the target beam."""
    import tracemalloc

    n, n_polarizations = 1024, 2
    peaks = {}
    for label, restoring_beam in (("native", None), ("target", TARGET_BEAM)):
        image = _restore_memory_image(n, n_polarizations)
        tracemalloc.start()
        try:
            restore_continuum_image(
                image,
                restoration_output=output,
                restoring_beam=restoring_beam,
                continuum_mode="mfs",
                input_checked=True,
            )
            peaks[label] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    plane_bytes = n * n * np.dtype(np.float32).itemsize
    extra_planes = (peaks["target"] - peaks["native"]) / plane_bytes
    print(f"{output}: target minus native peak = {extra_planes:+.4f} planes")
    assert extra_planes <= limit_planes


@pytest.mark.parametrize("frequency_shift", [0.0, 1.0e6])
def test_mvc_grid_accumulates_child_into_full_image_frequency_axis(
    monkeypatch, frequency_shift
):
    """MVC passes child channel indices and leaves unowned planes untouched."""
    import xradio.image.image_xds  # noqa: F401

    image_frequencies = np.array([1.0e9, 1.1e9, 1.2e9, 1.3e9])
    child_frequencies = image_frequencies[[1, 3]] + frequency_shift
    visibility_shape = (1, 1, child_frequencies.size, 1)
    ms_xds = xr.Dataset(
        {
            "VISIBILITY": (
                ("time", "baseline", "frequency", "polarization"),
                np.ones(visibility_shape, dtype=np.complex128),
            ),
            "WEIGHT_IMAGING": (
                ("time", "baseline", "frequency", "polarization"),
                np.ones(visibility_shape),
            ),
            "UVW": (
                ("time", "baseline", "uvw_label"),
                np.zeros((1, 1, 3)),
            ),
        },
        coords={"frequency": child_frequencies},
        attrs={
            "data_groups": {
                "base": {
                    "correlated_data": "VISIBILITY",
                    "weight_imaging": "WEIGHT_IMAGING",
                    "uvw": "UVW",
                }
            }
        },
    )
    image = xr.Dataset(
        coords={
            "time": [0.0],
            "frequency": image_frequencies,
            "polarization": ["I"],
            "l": np.arange(4) * 1.0e-5,
            "m": np.arange(4) * 1.0e-5,
        },
        attrs={"type": "image_dataset", "data_groups": {"residual": {}}},
    )
    observed_frequency_map = None

    def fake_grid(grid, normalization, *args, **kwargs):
        nonlocal observed_frequency_map
        observed_frequency_map = np.asarray(args[3])
        grid[:, observed_frequency_map, ...] = 1.0
        normalization[:, observed_frequency_map, ...] = 1.0

    module_name = "astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp"
    extension_module = ModuleType(module_name)
    extension_module.anti_alias_grid = fake_grid
    monkeypatch.setitem(sys.modules, module_name, extension_module)

    add_visibility_grid_single_field(
        ms_xds,
        as_gridding_kernel(np.ones(8)),
        image,
        frequency_map=get_frequency_map(image, ms_xds),
        n_frequency_planes=image.sizes["frequency"],
    )

    np.testing.assert_array_equal(observed_frequency_map, [1, 3])
    assert image.VISIBILITY.shape[1] == image_frequencies.size
    assert np.all(image.VISIBILITY_NORMALIZATION.values[:, [1, 3], ...] == 1.0)
    assert np.all(image.VISIBILITY_NORMALIZATION.values[:, [0, 2], ...] == 0.0)


@pytest.mark.parametrize("grid_dtype", [np.complex64, np.complex128])
def test_mvc_grid_preserves_frequency_boundaries_across_children(grid_dtype):
    """Allocating the first child's grids must retain the full-axis context."""
    import xradio.image.image_xds  # noqa: F401

    full_axis = 4107516045.6904545 + np.arange(8) * 533950857.6451702
    observed = 3972559200.5708504 + np.arange(16) * 8001126.285138
    shape = (1, 1, observed.size, 1)
    child = xr.Dataset(
        {
            "VISIBILITY": (
                ("time", "baseline", "frequency", "polarization"),
                np.ones(shape, dtype=np.complex128),
            ),
            "WEIGHT_IMAGING": (
                ("time", "baseline", "frequency", "polarization"),
                np.ones(shape),
            ),
            "UVW": (("time", "baseline", "uvw_label"), np.zeros((1, 1, 3))),
        },
        coords={"frequency": observed},
        attrs={
            "data_groups": {
                "base": {
                    "correlated_data": "VISIBILITY",
                    "weight_imaging": "WEIGHT_IMAGING",
                    "uvw": "UVW",
                }
            }
        },
    )
    image = xr.Dataset(
        coords={
            "time": [0.0],
            "frequency": full_axis[:1],
            "polarization": ["I"],
            "l": np.arange(16) * 1e-5,
            "m": np.arange(16) * 1e-5,
        },
        attrs={"type": "image_dataset", "data_groups": {"residual": {}}},
    )
    frequency_attrs = {
        "frequency_boundaries": calculate_frequency_boundaries(full_axis),
        "units": "Hz",
        "observer": "lsrk",
    }
    image.frequency.attrs.update(frequency_attrs)
    kernel = make_gridding_kernel({"type": "prolate_spheroidal_casa"}, 1.2)
    add_visibility_grid_single_field(
        child,
        kernel,
        image,
        complex_dtype=grid_dtype,
        frequency_map=get_frequency_map(image, child),
        n_frequency_planes=image.sizes["frequency"],
    )
    assert image.frequency.attrs == frequency_attrs
    first_grid = image.VISIBILITY.values.copy()
    first_sum = image.VISIBILITY_NORMALIZATION.values.copy()
    assert np.any(first_grid != 0)
    grid_pointer = image.VISIBILITY.values.ctypes.data
    sum_pointer = image.VISIBILITY_NORMALIZATION.values.ctypes.data
    add_visibility_grid_single_field(
        child,
        kernel,
        image,
        complex_dtype=grid_dtype,
        frequency_map=get_frequency_map(image, child),
        n_frequency_planes=image.sizes["frequency"],
    )
    assert image.frequency.attrs == frequency_attrs
    assert image.VISIBILITY.values.ctypes.data == grid_pointer
    assert image.VISIBILITY_NORMALIZATION.values.ctypes.data == sum_pointer
    np.testing.assert_allclose(
        image.VISIBILITY.values, 2 * first_grid, rtol=1e-6, atol=1e-9
    )
    np.testing.assert_allclose(
        image.VISIBILITY_NORMALIZATION.values, 2 * first_sum, rtol=1e-12
    )


def test_mfs_grid_accumulates_normalization_across_processing_children(monkeypatch):
    """Repeated MFS child grids retain every child's normalization sum."""
    import xradio.image.image_xds  # noqa: F401

    def make_child(weight):
        visibility_shape = (1, 1, 1, 1)
        return xr.Dataset(
            {
                "VISIBILITY": (
                    ("time", "baseline", "frequency", "polarization"),
                    np.ones(visibility_shape, dtype=np.complex128),
                ),
                "WEIGHT_IMAGING": (
                    ("time", "baseline", "frequency", "polarization"),
                    np.full(visibility_shape, weight, dtype=np.float64),
                ),
                "UVW": (
                    ("time", "baseline", "uvw_label"),
                    np.zeros((1, 1, 3), dtype=np.float64),
                ),
            },
            coords={"frequency": [1.0e9]},
            attrs={
                "data_groups": {
                    "base": {
                        "correlated_data": "VISIBILITY",
                        "weight_imaging": "WEIGHT_IMAGING",
                        "uvw": "UVW",
                    }
                }
            },
        )

    image = xr.Dataset(
        coords={
            "time": [0.0],
            "polarization": ["XX"],
            "l": np.arange(4) * 1.0e-5,
            "m": np.arange(4) * 1.0e-5,
        },
        attrs={"type": "image_dataset", "data_groups": {"residual": {}}},
    )

    def fake_grid(grid, normalization, *args, **kwargs):
        imaging_weight = args[6]
        weight_sum = imaging_weight.sum(axis=(0, 1, 2))[None, None, :]
        grid += weight_sum[..., None, None]
        normalization += weight_sum

    module_name = "astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp"
    extension_module = ModuleType(module_name)
    extension_module.anti_alias_grid = fake_grid
    monkeypatch.setitem(sys.modules, module_name, extension_module)

    for child_weight in (2.0, 3.0):
        add_visibility_grid_continuum_single_field(
            make_child(child_weight),
            as_gridding_kernel(np.ones(8)),
            image,
            n_taylor_terms=1,
            reference_frequency=1.0e9,
        )

    np.testing.assert_allclose(image.VISIBILITY_NORMALIZATION, 5.0)
    np.testing.assert_allclose(image.VISIBILITY, 5.0)


def _frequency_cube(values, frequency, polarization="I"):
    """Create a scalar-pixel channel cube."""
    return xr.DataArray(
        np.asarray(values, dtype=np.float64)[None, :, None, None, None],
        dims=("time", "frequency", "polarization", "l", "m"),
        coords={
            "time": [0],
            "frequency": frequency,
            "polarization": [polarization],
            "l": [0.0],
            "m": [0.0],
        },
    )


def _frequency_normalization(values, frequency):
    """Create channel normalization values."""
    return xr.DataArray(
        np.asarray(values, dtype=np.float64)[None, :, None],
        dims=("time", "frequency", "polarization"),
        coords={"time": [0], "frequency": frequency, "polarization": ["I"]},
    )


def test_mvc_channel_psf_conversion_matches_taylor_equations():
    """The channel-PSF approximation produces its expected Taylor equations."""
    frequency = np.array([0.8e9, 1.0e9, 1.2e9])
    x = np.array([-0.2, 0.0, 0.2])
    residual = np.array([2.0, 4.0, 8.0])
    psf = np.array([1.0, 2.0, 4.0])
    pb = np.array([0.5, 1.0, 1.5])
    weight = np.array([1.0, 2.0, 3.0])
    (
        residual_taylor,
        psf_taylor,
        effective_pb,
    ) = convert_mvc_cubes_to_taylor_normal_equations(
        _frequency_cube(residual, frequency),
        _frequency_cube(psf, frequency),
        _frequency_cube(pb, frequency),
        _frequency_normalization(weight, frequency),
        _frequency_normalization(weight, frequency),
        n_taylor_terms=2,
        reference_frequency=1.0e9,
        primary_beam_limit=0.2,
        mvc_model_update_approximation="channel_psf",
    )
    expected_pb = np.sum(weight * pb) / np.sum(weight)
    np.testing.assert_allclose(effective_pb.squeeze(), expected_pb)
    np.testing.assert_allclose(
        residual_taylor.squeeze(),
        [np.sum(weight * x**order * residual) / np.sum(weight) for order in range(2)],
    )
    np.testing.assert_allclose(
        psf_taylor.squeeze(),
        [
            np.sum(weight * x**order * pb * psf) / (np.sum(weight) * expected_pb)
            for order in range(3)
        ],
    )
    assert residual_taylor.attrs["mvc_model_update_approximation"] == "channel_psf"
    assert psf_taylor.attrs["mvc_model_update_approximation"] == "channel_psf"
    assert effective_pb.attrs["mvc_model_update_approximation"] == "channel_psf"


def test_mvc_local_beam_moments_apply_spatial_g_inverse_preconditioner():
    """Local beam moments return ``Abar C G^-1 u`` and common Taylor PSFs."""
    frequency = np.array([0.8e9, 1.0e9, 1.2e9])
    x = np.array([-0.2, 0.0, 0.2])
    residual = np.array([2.0, 4.0, 8.0])
    psf = np.array([1.0, 2.0, 4.0])
    primary_beam = np.array([0.5, 1.0, 1.5])
    weight = np.array([1.0, 2.0, 3.0])

    residual_taylor, psf_taylor, effective_pb = (
        convert_mvc_cubes_to_taylor_normal_equations(
            _frequency_cube(residual, frequency),
            _frequency_cube(psf, frequency),
            _frequency_cube(primary_beam, frequency),
            _frequency_normalization(weight, frequency),
            _frequency_normalization(weight, frequency),
            n_taylor_terms=2,
            reference_frequency=1.0e9,
            primary_beam_limit=0.2,
            mvc_model_update_approximation="local_beam_moments",
        )
    )

    basis = x[:, None] ** np.arange(2)
    spectral_moments = basis.T @ (weight[:, None] * basis) / np.sum(weight)
    gram = basis.T @ ((weight * primary_beam**2)[:, None] * basis)
    numerator = basis.T @ (weight * primary_beam * residual)
    expected_pb = np.sum(weight * primary_beam) / np.sum(weight)
    expected_residual = (
        expected_pb * spectral_moments @ np.linalg.solve(gram, numerator)
    )
    expected_psf = [
        np.sum(weight * x**order * psf) / np.sum(weight) for order in range(3)
    ]

    np.testing.assert_allclose(effective_pb.squeeze(), expected_pb)
    np.testing.assert_allclose(residual_taylor.squeeze(), expected_residual)
    np.testing.assert_allclose(psf_taylor.squeeze(), expected_psf)
    assert (
        residual_taylor.attrs["mvc_model_update_approximation"] == "local_beam_moments"
    )
    assert psf_taylor.attrs["mvc_model_update_approximation"] == "local_beam_moments"


def test_mvc_conversion_uses_psf_weights_for_common_response():
    """MVC PSF and effective PB follow CASA's PSF-weight normalization."""
    frequency = np.array([0.9e9, 1.1e9])
    residual_weight = np.array([1.0, 3.0])
    psf_weight = np.array([2.0, 2.0])
    psf = np.array([1.0, 4.0])
    pb = np.array([0.5, 1.5])

    _, psf_taylor, effective_pb = convert_mvc_cubes_to_taylor_normal_equations(
        _frequency_cube([2.0, 6.0], frequency),
        _frequency_cube(psf, frequency),
        _frequency_cube(pb, frequency),
        _frequency_normalization(residual_weight, frequency),
        _frequency_normalization(psf_weight, frequency),
        n_taylor_terms=1,
        reference_frequency=1.0e9,
        primary_beam_limit=0.2,
        mvc_model_update_approximation="channel_psf",
    )

    np.testing.assert_allclose(
        effective_pb.squeeze(),
        np.sum(psf_weight * pb) / np.sum(psf_weight),
    )
    np.testing.assert_allclose(
        psf_taylor.squeeze(),
        np.sum(psf_weight * pb * psf) / (np.sum(psf_weight) * effective_pb.squeeze()),
    )


def test_mvc_conversion_preserves_single_precision_image_products():
    """Float32 MVC cubes remain float32 despite float64 weight accumulation."""
    frequency = np.array([0.9e9, 1.1e9])
    cube = _frequency_cube([1.0, 2.0], frequency).astype(np.float32)
    normalization = _frequency_normalization([1.0, 1.0], frequency)

    residual, psf, primary_beam = convert_mvc_cubes_to_taylor_normal_equations(
        cube,
        cube,
        cube,
        normalization,
        normalization,
        n_taylor_terms=2,
        reference_frequency=1.0e9,
    )

    assert residual.dtype == np.dtype(np.float32)
    assert psf.dtype == np.dtype(np.float32)
    assert primary_beam.dtype == np.dtype(np.float32)


@pytest.mark.parametrize(
    "mvc_model_update_approximation", ["channel_psf", "local_beam_moments"]
)
def test_mvc_map_contributions_reduce_to_full_cube_result(
    mvc_model_update_approximation,
):
    """Summed map Taylor products reproduce the former global cube conversion."""
    frequency = np.array([0.8e9, 0.9e9, 1.1e9, 1.2e9])
    residual_cube = _frequency_cube([2.0, 3.0, 7.0, 11.0], frequency)
    psf_cube = _frequency_cube([1.0, 2.0, 4.0, 8.0], frequency)
    primary_beam_cube = _frequency_cube([0.5, 0.7, 1.1, 1.3], frequency)
    normalization = _frequency_normalization([1.0, 2.0, 3.0, 4.0], frequency)

    expected = convert_mvc_cubes_to_taylor_normal_equations(
        residual_cube,
        psf_cube,
        primary_beam_cube,
        normalization,
        normalization,
        n_taylor_terms=2,
        reference_frequency=1.0e9,
        mvc_model_update_approximation=mvc_model_update_approximation,
    )
    chunks = []
    for channel_indices in ([0, 1], [2, 3]):
        selection = {"frequency": channel_indices}
        chunks.append(
            make_mvc_taylor_normal_equation_contributions(
                residual_cube.isel(selection),
                psf_cube.isel(selection),
                primary_beam_cube.isel(selection),
                normalization.isel(selection),
                normalization.isel(selection),
                n_taylor_terms=2,
                reference_frequency=1.0e9,
                mvc_model_update_approximation=mvc_model_update_approximation,
            )
        )

    reduced = chunks[0].copy(deep=True)
    for variable_name in reduced.data_vars:
        reduced[variable_name] = reduced[variable_name] + chunks[1][variable_name]
    actual = finalize_mvc_taylor_normal_equations(reduced)

    for actual_array, expected_array in zip(actual, expected, strict=False):
        np.testing.assert_allclose(actual_array, expected_array)


def test_later_mvc_map_omits_cached_local_beam_moments():
    """Later MVC maps form the changing gradient without reallocating static moments."""
    frequency = np.array([0.8e9, 0.9e9, 1.1e9, 1.2e9])
    contributions = make_mvc_taylor_normal_equation_contributions(
        _frequency_cube([2.0, 3.0, 7.0, 11.0], frequency),
        None,
        _frequency_cube([0.5, 0.7, 1.1, 1.3], frequency),
        _frequency_normalization([1.0, 2.0, 3.0, 4.0], frequency),
        None,
        n_taylor_terms=2,
        reference_frequency=1.0e9,
        mvc_model_update_approximation="local_beam_moments",
        include_local_beam_static=False,
    )

    assert "MVC_RESIDUAL_TAYLOR_NUMERATOR" in contributions
    assert not set(MVC_LOCAL_BEAM_STATIC_VARIABLES) & set(contributions.data_vars)


def test_mvc_prediction_applies_channel_over_effective_primary_beam():
    """MVC scales a common-beam model by each channel beam."""
    frequency = np.array([0.9e9, 1.1e9])
    model = _frequency_cube([10.0, 20.0], frequency)
    channel_pb = _frequency_cube([0.5, 1.5], frequency, polarization="XX")
    effective_pb = xr.DataArray(
        np.array([[[[1.0]]]]),
        dims=("time", "polarization", "l", "m"),
        coords={"time": [0], "polarization": ["I"], "l": [0.0], "m": [0.0]},
    )
    apply_mvc_primary_beam_convention(model, channel_pb, effective_pb)
    np.testing.assert_allclose(model.squeeze(), [5.0, 30.0])


@pytest.mark.parametrize("amplitude", [1.0, 0.1])
@pytest.mark.parametrize("mask_below_limit", [True, False])
def test_mvc_primary_beam_taylor_fit_survives_chunk_reduction(
    amplitude, mask_below_limit
):
    """Reduced PB moments recover the channel beam's Taylor polynomial."""
    frequency = np.array([0.8e9, 0.9e9, 1.1e9, 1.2e9])
    x = (frequency - 1.0e9) / 1.0e9
    expected = np.array([0.8, -0.1, 0.05]) * amplitude
    primary_beam = expected[0] + expected[1] * x + expected[2] * x**2
    normalization = _frequency_normalization([1.0, 2.0, 3.0, 4.0], frequency)
    chunks = []
    for channel_indices in ([0, 1], [2, 3]):
        selection = {"frequency": channel_indices}
        chunks.append(
            make_mvc_taylor_normal_equation_contributions(
                _frequency_cube(np.ones(4), frequency).isel(selection),
                _frequency_cube(np.ones(4), frequency).isel(selection),
                _frequency_cube(primary_beam, frequency).isel(selection),
                normalization.isel(selection),
                normalization.isel(selection),
                n_taylor_terms=3,
                reference_frequency=1.0e9,
            )
        )

    reduced = chunks[0].copy(deep=True)
    for variable_name in reduced.data_vars:
        reduced[variable_name] = reduced[variable_name] + chunks[1][variable_name]

    fitted = fit_mvc_primary_beam_taylor(reduced, mask_below_limit=mask_below_limit)
    assert fitted.dims == ("time", "taylor_term", "polarization", "l", "m")
    assert (
        fitted.attrs["usage"]
        == "reconstruct_apparent_polynomial_after_common_beam_removal"
    )
    if amplitude == 0.1 and mask_below_limit:
        assert np.isnan(fitted).all()
    else:
        np.testing.assert_allclose(fitted.values.squeeze(), expected, rtol=1.0e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_fitted_mfs_beam_applies_cutoff_in_the_returned_precision(dtype):
    limit = 0.2
    gains = np.array(
        [0.19, limit, np.nextafter(dtype(limit), dtype(1)), 0.8], dtype=dtype
    )
    dims = ("time", "taylor_term", "polarization", "l", "m")
    contributions = xr.Dataset(
        {
            "MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR": (dims, gains.reshape(1, 1, 1, 1, -1)),
            "MFS_PRIMARY_BEAM_FIT_MOMENTS": (
                ("time", "psf_taylor_order", "polarization"),
                np.ones((1, 1, 1)),
            ),
        }
    )
    fitted = fit_mfs_primary_beam_taylor(contributions, primary_beam_limit=limit)
    np.testing.assert_array_equal(
        fitted.values.ravel(), [np.nan, np.nan, gains[2], gains[3]]
    )


def test_mfs_primary_beam_taylor_fit_survives_chunk_reduction():
    """Additive MFS PB projections recover one global Taylor polynomial."""
    frequency = np.array([0.8e9, 0.9e9, 1.1e9, 1.2e9])
    x = (frequency - 1.0e9) / 1.0e9
    expected = np.array([0.8, -0.1, 0.05])
    primary_beam = expected[0] + expected[1] * x + expected[2] * x**2
    chunks = []
    for channel_indices in ([0, 1], [2, 3]):
        local_x = x[channel_indices]
        local_beam = primary_beam[channel_indices]
        numerator = np.asarray(
            [np.sum(local_x**order * local_beam) for order in range(3)]
        ).reshape(1, 3, 1, 1, 1)
        moments = np.asarray([np.sum(local_x**order) for order in range(5)]).reshape(
            1, 5, 1
        )
        chunks.append(
            xr.Dataset(
                {
                    "MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR": (
                        ("time", "taylor_term", "polarization", "l", "m"),
                        numerator,
                    ),
                    "MFS_PRIMARY_BEAM_FIT_MOMENTS": (
                        ("time", "psf_taylor_order", "polarization"),
                        moments,
                    ),
                }
            )
        )

    reduced = chunks[0] + chunks[1]
    fitted = fit_mfs_primary_beam_taylor(reduced, primary_beam_limit=0.2)

    assert fitted.attrs["usage"] == "wideband_primary_beam_correction"
    np.testing.assert_allclose(fitted.values.squeeze(), expected, rtol=1.0e-12)


def test_mfs_primary_beam_taylor_fit_handles_narrow_frequency_span():
    """Distinct nearby channels remain numerically resolvable Taylor samples."""
    x = np.array([-2.0e-4, -1.0e-4, 0.0, 1.0e-4, 2.0e-4])
    expected = np.array([0.8, -0.1, 0.05])
    primary_beam = sum(
        coefficient * x**order for order, coefficient in enumerate(expected)
    )
    numerator = np.asarray(
        [np.sum(x**order * primary_beam) for order in range(3)]
    ).reshape(1, 3, 1, 1, 1)
    moments = np.asarray([np.sum(x**order) for order in range(5)]).reshape(1, 5, 1)
    contributions = xr.Dataset(
        {
            "MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR": (
                ("time", "taylor_term", "polarization", "l", "m"),
                numerator,
            ),
            "MFS_PRIMARY_BEAM_FIT_MOMENTS": (
                ("time", "psf_taylor_order", "polarization"),
                moments,
            ),
        }
    )

    fitted = fit_mfs_primary_beam_taylor(contributions, primary_beam_limit=0.2)

    np.testing.assert_allclose(fitted.values.squeeze(), expected, rtol=1.0e-6)


def test_mfs_primary_beam_taylor_fit_rejects_zero_frequency_span():
    """Scaling does not disguise a genuinely underdetermined frequency fit."""
    contributions = xr.Dataset(
        {
            "MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR": (
                ("time", "taylor_term", "polarization", "l", "m"),
                np.ones((1, 2, 1, 1, 1)),
            ),
            "MFS_PRIMARY_BEAM_FIT_MOMENTS": (
                ("time", "psf_taylor_order", "polarization"),
                np.array([1.0, 0.0, 0.0]).reshape(1, 3, 1),
            ),
        }
    )

    with pytest.raises(ValueError, match="underdetermined"):
        fit_mfs_primary_beam_taylor(contributions, primary_beam_limit=0.2)


@pytest.mark.parametrize(
    ("numerator", "moments"),
    [
        (np.ones((1, 2, 1, 1, 1)), np.array([1.0, np.inf, 1.0])),
        (np.array([np.nan, 1.0]).reshape(1, 2, 1, 1, 1), np.array([2.0, 0.0, 0.5])),
    ],
    ids=["matrix", "right_hand_side"],
)
def test_mfs_primary_beam_taylor_fit_rejects_nonfinite_scaled_system(
    numerator, moments
):
    """The local fit rejects non-finite scaled normal equations."""
    contributions = xr.Dataset(
        {
            "MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR": (
                ("time", "taylor_term", "polarization", "l", "m"),
                numerator,
            ),
            "MFS_PRIMARY_BEAM_FIT_MOMENTS": (
                ("time", "psf_taylor_order", "polarization"),
                moments.reshape(1, 3, 1),
            ),
        }
    )

    with pytest.raises(ValueError, match="non-finite scaled normal equations"):
        fit_mfs_primary_beam_taylor(contributions, primary_beam_limit=0.2)


def test_mfs_primary_beam_taylor_fit_reports_solver_failure(monkeypatch):
    """Linear-algebra failures become contextual primary-beam fit errors."""
    contributions = xr.Dataset(
        {
            "MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR": (
                ("time", "taylor_term", "polarization", "l", "m"),
                np.ones((1, 2, 1, 1, 1)),
            ),
            "MFS_PRIMARY_BEAM_FIT_MOMENTS": (
                ("time", "psf_taylor_order", "polarization"),
                np.array([2.0, 0.0, 0.5]).reshape(1, 3, 1),
            ),
        }
    )

    def fail_solve(*args, **kwargs):
        raise np.linalg.LinAlgError("synthetic solver failure")

    monkeypatch.setattr(np.linalg, "solve", fail_solve)
    with pytest.raises(ValueError, match="could not be solved"):
        fit_mfs_primary_beam_taylor(contributions, primary_beam_limit=0.2)


def test_mfs_primary_beam_taylor_fit_rejects_nonfinite_coefficients(monkeypatch):
    """The local fit rejects non-finite coefficients returned by the solver."""
    contributions = xr.Dataset(
        {
            "MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR": (
                ("time", "taylor_term", "polarization", "l", "m"),
                np.ones((1, 2, 1, 1, 1)),
            ),
            "MFS_PRIMARY_BEAM_FIT_MOMENTS": (
                ("time", "psf_taylor_order", "polarization"),
                np.array([2.0, 0.0, 0.5]).reshape(1, 3, 1),
            ),
        }
    )

    def nonfinite_solve(matrix, right_hand_side):
        return np.full_like(right_hand_side, np.inf)

    monkeypatch.setattr(np.linalg, "solve", nonfinite_solve)
    with pytest.raises(ValueError, match="produced non-finite coefficients"):
        fit_mfs_primary_beam_taylor(contributions, primary_beam_limit=0.2)


def test_mvc_prediction_masks_zero_effective_beam_without_warning():
    """Invalid PB support is zeroed without evaluating a masked division."""
    frequency = np.array([0.9e9, 1.1e9])
    model = _frequency_cube([10.0, 20.0], frequency)
    channel_pb = _frequency_cube([0.5, 1.5], frequency, polarization="XX")
    effective_pb = xr.DataArray(
        np.zeros((1, 1, 1, 1)),
        dims=("time", "polarization", "l", "m"),
        coords={"time": [0], "polarization": ["I"], "l": [0.0], "m": [0.0]},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        apply_mvc_primary_beam_convention(model, channel_pb, effective_pb)
    np.testing.assert_array_equal(model, 0.0)


@pytest.mark.parametrize(
    "channel_pb",
    [
        [1.0, 1.0, 1.0, 1.0],
        [0.61, 0.54, 0.47, 0.40],
        [0.55, 0.42, 0.31, 0.19],
    ],
    ids=["centre", "off_centre", "channel_below_pblimit"],
)
def test_mvc_residual_uses_casa_cancelled_primary_beam_moments(channel_pb):
    """MVC residuals match CASA's cancelled ``A_nu / A_nu`` expression."""
    frequency = np.array([0.85e9, 0.95e9, 1.05e9, 1.15e9])
    x = (frequency - 1.0e9) / 1.0e9
    weight = _frequency_normalization([1.0, 2.0, 3.0, 4.0], frequency)
    model_change = np.array([0.3, -0.2])
    options = dict(n_taylor_terms=2, reference_frequency=1.0e9, primary_beam_limit=0.2)

    def two_pixel_cube(centre, source):
        values = np.stack(
            [np.broadcast_to(centre, 4), np.broadcast_to(source, 4)], axis=-1
        )
        return xr.DataArray(
            values[None, :, None, :, None],
            dims=("time", "frequency", "polarization", "l", "m"),
            coords={
                "time": [0],
                "frequency": frequency,
                "polarization": ["I"],
                "l": [0.0, 1.0],
                "m": [0.0],
            },
        )

    channel_beam = two_pixel_cube(1.0, channel_pb)
    _, _, effective_beam = convert_mvc_cubes_to_taylor_normal_equations(
        two_pixel_cube(0.0, 0.0),
        two_pixel_cube(1.0, 0.0),
        channel_beam,
        weight,
        weight,
        mvc_model_update_approximation="channel_psf",
        **options,
    )
    prediction = two_pixel_cube(0.0, model_change[0] + model_change[1] * x)
    apply_mvc_primary_beam_convention(prediction, channel_beam, effective_beam)
    residual, _, _ = finalize_mvc_taylor_normal_equations(
        make_mvc_taylor_normal_equation_contributions(
            -prediction,
            None,
            channel_beam,
            weight,
            None,
            mvc_model_update_approximation="channel_psf",
            **options,
        ),
        effective_primary_beam=effective_beam,
    )

    valid = np.asarray(channel_pb) > options["primary_beam_limit"]
    predicted_source = prediction.isel(l=1, m=0).squeeze().values
    expected = np.asarray(
        [
            -np.sum(weight.squeeze().values * x**order * predicted_source * valid)
            / np.sum(weight.squeeze().values)
            for order in range(2)
        ]
    )
    np.testing.assert_allclose(residual.isel(l=1, m=0).squeeze(), expected)


@pytest.mark.parametrize(
    "channel_pb",
    [[0.9, 0.7, 0.5, 1.0e-6], [0.9, 1.0e-6]],
    ids=["three_channels_above_pblimit", "one_channel_above_pblimit"],
)
def test_mvc_channel_near_beam_null_adds_bounded_residual(channel_pb):
    """A channel near a null of its beam does not amplify its residual.

    CASA masks a channel beam below ``primary_beam_limit`` before its residual
    correction. The later multiplication by that beam cancels the correction
    for valid channels, so a near-null channel neither contributes nor causes
    noise amplification.
    """
    nchan = len(channel_pb)
    frequency = np.linspace(0.85e9, 1.15e9, nchan)
    weight = _frequency_normalization(np.ones(nchan), frequency)
    for channel in range(nchan):
        residual, _, effective_beam = convert_mvc_cubes_to_taylor_normal_equations(
            _frequency_cube(np.eye(nchan)[channel], frequency),
            _frequency_cube(np.ones(nchan), frequency),
            _frequency_cube(channel_pb, frequency),
            weight,
            weight,
            n_taylor_terms=2,
            reference_frequency=1.0e9,
            primary_beam_limit=0.2,
        )
        assert float(effective_beam.squeeze()) > 0.2
        assert np.all(np.isfinite(residual.values))
        assert np.max(np.abs(residual.values)) < 1.0


def _mvc_image_point_sources(
    sources, threshold, mvc_model_update_approximation="channel_psf"
):
    """Image point sources with the MVC Taylor products and native MT-MFS.

    Channel residuals are formed in the image domain, without noise or
    gridding error, as ``B_nu (*) (A_nu * I_nu - A_nu * M_nu / Abar)``.  The
    power beam ``A_nu`` is a Gaussian of 40 pixels FWHM and the PSF ``B_nu``
    a Gaussian of 1.5 pixels sigma at the reference frequency, both
    narrowing as ``1 / nu``; 8 channels cover +-12.5 %.  Each model update
    cleans to ``max(0.05 * peak, threshold)``, the controller's per-cycle
    threshold for a PSF without sidelobes, and imaging stops when the
    refreshed Taylor-zero peak in the beam support is below ``threshold``.
    Returns the Taylor model, effective beam, and final Taylor-zero residual
    peak.
    """
    from astroviper.processing_functions.imaging.model_update.deconvolvers import mtmfs

    size, centre, n_taylor_terms = 64, 32, 2
    x = (np.arange(8) - 3.5) / 32.0
    frequency = 1.0e11 * (1.0 + x)
    offsets = np.arange(size) - centre
    radius = np.hypot(*np.meshgrid(offsets, offsets, indexing="ij"))
    channel_beam = np.exp(
        -4.0 * np.log(2.0) * (radius * (1.0 + x)[:, None, None] / 40.0) ** 2
    )
    # Channel PSFs on a doubled grid, for convolutions without wrap-around.
    doubled = np.arange(2 * size) - size
    doubled_radius = np.hypot(*np.meshgrid(doubled, doubled, indexing="ij"))
    sigma = 1.5 / (1.0 + x)[:, None, None]
    doubled_psf = np.exp(-0.5 * (doubled_radius / sigma) ** 2)
    psf_ft = np.fft.rfft2(np.fft.ifftshift(doubled_psf, axes=(1, 2)))
    window = slice(size - centre, 2 * size - centre)
    psf = doubled_psf[:, window, window]

    sky = np.zeros((8, size, size))
    for pixel, spectrum in sources:
        sky[(slice(None), *pixel)] += channel_beam[(slice(None), *pixel)] * spectrum

    coords = {
        "time": [0.0],
        "frequency": frequency,
        "polarization": ["I"],
        "l": offsets * 1.0e-5,
        "m": offsets * 1.0e-5,
    }

    def cube(values):
        return xr.DataArray(
            values[None, :, None],
            dims=("time", "frequency", "polarization", "l", "m"),
            coords=coords,
        )

    weight = xr.DataArray(
        np.ones((1, 8, 1)),
        dims=("time", "frequency", "polarization"),
        coords={name: coords[name] for name in ("time", "frequency", "polarization")},
    )
    basis = x[:, None] ** np.arange(n_taylor_terms)
    model = np.zeros((n_taylor_terms, size, size))
    effective_beam = None
    for _ in range(20):
        apparent = sky.copy()
        if effective_beam is not None:
            prediction = cube(np.einsum("ct,tij->cij", basis, model))
            apply_mvc_primary_beam_convention(
                prediction, cube(channel_beam), effective_beam
            )
            apparent -= prediction.values[0, :, 0]
        padded = np.zeros((8, 2 * size, 2 * size))
        padded[:, :size, :size] = apparent
        residual_cube = np.fft.irfft2(np.fft.rfft2(padded) * psf_ft)[:, :size, :size]
        first = effective_beam is None
        residual, psf_taylor, beam = finalize_mvc_taylor_normal_equations(
            make_mvc_taylor_normal_equation_contributions(
                cube(residual_cube),
                cube(psf) if first else None,
                cube(channel_beam),
                weight,
                weight if first else None,
                n_taylor_terms=n_taylor_terms,
                reference_frequency=1.0e11,
                primary_beam_limit=0.2,
                mvc_model_update_approximation=mvc_model_update_approximation,
            ),
            effective_primary_beam=effective_beam,
        )
        if first:
            effective_beam = beam
            support = (beam.values[0, 0] > 0.2).astype(np.float64)
            hessian_planes = np.ascontiguousarray(
                psf_taylor.transpose(
                    "time", "psf_taylor_order", "polarization", "l", "m"
                ).values[0, :, 0],
                dtype=np.float64,
            )
        residual = np.ascontiguousarray(
            residual.transpose("time", "taylor_term", "polarization", "l", "m").values[
                0, :, 0
            ],
            dtype=np.float64,
        )
        peak = float(np.max(np.abs(residual[0]) * support))
        if peak < threshold:
            return model, effective_beam.values[0, 0], peak
        increment = np.zeros_like(residual)
        mtmfs.clean(
            residual,
            hessian_planes,
            increment,
            mask=support,
            max_iter_per_cycle_updated=50000,
            gain=0.1,
            threshold_per_cycle=max(0.05 * peak, threshold),
        )
        model += increment
    pytest.fail("MVC imaging did not reach the threshold in 20 imaging cycles.")


@pytest.mark.parametrize(
    ("off_centre_index", "expected_casa_index"),
    [(0.0, -0.27), (-0.7, -1.00)],
)
def test_mvc_characterizes_casa_off_axis_spectral_index_approximation(
    off_centre_index, expected_casa_index
):
    """The exact CASA equations retain CASA's known off-axis index bias.

    One source sits at the pointing centre and one where the beam is 0.5 at
    the reference frequency. Imaging stops at 5 mJy, 2 % of the apparent flux
    of the off-centre source. CASA's common-beam approximation uses the
    pointing-centre Hessian away from the centre; in this controlled setup the
    off-centre ``tt1 / tt0`` therefore reaches about -0.27 for a flat source
    and -1.00 for a source with index -0.7. This test deliberately records
    that approximation while separately checking the on-axis source.
    """
    x = (np.arange(8) - 3.5) / 32.0
    sources = {
        "centre": ((32, 32), 1.0 * (1.0 + x) ** -0.7),
        "off_centre": ((52, 32), 0.5 * (1.0 + x) ** off_centre_index),
    }
    model, effective_beam, final_peak = _mvc_image_point_sources(
        sources.values(), 5.0e-3, mvc_model_update_approximation="channel_psf"
    )
    assert final_peak < 5.0e-3

    basis = x[:, None] ** np.arange(2)
    centre_pixel, centre_spectrum = sources["centre"]
    centre_expected = np.linalg.lstsq(basis, centre_spectrum, rcond=None)[0]
    row, column = centre_pixel
    centre_tt0, centre_tt1 = model[:, row - 2 : row + 3, column - 2 : column + 3].sum(
        axis=(1, 2)
    )
    np.testing.assert_allclose(
        centre_tt0,
        effective_beam[row, column] * centre_expected[0],
        rtol=0.03,
    )
    np.testing.assert_allclose(
        centre_tt1 / centre_tt0,
        centre_expected[1] / centre_expected[0],
        atol=0.01,
    )

    (row, column), off_centre_spectrum = sources["off_centre"]
    off_centre_expected = np.linalg.lstsq(basis, off_centre_spectrum, rcond=None)[0]
    off_centre_tt0, off_centre_tt1 = model[
        :, row - 2 : row + 3, column - 2 : column + 3
    ].sum(axis=(1, 2))
    np.testing.assert_allclose(
        off_centre_tt0,
        effective_beam[row, column] * off_centre_expected[0],
        rtol=0.03,
    )
    np.testing.assert_allclose(
        off_centre_tt1 / off_centre_tt0,
        expected_casa_index,
        atol=0.02,
    )


@pytest.mark.parametrize("off_centre_index", [0.0, -0.7])
def test_mvc_local_beam_moments_recovers_off_axis_spectral_index_after_stopping(
    off_centre_index,
):
    """The local-beam approximation preserves an off-axis compact spectrum.

    Imaging uses the same 5 mJy Taylor-zero stopping threshold as the CASA
    characterization above. The refreshed Taylor-zero residual must satisfy
    that threshold without leaving a significantly biased Taylor-one model.
    """
    x = (np.arange(8) - 3.5) / 32.0
    sources = {
        "centre": ((32, 32), 1.0 * (1.0 + x) ** -0.7),
        "off_centre": ((52, 32), 0.5 * (1.0 + x) ** off_centre_index),
    }
    threshold = 5.0e-3
    model, effective_beam, final_peak = _mvc_image_point_sources(
        sources.values(),
        threshold,
        mvc_model_update_approximation="local_beam_moments",
    )

    assert final_peak < threshold
    (row, column), off_centre_spectrum = sources["off_centre"]
    expected = np.linalg.lstsq(
        x[:, None] ** np.arange(2), off_centre_spectrum, rcond=None
    )[0]
    recovered = model[:, row - 2 : row + 3, column - 2 : column + 3].sum(axis=(1, 2))
    np.testing.assert_allclose(
        recovered[0],
        effective_beam[row, column] * expected[0],
        rtol=0.03,
    )
    np.testing.assert_allclose(
        recovered[1] / recovered[0], expected[1] / expected[0], atol=0.02
    )


@pytest.mark.parametrize("make_primary_beam_taylor", [False, True])
def test_mfs_primary_beam_is_evaluated_at_reference_frequency(
    make_primary_beam_taylor,
):
    """MFS always emits its reference PB and makes fit inputs only on request."""
    image = xr.Dataset(
        coords={
            "time": [0],
            "frequency": [1.0e9, 2.0e9],
            "polarization": ["XX"],
            "l": np.arange(8) * 2e-4,
            "m": np.arange(8) * 2e-4,
        },
        attrs={"data_groups": {"residual": {}}},
    )
    convert_primary_beam_to_reference_frequency(
        image,
        primary_beam_params={"telescope": "alma"},
        reference_frequency=1.5e9,
        n_taylor_terms=2,
        float_dtype=np.float64,
        image_data_group_in_name="residual",
        make_primary_beam_taylor=make_primary_beam_taylor,
        channel_imaging_weight_sums=xr.DataArray(
            np.ones((2, 1)),
            dims=("frequency", "polarization"),
            coords={
                "frequency": image.frequency,
                "polarization": image.polarization,
            },
        )
        if make_primary_beam_taylor
        else None,
    )
    assert "PRIMARY_BEAM_REFERENCE" in image
    assert ("MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR" in image) is (make_primary_beam_taylor)
    assert ("MFS_PRIMARY_BEAM_FIT_MOMENTS" in image) is make_primary_beam_taylor
    assert "PRIMARY_BEAM" not in image
    assert image["PRIMARY_BEAM_REFERENCE"].attrs["reference_frequency"] == 1.5e9
    if make_primary_beam_taylor:
        assert image.MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR.shape == (1, 2, 1, 8, 8)
        assert image.MFS_PRIMARY_BEAM_FIT_MOMENTS.shape == (1, 3, 1)


def test_mfs_channel_imaging_weight_sums_accumulate_children_and_nan_flags():
    """MFS spectral weights sum the gridded samples across children and channels."""

    def child(frequency, weight):
        return xr.Dataset(
            {
                "WEIGHT_IMAGING": (
                    ("time", "baseline_id", "frequency", "polarization"),
                    np.asarray(weight, dtype=np.float64),
                )
            },
            coords={
                "frequency": frequency,
                "polarization": ["XX", "YY"],
            },
            attrs={"data_groups": {"base": {"weight_imaging": "WEIGHT_IMAGING"}}},
        )

    processing_set = {
        "first": child(
            [90.0, 110.0],
            [[[[1.0, 2.0], [3.0, np.nan]], [[4.0, 5.0], [6.0, 7.0]]]],
        ),
        "second": child(
            [90.0, 110.0],
            [[[[8.0, 9.0], [10.0, 11.0]]]],
        ),
    }
    image = xr.Dataset(
        coords={
            "frequency": [90.0, 110.0],
            "polarization": ["XX", "YY"],
        }
    )

    actual = mfs_channel_imaging_weight_sums(processing_set, image, "base")

    np.testing.assert_array_equal(actual, [[13.0, 16.0], [19.0, 18.0]])
    assert actual.attrs["description"].startswith("Post-flagging")


def test_mfs_primary_beam_taylor_inputs_reuse_channel_imaging_weights(monkeypatch):
    """PB fit moments and right-hand sides use the apparent-sky weights s_nu."""
    import astroviper.processing_functions.antenna_beams.symmetric_beams as continuum_beam

    frequency = np.asarray([0.8e9, 1.0e9, 1.2e9])
    polarization = ["XX", "YY"]
    channel_beam = np.asarray([0.75, 1.0, 0.85])

    def iter_beam_planes(model, l_axis, m_axis, frequencies, **kwargs):
        for value in frequencies:
            index = np.flatnonzero(frequency == value)[0]
            yield channel_beam[index].reshape(1, 1)

    monkeypatch.setattr(continuum_beam, "iter_symmetric_beam_planes", iter_beam_planes)
    image = xr.Dataset(
        coords={
            "time": [0],
            "frequency": frequency,
            "polarization": polarization,
            "l": [0.0],
            "m": [0.0],
        },
        attrs={"data_groups": {"residual": {}}},
    )
    spectral_weights = xr.DataArray(
        [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]],
        dims=("frequency", "polarization"),
        coords={"frequency": frequency, "polarization": polarization},
    )

    convert_primary_beam_to_reference_frequency(
        image,
        primary_beam_params={"telescope": "alma"},
        reference_frequency=1.0e9,
        n_taylor_terms=2,
        float_dtype=np.float64,
        channel_imaging_weight_sums=spectral_weights,
    )

    x = (frequency - 1.0e9) / 1.0e9
    expected_numerator = np.stack(
        [
            np.sum(
                spectral_weights.values * channel_beam[:, None] * x[:, None] ** order,
                axis=0,
            )
            for order in range(2)
        ]
    )
    expected_moments = np.stack(
        [
            np.sum(spectral_weights.values * x[:, None] ** order, axis=0)
            for order in range(3)
        ]
    )
    np.testing.assert_allclose(
        image.MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR.values.squeeze((0, 3, 4)),
        expected_numerator,
    )
    np.testing.assert_allclose(
        image.MFS_PRIMARY_BEAM_FIT_MOMENTS.values.squeeze(0), expected_moments
    )
    expected_coefficients = np.stack(
        [
            np.linalg.solve(
                np.asarray(
                    [
                        [expected_moments[row + column, pol] for column in range(2)]
                        for row in range(2)
                    ]
                ),
                expected_numerator[:, pol],
            )
            for pol in range(2)
        ],
        axis=1,
    )
    fitted = fit_mfs_primary_beam_taylor(image, primary_beam_limit=0.2)
    np.testing.assert_allclose(fitted.values.squeeze((0, 3, 4)), expected_coefficients)
    assert (
        image.MFS_PRIMARY_BEAM_FIT_MOMENTS.attrs["spectral_weighting"]
        == "post_flagging_imaging_weight_sum"
    )


def _taylor_model(value=1.0):
    """Create a canonical two-term Stokes model."""
    return xr.Dataset(
        {
            "SKY_MODEL": (
                ("time", "taylor_term", "polarization", "l", "m"),
                np.full((1, 2, 1, 2, 2), value),
            )
        },
        coords={
            "time": [0],
            "taylor_term": [0, 1],
            "polarization": ["I"],
            "l": [0.0, 1.0],
            "m": [0.0, 1.0],
        },
        attrs={"data_groups": {"model": {"sky": "SKY_MODEL"}}},
    )


@pytest.mark.parametrize(
    "gridding_kernel_params",
    [
        None,
        {
            "type": "exponential_semicircle",
            "support": 9,
            "oversampling": 100,
            "interpolation": "nearest",
        },
    ],
)
def test_prepare_mfs_model_transforms_and_fourier_converts_all_terms(
    monkeypatch, gridding_kernel_params
):
    """MFS prediction preparation validates and registers its Taylor UV model,
    and corrects the model by the kernel of gridding_kernel_params."""
    model = _taylor_model(0.0)
    model.SKY_MODEL.loc[{"taylor_term": 0}] = 2.0
    model.SKY_MODEL.loc[{"taylor_term": 1}] = 3.0
    monkeypatch.setattr(
        "astroviper.processing_functions.image_analysis.transform_polarization_basis."
        "transform_polarization_basis",
        lambda dataset, **kwargs: dataset.copy(deep=False),
    )

    fft_options = {}

    def fake_fft(dataset, **kwargs):
        fft_options.update(kwargs)
        dataset["VISIBILITY_MODEL"] = dataset.SKY_MODEL.astype(np.complex64)
        dataset.attrs["data_groups"][kwargs["image_data_group_out_name"]] = {
            "visibility": "VISIBILITY_MODEL"
        }
        return dataset

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.normalization.normalize_image."
        "fft_norm_img_xds",
        fake_fft,
    )
    result = prepare_model_uv_continuum_single_field(
        model,
        {"n_taylor_terms": 2, "fft_padding": 1.2},
        instrument_polarization_basis="linear",
        image_data_group_in_name="model",
        image_data_group_out_name="model_uv",
        gridding_kernel_params=gridding_kernel_params,
    )
    assert np.shares_memory(
        fft_options["gcf_xds"]["ANTI_ALIAS"].values,
        make_gridding_kernel(gridding_kernel_params, 1.2)["ANTI_ALIAS"].values,
    )
    assert result.VISIBILITY_MODEL.sizes["taylor_term"] == 2
    assert result.VISIBILITY_MODEL.attrs["n_taylor_terms"] == 2
    assert fft_options["image_data_variables_keep"] == []
    assert fft_options["image_data_group_in_name"] == "model"
    assert fft_options["image_data_group_out_name"] == "model_uv"
    np.testing.assert_array_equal(
        result.VISIBILITY_MODEL.isel(taylor_term=0), 2.0 + 0.0j
    )
    np.testing.assert_array_equal(
        result.VISIBILITY_MODEL.isel(taylor_term=1), 3.0 + 0.0j
    )


@pytest.mark.parametrize(
    "gridding_kernel_params",
    [
        None,
        {
            "type": "least_misfit",
            "support": 7,
            "oversampling": 20,
            "interpolation": "nearest",
        },
    ],
)
def test_prepare_mvc_model_evaluates_taylor_terms_and_channel_beams(
    monkeypatch, gridding_kernel_params
):
    """MVC preparation is repeatable, does not rewrite the caller's group and
    corrects the model by the kernel of gridding_kernel_params."""
    model = _taylor_model(0.0)
    model.SKY_MODEL.loc[{"taylor_term": 0}] = 2.0
    model.SKY_MODEL.loc[{"taylor_term": 1}] = 3.0
    model["PRIMARY_BEAM"] = xr.DataArray(
        np.ones((1, 1, 1, 2, 2)),
        dims=("time", "frequency", "polarization", "l", "m"),
    )
    channel_pb = xr.Dataset(
        {
            "PRIMARY_BEAM": xr.DataArray(
                np.ones((1, 2, 1, 2, 2)),
                dims=("time", "frequency", "polarization", "l", "m"),
            )
        },
        coords={
            "time": [0],
            "frequency": [0.9e9, 1.1e9],
            "polarization": ["I"],
            "l": [0.0, 1.0],
            "m": [0.0, 1.0],
        },
        attrs={"primary_beam_name": "PRIMARY_BEAM"},
    )
    monkeypatch.setattr(
        "astroviper.processing_functions.image_analysis.transform_polarization_basis."
        "transform_polarization_basis",
        lambda dataset, **kwargs: None,
    )
    fft_options = {}

    def fake_fft(dataset, **kwargs):
        fft_options.update(kwargs)
        return dataset

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.normalization.normalize_image."
        "fft_norm_img_xds",
        fake_fft,
    )
    image_params = {
        "n_taylor_terms": 2,
        "reference_frequency": 1.0e9,
        "fft_padding": 1.2,
    }
    result = prepare_model_uv_mvc_single_field(
        model,
        channel_pb,
        [0.9e9, 1.1e9],
        image_params,
        image_data_group_in_name="model",
        image_data_group_out_name="model_uv",
        gridding_kernel_params=gridding_kernel_params,
    )
    assert np.shares_memory(
        fft_options["gcf_xds"]["ANTI_ALIAS"].values,
        make_gridding_kernel(gridding_kernel_params, 1.2)["ANTI_ALIAS"].values,
    )
    repeated = prepare_model_uv_mvc_single_field(
        model,
        channel_pb,
        [0.9e9, 1.1e9],
        image_params,
        image_data_group_in_name="model",
        image_data_group_out_name="model_uv",
        gridding_kernel_params=gridding_kernel_params,
    )
    assert model.attrs["data_groups"]["model"] == {"sky": "SKY_MODEL"}
    assert result.attrs["data_groups"] is not model.attrs["data_groups"]
    assert result.attrs["data_groups"]["model_uv"]["sky"] == "SKY_MODEL_MVC"
    assert fft_options["image_data_group_in_name"] == "model_uv"
    assert fft_options["image_data_group_out_name"] == "model_uv"
    assert result.SKY_MODEL_MVC.dims == (
        "time",
        "frequency",
        "polarization",
        "l",
        "m",
    )
    np.testing.assert_allclose(
        result.SKY_MODEL_MVC.isel(time=0, polarization=0, l=0, m=0),
        [1.7, 2.3],
    )
    xr.testing.assert_identical(repeated.SKY_MODEL_MVC, result.SKY_MODEL_MVC)


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_residual_update_wraps_setup_cycle_and_local_mvc_ifft(
    monkeypatch, continuum_mode
):
    """The processing entry point runs setup once and MVC image conversion locally."""
    import pandas as pd
    import xradio.image.image_xds  # noqa: F401

    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    image = xr.Dataset(
        {
            "PRIMARY_BEAM": xr.DataArray([1.0], dims=("frequency",)),
            "VISIBILITY_NORMALIZATION": xr.DataArray([1.0], dims=("frequency",)),
            "UV_SAMPLING_NORMALIZATION": xr.DataArray([1.0], dims=("frequency",)),
        },
        coords={"frequency": [1.0e9]},
        attrs={
            "type": "image_dataset",
            "data_groups": {
                "residual": {
                    "primary_beam": "PRIMARY_BEAM",
                    "visibility_normalization": "VISIBILITY_NORMALIZATION",
                    "uv_sampling_normalization": "UV_SAMPLING_NORMALIZATION",
                }
            },
        },
    )
    kernel_params = {
        "type": "prolate_spheroidal",
        "support": 9,
        "oversampling": 300,
        "interpolation": "nearest",
    }
    received = {"setup": [], "cycle": [], "ifft": []}

    def fake_setup(*args, **kwargs):
        received["setup"].append(kwargs["gridding_kernel_params"])
        return pd.DataFrame({"T_setup": [1.0]})

    def fake_cycle(*args, **kwargs):
        received["cycle"].append(kwargs["gridding_kernel_params"])
        return pd.DataFrame({"T_grid": [1.0]})

    imager = next(
        imager
        for imager in IMAGERS.values()
        if imager.imaging_kind == "continuum"
        and imager.continuum_mode == continuum_mode
    )

    class StageSpy(imager):
        imaging_setup = staticmethod(fake_setup)
        residual_update = staticmethod(fake_cycle)

    monkeypatch.setitem(IMAGERS, imager.name, StageSpy)

    def fake_ifft(dataset, image_data_group_out_modified, **kwargs):
        received["ifft"].append(kwargs["gcf_xds"])
        ((role, name),) = image_data_group_out_modified.items()
        dataset[name] = xr.DataArray([0.0], dims=("frequency",))
        dataset.attrs["data_groups"]["residual"][role] = name

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.normalization.normalize_image."
        "ifft_norm_img_xds",
        fake_ifft,
    )
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.imager_continuum_mvc_single_field."
        "make_mvc_taylor_normal_equation_contributions",
        lambda *args, **kwargs: xr.Dataset(
            {
                "MVC_RESIDUAL_TAYLOR_NUMERATOR": xr.DataArray([0.0], dims=("x",)),
                "MVC_RESIDUAL_WEIGHT_SUM": xr.DataArray([1.0], dims=("x",)),
            }
        ),
    )
    timing = residual_update_continuum_single_field(
        {},
        image,
        {"n_taylor_terms": 2, "reference_frequency": 1.0e9, "fft_padding": 1.2},
        {},
        imager=imager_name(CONTINUUM_SINGLE_FIELD, continuum_mode),
        is_first_cycle=True,
        gridding_kernel_params=kernel_params,
    )
    assert timing.iloc[0].n_taylor_terms == 2
    assert received["setup"] == received["cycle"] == [kernel_params]
    kernel = make_gridding_kernel(kernel_params, 1.2)
    assert [
        np.shares_memory(gcf_xds["ANTI_ALIAS"].values, kernel["ANTI_ALIAS"].values)
        for gcf_xds in received["ifft"]
    ] == ([True, True] if continuum_mode == "mvc" else [])
    if continuum_mode == "mvc":
        assert "SKY_RESIDUAL_MVC_CUBE" in image
        assert "POINT_SPREAD_FUNCTION_MVC_CUBE" in image
        np.testing.assert_array_equal(image["MVC_RESIDUAL_TAYLOR_NUMERATOR"], [0.0])
        np.testing.assert_array_equal(image["MVC_RESIDUAL_WEIGHT_SUM"], [1.0])


@pytest.mark.parametrize("continuum_mode,degrid_time", [("mfs", 0.3), ("mvc", 0.5)])
@pytest.mark.parametrize("visibility_memory_mode", ["recompute", "in_memory"])
def test_residual_cycle_times_prediction_stages_once(
    monkeypatch, continuum_mode, degrid_time, visibility_memory_mode
):
    """Prediction, residual formation, and gridding have independent timers."""
    import time

    import pandas as pd

    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    image = xr.Dataset(
        coords={"frequency": [1.0e9]},
        attrs={"data_groups": {"residual": {}}},
    )
    image_params = {
        "n_taylor_terms": 2,
        "reference_frequency": 1.0e9,
        "fft_padding": 1.2,
    }

    kernel_params = {"type": "prolate_spheroidal_casa"}
    prediction_calls = []

    def fake_predict(*args, **kwargs):
        assert kwargs["input_checked"] is True
        prediction_calls.append(kwargs)

    def fake_prepare_model(*args, **kwargs):
        assert kwargs["input_checked"] is True
        assert kwargs["gridding_kernel_params"] is kernel_params
        return xr.Dataset()

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.residual_update.make_visibility_model."
        "make_visibility_model_continuum_single_field",
        fake_predict,
    )
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.imager_continuum_mvc_single_field."
        "prepare_model_uv_mvc_single_field",
        fake_prepare_model,
    )
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.residual_update.make_visibility_model."
        "make_visibility_model_single_field",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities."
        "calculate_residual_visibilities",
        lambda *args, **kwargs: None,
    )

    for function in (
        "make_undeconvolved_image_continuum_single_field",
        "make_undeconvolved_image_single_field",
    ):
        monkeypatch.setattr(
            "astroviper.processing_functions.imaging.residual_update."
            f"make_undeconvolved_image.{function}",
            lambda *args, **kwargs: pd.DataFrame(),
        )
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.residual_update.make_residual_visibility_grid."
        "form_residual_grid_from_cache",
        lambda observed, current, **kwargs: current,
    )

    times = [0.0, 0.1, 1.0, 1.0 + degrid_time]
    if visibility_memory_mode == "recompute":
        times.extend([2.0, 2.7])
    times.extend([3.0, 3.4])
    clock = iter(times)
    monkeypatch.setattr(time, "time", lambda: next(clock))

    imager = next(
        imager
        for imager in IMAGERS.values()
        if imager.imaging_kind == "continuum"
        and imager.continuum_mode == continuum_mode
    )
    timing = imager.residual_update(
        {},
        image,
        xr.Dataset(),
        image_params,
        is_first_cycle=False,
        model_xds=xr.Dataset(),
        primary_beam_xds=xr.Dataset(),
        visibility_memory_mode=visibility_memory_mode,
        gridding_kernel_params=kernel_params,
        observed_visibility_grid_xds=(
            xr.Dataset() if continuum_mode == "mvc" else None
        ),
    )

    assert timing.T_degrid.iloc[0] == pytest.approx(degrid_time)
    assert timing.T_residual_vis.iloc[0] == pytest.approx(
        0.7 if visibility_memory_mode == "recompute" else 0.0
    )
    assert timing.T_grid.iloc[0] == pytest.approx(0.4)

    assert len(prediction_calls) == (1 if continuum_mode == "mfs" else 0)
    assert kernel_params == {"type": "prolate_spheroidal_casa"}


def test_shared_degridder_registers_output_and_calls_cpp_kernel(monkeypatch):
    """The shared primitive validates mappings and invokes the numerical kernel."""
    import xradio.image.image_xds  # noqa: F401

    ms = xr.Dataset(
        {
            "VISIBILITY": (
                ("time", "baseline_id", "frequency", "polarization"),
                np.zeros((1, 1, 2, 1), dtype=np.complex128),
            ),
            "UVW": (("time", "baseline_id", "uvw_label"), np.zeros((1, 1, 3))),
        },
        coords={"frequency": [1.0e9, 1.1e9]},
        attrs={
            "data_groups": {"base": {"correlated_data": "VISIBILITY", "uvw": "UVW"}}
        },
    )
    geometry = xr.Dataset(
        coords={"l": [0.0, 1.0], "m": [0.0, 1.0]}, attrs={"type": "image_dataset"}
    )
    called = {}

    def fake_kernel(grid, vis, *args, **kwargs):
        called["shape"] = grid.shape
        vis[...] = 3.0

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp."
        "anti_alias_degrid",
        fake_kernel,
    )
    degrid_visibility_grid_single_field(
        ms,
        as_gridding_kernel(
            np.ones(400)  # support-7 half kernel table, oversampling 100
        ),
        geometry,
        np.ones((1, 2, 1, 2, 2), dtype=np.complex64),
        time_map=[0],
        frequency_map=[0, 1],
        polarization_map=[0],
        fft_padding=1.0,
    )
    assert called["shape"] == (1, 2, 1, 2, 2)
    np.testing.assert_allclose(ms.VISIBILITY_MODEL, 3.0)


def test_shared_degridder_allocates_model_from_weights_without_observed_data(
    monkeypatch,
):
    """Cached-grid MFS prediction does not require loading visibility values."""
    import xradio.image.image_xds  # noqa: F401

    visibility_dims = ("time", "baseline_id", "frequency", "polarization")
    ms = xr.Dataset(
        {
            "WEIGHT_IMAGING": (visibility_dims, np.ones((1, 1, 2, 1))),
            "UVW": (("time", "baseline_id", "uvw_label"), np.zeros((1, 1, 3))),
        },
        coords={"frequency": [1.0e9, 1.1e9]},
        attrs={
            "data_groups": {
                "base": {
                    "correlated_data": "VISIBILITY",
                    "uvw": "UVW",
                    "weight_imaging": "WEIGHT_IMAGING",
                }
            }
        },
    )
    geometry = xr.Dataset(
        coords={"l": [0.0, 1.0], "m": [0.0, 1.0]},
        attrs={"type": "image_dataset"},
    )

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp."
        "anti_alias_degrid",
        lambda grid, vis, *args, **kwargs: vis.fill(2.0),
    )

    degrid_visibility_grid_single_field(
        ms,
        as_gridding_kernel(
            np.ones(400)  # support-7 half kernel table, oversampling 100
        ),
        geometry,
        np.ones((1, 2, 1, 2, 2), dtype=np.complex64),
        time_map=[0],
        frequency_map=[0, 1],
        polarization_map=[0],
        fft_padding=1.0,
    )

    assert "VISIBILITY" not in ms
    assert ms.VISIBILITY_MODEL.dims == visibility_dims
    np.testing.assert_array_equal(ms.VISIBILITY_MODEL, 2.0)


@pytest.mark.parametrize("with_mask", [False, True])
def test_continuum_statistics_use_only_taylor_zero_and_preserve_input(with_mask):
    from astroviper.processing_functions.imaging.model_update.continuum_residual_statistics import (
        build_continuum_residual_imaging_dict,
    )
    from astroviper.processing_functions.imaging.utils import (
        get_per_cycle_limits,
        make_cycle_control_state,
    )

    residual = np.full((2, 3, 2, 3, 4), 1000.0)
    peaks = np.array([[2.0, 3.0], [4.0, 5.0]])
    residual[:, 0] = peaks[..., None, None]
    roles = {"sky": "RESIDUAL", "max_sidelobe_point_spread_function": "SIDELOBE"}
    image = xr.Dataset(
        {
            "RESIDUAL": (("time", "taylor_term", "polarization", "l", "m"), residual),
            # Deliberately reversed axes: expansion must use dimension names.
            "SIDELOBE": (("polarization", "time"), np.full((2, 2), 0.2)),
        },
        attrs={"data_groups": {"residual": roles}},
    )
    if with_mask:
        mask = np.ones((3, 4), dtype=bool)
        mask[0] = False
        image["MASK"] = (("l", "m"), mask)
        roles["mask"] = "MASK"
    original = image.copy(deep=True)
    params = {"gain": 0.1}
    stats = build_continuum_residual_imaging_dict(image, "residual", params)
    assert len(stats) == 4
    for key, values in stats.items():
        assert key.chan == 0
        assert values["peakres"] == [peaks[key.time, key.pol]]
        assert values["masksum"] == [8 if with_mask else 12]
        assert values["max_psf_sidelobe"] == 0.2
    controller = make_cycle_control_state(max_iter=10, max_iter_per_cycle=3)
    limits, thresholds = get_per_cycle_limits(controller, stats)
    assert limits.shape == (2, 1, 2)
    np.testing.assert_array_equal(limits, 3)
    np.testing.assert_allclose(thresholds[:, 0], 0.2 * peaks)
    xr.testing.assert_identical(image, original)


def test_continuum_statistics_record_taylor_zero_entropy():
    from astroviper.processing_functions.imaging.model_update.continuum_residual_statistics import (
        build_continuum_residual_imaging_dict,
    )

    rng = np.random.default_rng(20261013)
    residual = rng.standard_normal((1, 2, 2, 48, 40))
    residual[0, 1] = 1000.0  # Higher Taylor terms must not affect entropy.
    residual[0, 0, 1, 12, 15] = 50.0
    image = xr.Dataset(
        {
            "RESIDUAL": (("time", "taylor_term", "polarization", "l", "m"), residual),
            "SIDELOBE": (("time", "polarization"), [[0.2, 0.2]]),
        },
        attrs={
            "data_groups": {
                "residual": {
                    "sky": "RESIDUAL",
                    "max_sidelobe_point_spread_function": "SIDELOBE",
                }
            }
        },
    )

    disabled = build_continuum_residual_imaging_dict(image, "residual", {"gain": 0.1})
    for fields in disabled.values():
        assert len(fields["entropy"]) == len(fields["residual_snr"]) == 1
        # the residual statistics are those of Taylor term zero
        assert fields["rms_in_mask"][0] < 100

    enabled = build_continuum_residual_imaging_dict(
        image,
        "residual",
        {
            "gain": 0.1,
            "entropy_stop": True,
            "entropy_max_snr": 6.0,
            "entropy_spatial_bins": 5,
            "entropy_flux_bins": 8,
        },
    )
    quiet = enabled[Key(time=0, chan=0, pol=0)]
    bright = enabled[Key(time=0, chan=0, pol=1)]
    assert np.isfinite(quiet["entropy"][0])
    assert quiet["residual_snr"][0] < 6.0
    assert np.isnan(bright["entropy"][0])
    assert bright["residual_snr"][0] > 6.0


@pytest.mark.parametrize("explicit_mask", [False, True])
def test_refreshed_statistics_respect_clean_support(explicit_mask):
    from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
        continuum_clean_support,
    )
    from astroviper.processing_functions.imaging.model_update.continuum_residual_statistics import (
        build_continuum_residual_imaging_dict,
    )

    image = xr.Dataset(
        {
            "R": (
                ("time", "taylor_term", "polarization", "l", "m"),
                np.array([[[[[0.05, 10.0], [np.nan, 0.02]]]]]),
            ),
            "PB": (("l", "m"), [[1.0, 0.1], [1.0, 1.0]]),
            "S": (("time", "polarization"), [[0.2]]),
        },
        attrs={
            "data_groups": {
                "residual": {
                    "sky": "R",
                    "primary_beam": "PB",
                    "max_sidelobe_point_spread_function": "S",
                }
            }
        },
    )
    if explicit_mask:
        image["MASK"] = (("l", "m"), [[True, False], [True, True]])
        image.attrs["data_groups"]["residual"]["mask"] = "MASK"
    support = continuum_clean_support(
        image,
        "residual",
        {"primary_beam_limit": 0.2},
    )
    assert support.flags.c_contiguous
    stats = build_continuum_residual_imaging_dict(
        image, "residual", {"primary_beam_limit": 0.2}
    )
    fields = next(iter(stats.values()))
    assert fields["peakres"] == [0.05]
    assert fields["peakres_nomask"] == [10.0]
    assert fields["masksum"] == [2]
    assert fields["iter_done"] == [0]


@pytest.mark.parametrize("clipped_pb", [0.1, 0.2, np.nan, np.inf])
def test_mvc_clips_channel_beams_in_casa_taylor_products(clipped_pb):
    """A clipped channel contributes weight but no residual, PSF, or PB signal."""
    frequency = np.array([0.9e9, 1.1e9])
    residual, psf, pb = convert_mvc_cubes_to_taylor_normal_equations(
        _frequency_cube([5.0, 100.0], frequency),
        _frequency_cube([2.0, 10.0], frequency),
        _frequency_cube([1.0, clipped_pb], frequency),
        _frequency_normalization([1.0, 3.0], frequency),
        _frequency_normalization([1.0, 3.0], frequency),
        n_taylor_terms=1,
        reference_frequency=1e9,
        primary_beam_limit=0.2,
        mvc_model_update_approximation="channel_psf",
    )
    np.testing.assert_allclose(pb.squeeze(), 0.25)
    np.testing.assert_allclose(psf.squeeze(), 2.0)
    np.testing.assert_allclose(residual.squeeze(), 1.25)


def _continuum_image_with_two_sources():
    """Two Taylor terms and two polarizations, a source in Stokes I only."""
    n = 64
    pixel = 1e-6
    i, j = np.mgrid[:n, :n]
    source = 50.0 * np.exp(-4 * np.log(2) * ((i - 20) ** 2 + (j - 40) ** 2) / 36.0)
    rng = np.random.default_rng(4)
    residual = rng.normal(0.0, 1.0, (1, 2, 2, n, n))
    residual[0, 0, 0] += source
    residual[0, 1, 0] += 100.0 * source  # Taylor term one must not count
    primary_beam = np.ones((1, 3, 2, n, n))
    primary_beam[:, :, :, :, 56:] = 0.05
    return xr.Dataset(
        {
            "SKY_RESIDUAL": (
                ("time", "taylor_term", "polarization", "l", "m"),
                residual,
            ),
            "PRIMARY_BEAM": (
                ("time", "frequency", "polarization", "l", "m"),
                primary_beam,
            ),
            "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION": (
                ("time", "polarization", "beam_param"),
                np.broadcast_to([6 * pixel, 6 * pixel, 0.0], (1, 2, 3)),
            ),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                ("time", "polarization"),
                np.full((1, 2), 0.05),
            ),
        },
        coords={
            "time": [0.0],
            "taylor_term": [0, 1],
            "frequency": [1.0e9, 1.1e9, 1.2e9],
            "polarization": ["I", "V"],
            "l": np.arange(n) * pixel,
            "m": np.arange(n) * pixel,
        },
        attrs={
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "primary_beam": "PRIMARY_BEAM",
                    "beam_fit_params_point_spread_function": (
                        "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
                    ),
                    "max_sidelobe_point_spread_function": (
                        "MAX_SIDELOBE_POINT_SPREAD_FUNCTION"
                    ),
                }
            }
        },
    )


def test_auto_mask_comes_from_taylor_term_zero_and_reaches_every_term():
    image = _continuum_image_with_two_sources()
    image.SKY_RESIDUAL.values[0, 1, 0] = np.roll(
        image.SKY_RESIDUAL.values[0, 1, 0], 25, axis=0
    )
    state = make_auto_mask_continuum(image, {}, primary_beam_limit=0.2)

    assert state["mask"].shape == (1, 1, 2, 64, 64)
    assert state["planes_stopped"].shape == (1, 1, 2)
    assert image.MASK.dims == image.SKY_RESIDUAL.dims
    np.testing.assert_array_equal(image.MASK.values[0, 0], image.MASK.values[0, 1])
    np.testing.assert_array_equal(image.MASK.values[0, 0], state["mask"][0, 0])
    assert image.MASK.values[0, 0, 0, 20, 40]
    assert not image.MASK.values[0, 0, 0, 45, 40]
    assert 0 < image.MASK.values[0, 0, 0].sum() < 1500
    assert not image.MASK.values[0, 0, 1].any()
    assert state["planes_stopped"][0, 0, 1]
    assert image.attrs["data_groups"]["residual"]["mask"] == "MASK"


def test_auto_mask_checks_a_direct_call():
    image = _continuum_image_with_two_sources()
    with pytest.raises(ValueError, match="Unknown auto_mask_params keys"):
        make_auto_mask_continuum(image, {"noise": 5.0})
    with pytest.raises(ValueError, match="primary_beam_limit"):
        make_auto_mask_continuum(image, {}, primary_beam_limit=2.0)


def test_auto_mask_follows_the_data_groups():
    image = _continuum_image_with_two_sources().rename({"SKY_RESIDUAL": "SKY"})
    image.attrs["data_groups"]["residual"]["sky"] = "SKY"
    make_auto_mask_continuum(
        image, {}, primary_beam_limit=0.2, image_data_group_out_name="masked"
    )
    assert image.MASK.dims == image.SKY.dims
    assert image.MASK.values[0, 1, 0, 20, 40]
    assert image.attrs["data_groups"]["masked"]["mask"] == "MASK"


def test_auto_mask_keeps_the_primary_beam_limit():
    image = _continuum_image_with_two_sources()
    image.SKY_RESIDUAL.values[0, 0, 0, 15:25, 58:62] = 500.0
    make_auto_mask_continuum(image, {}, primary_beam_limit=0.2)
    assert not image.MASK.values[0, 0, 0, :, 56:].any()
    assert image.MASK.values[0, 0, 0, 20, 40]


def test_auto_mask_state_carries_the_mask_to_the_next_update():
    first = _continuum_image_with_two_sources()
    state = make_auto_mask_continuum(first, {}, primary_beam_limit=0.2)
    first_mask = state["mask"].copy()

    second = _continuum_image_with_two_sources()
    second.SKY_RESIDUAL.values[...] = np.random.default_rng(5).normal(
        0.0, 1.0, second.SKY_RESIDUAL.shape
    )
    second.SKY_RESIDUAL.values[0, 0, 0, 22:52, 36:44] += 3.0  # a tail from the mask
    second.SKY_RESIDUAL.values[0, 0, 1] = first.SKY_RESIDUAL.values[0, 0, 0]
    updated = make_auto_mask_continuum(
        second, {}, auto_mask_state=state, primary_beam_limit=0.2
    )

    assert updated["mask"][first_mask].all()
    assert second.MASK.values[0, 1, 0, 20, 40]
    assert not first_mask[0, 0, 0, 45, 40]
    assert updated["mask"][0, 0, 0, 45, 40]
    # Stokes V stopped at the first update, the mask stays empty
    assert updated["planes_stopped"][0, 0, 1]
    assert not updated["mask"][0, 0, 1].any()


@pytest.mark.parametrize("reached, stopped", [(None, False), (True, True)])
def test_auto_mask_passes_on_threshold_reached(reached, stopped):
    params = {
        "min_percent_change": 1.0,
        "sidelobe_threshold": 1.0,
        "grow_iterations": 0,
    }
    state = make_auto_mask_continuum(
        _continuum_image_with_two_sources(), params, primary_beam_limit=0.2
    )
    updated = make_auto_mask_continuum(
        _continuum_image_with_two_sources(),
        params,
        auto_mask_state=state,
        primary_beam_limit=0.2,
        threshold_reached=None if reached is None else np.full((1, 1, 2), reached),
    )
    assert updated["planes_stopped"][0, 0, 0] == stopped


def _fft_backends_seen(monkeypatch):
    """(function, fft_backend) of every call of the FFT module's restore and mask
    forms, in call order."""
    from astroviper.processing_functions import fft

    seen = []
    for name in ("rfft2", "irfft2", "ifft", "irfft", "set_workers"):
        real = getattr(fft, name)

        def spy(*args, _real=real, _name=name, **kwargs):
            seen.append((_name, kwargs["fft_backend"]))
            return _real(*args, **kwargs)

        monkeypatch.setattr(fft, name, spy)
    return seen


@pytest.mark.parametrize("fft_backend", ["numpy", "pyfftw"])
@pytest.mark.parametrize("output", ["apparent", "primary_beam_corrected", "both"])
@pytest.mark.parametrize("mode", ["mfs", "mvc"])
def test_the_continuum_restore_runs_every_transform_in_its_fft_backend(
    mode, output, fft_backend, monkeypatch
):
    image = make_continuum_image(continuum_mode=mode)
    image["PRIMARY_BEAM"].data[...] = np.linspace(0.25, 1.0, 64).reshape(
        image["PRIMARY_BEAM"].shape
    )
    seen = _fft_backends_seen(monkeypatch)
    restore_continuum_image(
        image,
        restoration_output=output,
        primary_beam_limit=0.2,
        continuum_mode=mode,
        fft_backend=fft_backend,
    )
    assert seen and {value for _, value in seen} == {fft_backend}


@pytest.mark.parametrize("fft_backend", ["numpy", "pyfftw"])
def test_the_continuum_mask_runs_every_transform_in_its_fft_backend(
    fft_backend, monkeypatch
):
    seen = _fft_backends_seen(monkeypatch)
    make_auto_mask_continuum(
        _continuum_image_with_two_sources(),
        {},
        primary_beam_limit=0.2,
        fft_backend=fft_backend,
    )
    assert {name for name, _ in seen} == {"set_workers", "rfft2", "irfft2"}
    assert {value for _, value in seen} == {fft_backend}
