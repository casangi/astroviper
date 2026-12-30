"""Unit tests for continuum map, reduce-root, and append node tasks."""

import copy
import importlib

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

import astroviper.node_tasks.imaging.image_continuum_single_field as continuum_node
from astroviper.distributed_applications.imaging.image_continuum_single_field import (
    _create_mfs_visibility_grid_cache_store,
)
from astroviper.processing_functions.imaging import (
    imager_continuum_base,
    imager_continuum_single_field,
)
from astroviper.processing_functions.imaging.imaging_setup import (
    fit_point_spread_function_continuum,
)
from astroviper.processing_functions.imaging.model_update import model_update
from astroviper.processing_functions.imaging.primary_beam.primary_beam_taylor import (
    finalize_reference_primary_beam,
)
from astroviper.processing_functions.imaging.residual_update_continuum_single_field import (
    residual_update_continuum_single_field,
)
from astroviper.processing_functions.imaging.utils import (
    add_to_imaging_dict,
    taylor_planes,
)
from astroviper.processing_functions.imaging.utils.clean_mask import install_clean_mask
from tests.unit.processing_functions.imaging.residual_update.test_residual_update import (
    CELL_SIZE,
    FREQUENCY,
    IMAGE_SIZE,
    _empty_image,
    _point_source_processing_set,
)
from tests.unit.processing_functions.imaging.test_continuum_restoration_state import (
    _global_mvc_contributions,
)
from tests.utils.continuum_images import (
    make_runaway_taylor_image,
    make_single_term_continuum_image,
    make_single_term_runaway_image,
)
from tests.utils.recording_imager import record_imager_method


def _model_dataset(value):
    return xr.Dataset(
        {
            "SKY_MODEL": xr.DataArray(
                np.full((1, 2, 1, 2, 2), value, dtype=np.float64),
                dims=("time", "taylor_term", "polarization", "l", "m"),
            )
        },
        attrs={"data_groups": {"model": {"sky": "SKY_MODEL"}}},
    )


def _mfs_uv_grid(value):
    """Build a registered MFS Taylor grid for append-cache tests."""
    return xr.Dataset(
        {
            "VISIBILITY": xr.DataArray(
                np.full((1, 2, 1, 2, 2), value, dtype=np.complex128),
                dims=("time", "taylor_term", "polarization", "u", "v"),
            ),
            "VISIBILITY_NORMALIZATION": xr.DataArray(
                np.full((1, 2, 1), 3.0),
                dims=("time", "taylor_term", "polarization"),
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


def test_install_clean_mask_broadcasts_and_registers_data_group():
    """A 2-D user mask is broadcast across all Taylor residual planes."""
    residual = xr.DataArray(
        np.zeros((1, 2, 1, 2, 3)),
        dims=("time", "taylor_term", "polarization", "l", "m"),
        coords={
            "time": [0.0],
            "taylor_term": [0, 1],
            "polarization": ["I"],
            "l": [0, 1],
            "m": [0, 1, 2],
        },
    )
    image = xr.Dataset(
        {"SKY_RESIDUAL": residual},
        attrs={"data_groups": {"residual": {"sky": "SKY_RESIDUAL"}}},
    )
    mask = np.array([[True, False, True], [False, True, False]])

    install_clean_mask(image, mask)

    assert image["MASK"].dims == residual.dims
    np.testing.assert_array_equal(
        image["MASK"].isel(time=0, taylor_term=0, polarization=0), mask
    )
    np.testing.assert_array_equal(
        image["MASK"].isel(time=0, taylor_term=1, polarization=0), mask
    )
    assert image.attrs["data_groups"]["residual"]["mask"] == "MASK"
    assert (
        "User-supplied deconvolution mask installed"
        in (image.attrs["data_groups"]["residual"]["description"])
    )


def test_install_clean_mask_rejects_wrong_shape():
    """Node-level validation protects direct callers from mismatched masks."""
    image = xr.Dataset(
        {
            "SKY_RESIDUAL": xr.DataArray(
                np.zeros((1, 1, 1, 2, 3)),
                dims=("time", "taylor_term", "polarization", "l", "m"),
            )
        },
        attrs={"data_groups": {"residual": {"sky": "SKY_RESIDUAL"}}},
    )

    with pytest.raises(ValueError, match="expected"):
        install_clean_mask(
            image,
            np.ones((3, 2), dtype=bool),
        )


def test_first_cached_mfs_append_captures_an_independent_observed_grid():
    """The first reduced GWVobs grid is copied before its inverse FFT, with its
    nested metadata."""
    reduced = _mfs_uv_grid(5.0)
    reduced.attrs["input_validation"] = {"spectral_design": {"rank": 2}}

    cached = continuum_node._prepare_cached_mfs_residual_grid(
        {"image": reduced},
        {
            "imager": "continuum_single_field",
            "visibility_memory_mode": "in_memory",
            "is_first_cycle": True,
        },
    )

    reduced.VISIBILITY.data[...] = 0.0
    reduced.attrs["input_validation"]["spectral_design"]["rank"] = 1
    np.testing.assert_array_equal(cached.VISIBILITY, 5.0)
    assert cached.attrs["visibility_grid_source"] == "observed_data"
    assert cached.attrs["input_validation"] == {"spectral_design": {"rank": 2}}


def test_later_cached_mfs_append_forms_residual_from_reduced_model_grid():
    """A later append replaces GWDmodel with cached GWVobs-GWDmodel."""
    input_data = {"image": _mfs_uv_grid(1.5)}

    returned_cache = continuum_node._prepare_cached_mfs_residual_grid(
        input_data,
        {
            "imager": "continuum_single_field",
            "visibility_memory_mode": "in_memory",
            "is_first_cycle": False,
            "observed_visibility_grid_xds": _mfs_uv_grid(5.0),
        },
    )

    assert returned_cache is None
    np.testing.assert_array_equal(input_data["image"].VISIBILITY, 3.5)
    np.testing.assert_array_equal(
        input_data["image"].VISIBILITY_NORMALIZATION,
        3.0,
    )


def test_in_place_mfs_append_persists_and_reloads_observed_grid(tmp_path):
    """The disk-backed cache survives the first append and forms later residuals."""
    image_store = tmp_path / "continuum.img.zarr"
    xr.Dataset().to_zarr(image_store, mode="w")
    reduced = _mfs_uv_grid(5.0)
    image_geometry = xr.Dataset(
        coords={
            "time": [0.0],
            "polarization": ["XX"],
            "l": [0.0, 1.0],
            "m": [0.0, 1.0],
        }
    )
    _create_mfs_visibility_grid_cache_store(
        str(image_store),
        image_geometry,
        {"fft_padding": 1.0, "n_taylor_terms": 2},
        ["XX"],
        False,
        None,
    )

    returned_cache = continuum_node._prepare_cached_mfs_residual_grid(
        {"image": reduced},
        {
            "imager": "continuum_single_field",
            "visibility_memory_mode": "in_place",
            "is_first_cycle": True,
            "image_store": str(image_store),
        },
    )

    assert returned_cache is None
    persisted = continuum_node._load_mfs_visibility_grid_in_place(str(image_store))
    np.testing.assert_array_equal(persisted.VISIBILITY, 5.0)
    assert persisted.attrs["visibility_grid_source"] == "observed_data"

    later_input = {"image": _mfs_uv_grid(1.5)}
    continuum_node._prepare_cached_mfs_residual_grid(
        later_input,
        {
            "imager": "continuum_single_field",
            "visibility_memory_mode": "in_place",
            "is_first_cycle": False,
            "image_store": str(image_store),
        },
    )

    np.testing.assert_array_equal(later_input["image"].VISIBILITY, 3.5)
    np.testing.assert_array_equal(
        later_input["image"].VISIBILITY_NORMALIZATION,
        3.0,
    )


def test_in_place_mfs_writer_requires_driver_created_cache(tmp_path):
    """The append node never creates its own temporary cache structure."""
    image_store = tmp_path / "continuum.img.zarr"
    xr.Dataset().to_zarr(image_store, mode="w")

    with pytest.raises(KeyError, match="not initialized"):
        continuum_node._write_mfs_visibility_grid_in_place(
            _mfs_uv_grid(5.0),
            str(image_store),
            "xradio",
        )

    assert "_MFS_VISIBILITY_GRID_CACHE" not in zarr.open_group(image_store)


def test_attach_imaging_weights_uses_each_cached_dataset_variable_name():
    """A retained nonstandard weight name is reattached in later cycles."""
    dimensions = ("time", "baseline", "frequency", "polarization")
    shape = (1, 1, 2, 2)
    loaded = {
        "ms": xr.Dataset(
            {"WEIGHT": xr.DataArray(np.ones(shape), dims=dimensions)},
            attrs={"data_groups": {"base": {"weight": "WEIGHT"}}},
        )
    }
    cached = {
        "ms": xr.Dataset(
            {"RETAINED_WEIGHT": xr.DataArray(np.full(shape, 2.0), dims=dimensions)},
            attrs={"weight_imaging_name": "RETAINED_WEIGHT"},
        )
    }

    continuum_node._attach_imaging_weights_continuum(
        loaded,
        cached,
        processing_set_data_group_name="base",
    )

    np.testing.assert_array_equal(loaded["ms"].RETAINED_WEIGHT, 2.0)
    assert (
        loaded["ms"].attrs["data_groups"]["base"]["weight_imaging"] == "RETAINED_WEIGHT"
    )


def test_recompute_mfs_append_does_not_require_or_modify_a_cache():
    """Recompute mode leaves the freshly reduced visibility residual untouched."""
    reduced = _mfs_uv_grid(2.5)

    returned_cache = continuum_node._prepare_cached_mfs_residual_grid(
        {"image": reduced},
        {
            "imager": "continuum_single_field",
            "visibility_memory_mode": "recompute",
            "is_first_cycle": False,
        },
    )

    assert returned_cache is None
    np.testing.assert_array_equal(reduced.VISIBILITY, 2.5)


def test_extract_mvc_observed_grid_removes_private_map_payload():
    """The MVC map transfers its owned cache buffers without copying them again;
    the metadata of the image and of the cache are independent."""
    frequency = [1.0e9, 1.1e9]
    image = xr.Dataset(
        {
            continuum_node.MVC_OBSERVED_VISIBILITY_CACHE: xr.DataArray(
                np.full((1, 2, 1, 2, 2), 5.0 + 0.0j),
                dims=("time", "frequency", "polarization", "u", "v"),
                coords={"frequency": frequency},
            ),
            continuum_node.MVC_OBSERVED_NORMALIZATION_CACHE: xr.DataArray(
                np.full((1, 2, 1), 4.0),
                dims=("time", "frequency", "polarization"),
                coords={"frequency": frequency},
            ),
            "MVC_RESIDUAL_TAYLOR_NUMERATOR": xr.DataArray(
                np.ones((1, 2, 1, 2, 2)),
                dims=("time", "taylor_term", "polarization", "l", "m"),
            ),
        },
        attrs={"data_groups": {"residual": {"sky": "SKY_RESIDUAL"}}},
    )
    visibility_buffer = image[continuum_node.MVC_OBSERVED_VISIBILITY_CACHE].data
    normalization_buffer = image[continuum_node.MVC_OBSERVED_NORMALIZATION_CACHE].data

    reduced_image, observed = continuum_node._extract_mvc_observed_visibility_grid(
        image
    )

    assert continuum_node.MVC_OBSERVED_VISIBILITY_CACHE not in reduced_image
    assert continuum_node.MVC_OBSERVED_NORMALIZATION_CACHE not in reduced_image
    np.testing.assert_array_equal(observed.VISIBILITY, 5.0)
    np.testing.assert_array_equal(observed.VISIBILITY_NORMALIZATION, 4.0)
    assert observed.VISIBILITY.data is visibility_buffer
    assert observed.VISIBILITY_NORMALIZATION.data is normalization_buffer
    assert observed.attrs["data_groups"]["residual"] == {
        "sky": "SKY_RESIDUAL",
        "visibility": "VISIBILITY",
        "visibility_normalization": "VISIBILITY_NORMALIZATION",
    }
    assert reduced_image.attrs["data_groups"] == {"residual": {"sky": "SKY_RESIDUAL"}}


def test_mfs_append_accumulates_before_preparing_fourier_model(monkeypatch):
    """The append FFT consumes the fully accumulated post-update MFS model."""
    previous = _model_dataset(2.0)
    increment = _model_dataset(0.5)
    captured = {}
    expected_uv = xr.Dataset({"VISIBILITY_MODEL": xr.DataArray([7.0])})

    def fake_prepare(model_xds, **kwargs):
        captured["model"] = model_xds.copy(deep=True)
        captured["kwargs"] = kwargs
        return expected_uv

    monkeypatch.setattr(
        imager_continuum_single_field,
        "prepare_model_uv_continuum_single_field",
        fake_prepare,
    )

    model_xds, model_uv_xds = continuum_node._prepare_post_update_continuum_model_state(
        increment,
        {
            "is_first_cycle": False,
            "model_xds": previous,
            "imager": "continuum_single_field",
            "image_params": {"n_taylor_terms": 2},
            "instrument_polarization_basis": "circular",
            "single_precision_image": False,
            "processing_function_threads": 3,
            "fft_backend": "scipy",
            "gridding_kernel_params": {"type": "exponential_semicircle"},
        },
        previous,
    )

    np.testing.assert_array_equal(model_xds["SKY_MODEL"], 2.5)
    np.testing.assert_array_equal(captured["model"]["SKY_MODEL"], 2.5)
    assert model_uv_xds is expected_uv
    assert captured["kwargs"]["instrument_polarization_basis"] == "circular"
    assert captured["kwargs"]["single_precision_image"] is False
    assert captured["kwargs"]["processing_function_threads"] == 3
    assert captured["kwargs"]["fft_backend"] == "scipy"
    assert captured["kwargs"]["gridding_kernel_params"] == {
        "type": "exponential_semicircle"
    }


def test_mvc_append_returns_accumulated_image_model_without_global_fft(monkeypatch):
    """MVC accumulation stays in the append node and does not invoke MFS FFT."""
    previous = _model_dataset(2.0)
    increment = _model_dataset(0.5)

    def unexpected_prepare(*args, **kwargs):
        raise AssertionError("MVC must not prepare a global Fourier model")

    monkeypatch.setattr(
        imager_continuum_single_field,
        "prepare_model_uv_continuum_single_field",
        unexpected_prepare,
    )

    model_xds, model_uv_xds = continuum_node._prepare_post_update_continuum_model_state(
        increment,
        {
            "is_first_cycle": False,
            "model_xds": previous,
            "imager": "continuum_mvc_single_field",
        },
        previous,
    )

    np.testing.assert_array_equal(model_xds["SKY_MODEL"], 2.5)
    assert model_uv_xds is None


def test_append_keeps_the_model_without_an_accelerated_step(monkeypatch):
    """The model update adds its components to a copy of the previous model,
    so without an accelerated step the state is its model."""
    model = _model_dataset(2.5)
    monkeypatch.setattr(
        imager_continuum_single_field,
        "prepare_model_uv_continuum_single_field",
        lambda model_xds, **kwargs: None,
    )

    model_xds, _ = continuum_node._prepare_post_update_continuum_model_state(
        model,
        {
            "is_first_cycle": False,
            "model_xds": _model_dataset(2.0),
            "imager": "continuum_single_field",
            "image_params": {},
        },
    )

    np.testing.assert_array_equal(model_xds["SKY_MODEL"], 2.5)
    assert np.shares_memory(model_xds["SKY_MODEL"].values, model.SKY_MODEL.values)


def _static_products():
    """Build static PSF, PB, beam-fit, and sidelobe products."""
    return xr.Dataset(
        {
            "POINT_SPREAD_FUNCTION": xr.DataArray(
                np.ones((1, 3, 1, 2, 2)),
                dims=("time", "psf_taylor_order", "polarization", "l", "m"),
            ),
            "PRIMARY_BEAM": xr.DataArray(
                np.ones((1, 1, 1, 2, 2)),
                dims=("time", "frequency", "polarization", "l", "m"),
            ),
            "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION": xr.DataArray(
                np.ones((1, 1, 3)),
                dims=("time", "polarization", "beam_params_label"),
            ),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": xr.DataArray(
                np.ones((1, 1)), dims=("time", "polarization")
            ),
        },
        coords={"frequency": [1.5e9]},
    )


@pytest.mark.parametrize("chunk_frequency", [[1.0e9], [1.0e9, 2.0e9]])
def test_install_static_products_replaces_unused_frequency_coordinate(
    chunk_frequency,
):
    """Reference frequency replaces a chunk coordinate no variable uses."""
    image = xr.Dataset(
        {
            "SKY_RESIDUAL": xr.DataArray(
                np.zeros((1, 2, 1, 2, 2)),
                dims=("time", "taylor_term", "polarization", "l", "m"),
            )
        },
        coords={"frequency": chunk_frequency},
    )
    continuum_node._install_static_continuum_products(image, _static_products())
    np.testing.assert_array_equal(image.frequency, [1.5e9])


def test_finalize_reference_primary_beam_preserves_reference_frequency():
    """MFS beam construction retains its explicit reference-frequency label."""
    image = xr.Dataset(
        {
            "PRIMARY_BEAM_REFERENCE": xr.DataArray(
                np.ones((1, 1, 2, 2)),
                dims=("time", "polarization", "l", "m"),
            )
        },
        coords={"frequency": [1.0e9]},
    )

    finalize_reference_primary_beam(
        image,
        reference_frequency=1.5e9,
    )

    np.testing.assert_array_equal(image.PRIMARY_BEAM.frequency, [1.5e9])
    assert image.PRIMARY_BEAM.attrs["effective_frequency_hz"] == 1.5e9


def test_install_static_products_shares_read_only_arrays():
    """The image shares the arrays of the cache and cannot change them."""
    static = _static_products()
    result = xr.Dataset()
    continuum_node._install_static_continuum_products(
        result,
        static,
    )

    for name in result.data_vars:
        assert np.shares_memory(result[name].values, static[name].values)
        with pytest.raises(ValueError, match="read-only"):
            result[name].values[...] = 0.0


@pytest.mark.parametrize("missing", [None, "UV_SAMPLING", "UV_SAMPLING_NORMALIZATION"])
def test_requested_static_sampling_grid_is_complete_and_shared(missing):
    static = _static_products()
    static["UV_SAMPLING"] = xr.DataArray(
        np.ones((1, 3, 1, 2, 2), dtype=complex),
        dims=("time", "psf_taylor_order", "polarization", "u", "v"),
    )
    static["UV_SAMPLING_NORMALIZATION"] = xr.DataArray(
        np.ones((1, 3, 1)), dims=("time", "psf_taylor_order", "polarization")
    )
    if missing:
        static = static.drop_vars(missing)
    result = xr.Dataset()
    if missing == "UV_SAMPLING_NORMALIZATION":
        with pytest.raises(KeyError, match="requires UV_SAMPLING_NORMALIZATION"):
            continuum_node._install_static_continuum_products(result, static)
        assert not result.data_vars
        return
    continuum_node._install_static_continuum_products(result, static)
    roles = result.attrs["data_groups"]["residual"]
    for name in ("UV_SAMPLING", "UV_SAMPLING_NORMALIZATION"):
        if name == missing:
            assert name.lower() not in roles and name not in result
        else:
            assert roles[name.lower()] == name
            assert np.shares_memory(result[name].values, static[name].values)
            assert not result[name].values.flags.writeable


def test_install_static_products_rejects_frequency_still_in_use():
    """A live channel cube prevents replacement of its frequency coordinate."""
    image = xr.Dataset(
        {"CHANNEL_DATA": (("frequency", "l", "m"), np.zeros((2, 2, 2)))},
        coords={"frequency": [1.0e9, 2.0e9]},
    )
    with pytest.raises(ValueError, match="variables still use it"):
        continuum_node._install_static_continuum_products(image, _static_products())


def test_static_products_keep_their_own_metadata(monkeypatch):
    """Data groups and validation records written into the image after the
    first append caches its static products leave the cache unchanged."""

    def fit(img_xds, image_data_group_out_name, **kwargs):
        img_xds["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"] = xr.DataArray(
            np.ones((2, 1, 2, 3)),
            dims=("time", "frequency", "polarization", "beam_params"),
        )
        img_xds["MAX_SIDELOBE_POINT_SPREAD_FUNCTION"] = xr.DataArray(
            np.zeros((2, 1, 2)),
            dims=("time", "frequency", "polarization"),
            attrs={"type": "point_spread_function_metadata"},
        )
        img_xds.attrs["data_groups"][image_data_group_out_name].update(
            beam_fit_params_point_spread_function="BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
            max_sidelobe_point_spread_function="MAX_SIDELOBE_POINT_SPREAD_FUNCTION",
        )

    monkeypatch.setattr(
        fit_point_spread_function_continuum,
        "point_spread_function_gaussian_fit_continuum",
        fit,
    )
    reduced = _global_mvc_contributions().assign_coords(polarization=["XX", "YY"])
    reduced.attrs["data_groups"] = {"residual": {}}
    reduced.attrs["input_validation"] = {"spectral_design": {"spectral_design_rank": 2}}
    static, _ = continuum_node._prepare_continuum_image(
        reduced,
        {
            "imager": "continuum_mvc_single_field",
            "image_params": {"n_taylor_terms": 2, "reference_frequency": 100.0},
        },
        initialize_static_products=True,
    )
    cached = copy.deepcopy(static.attrs)

    install_clean_mask(reduced, np.ones((2, 2), dtype=bool))
    reduced.attrs["input_validation"]["spectral_design"]["spectral_design_rank"] = 1
    reduced.attrs["input_validation"]["model_products"] = {}

    assert static.attrs["data_groups"] is not reduced.attrs["data_groups"]
    assert static.attrs == cached


def test_minor_append_normalizes_single_leaf_cache_state(monkeypatch):
    """A one-leaf result makes every task-local cache into a task mapping."""
    pb_xds = xr.Dataset({"PRIMARY_BEAM": xr.DataArray([1.0], dims=("frequency",))})
    weights = {"ms_0": xr.Dataset({"WEIGHT_IMAGING": xr.DataArray([1.0])})}
    observed_grid = _mfs_uv_grid(5.0)

    def fake_prepare(image, input_params, **kwargs):
        return xr.Dataset(), None

    monkeypatch.setattr(continuum_node, "_prepare_continuum_image", fake_prepare)
    monkeypatch.setattr(
        continuum_node,
        "model_update_continuum_single_field",
        lambda input_data, input_params, **kwargs: {"image": input_data["image"]},
    )
    monkeypatch.setattr(
        continuum_node,
        "_prepare_post_update_continuum_model_state",
        lambda image, input_params, previous_model_xds=None, *, input_checked: (
            xr.Dataset(),
            None,
        ),
    )
    result = continuum_node.continuum_cycle_append_node(
        {
            "image": xr.Dataset(),
            "task_id": 7,
            "pb_xds": pb_xds,
            "weight_datasets": weights,
            "observed_visibility_grid_xds": observed_grid,
        },
        {"is_first_cycle": True, "imager": "continuum_single_field"},
    )
    assert result["pb_cache_mapping"] == {7: pb_xds}
    assert result["weight_cache_mapping"] == {7: weights}
    assert result["observed_visibility_grid_mapping"] == {7: observed_grid}


def test_minor_append_preserves_history_when_reduce_result_is_empty(monkeypatch):
    """An empty reduce placeholder must not hide prior deconvolution history."""
    reduced_history = {}
    previous_history = {}
    add_to_imaging_dict(
        previous_history,
        {"peakres": 2.5, "max_psf_sidelobe": 0.35},
        time=0,
        pol=0,
        chan=0,
    )
    captured = {}

    monkeypatch.setattr(
        continuum_node,
        "_prepare_continuum_image",
        lambda image, input_params, **kwargs: (xr.Dataset(), None),
    )

    def fake_model_update(input_data, input_params, *, input_checked=False):
        assert input_checked is True
        captured["history"] = input_data["deconvolution"]
        return {"image": input_data["image"]}

    monkeypatch.setattr(
        continuum_node,
        "model_update_continuum_single_field",
        fake_model_update,
    )
    monkeypatch.setattr(
        continuum_node,
        "_prepare_post_update_continuum_model_state",
        lambda image, input_params, previous_model_xds=None, *, input_checked: (
            xr.Dataset(),
            None,
        ),
    )

    continuum_node.continuum_cycle_append_node(
        {"image": xr.Dataset(), "deconvolution": reduced_history},
        {"is_first_cycle": False, "deconvolution": previous_history},
    )

    assert captured["history"] is previous_history


@pytest.fixture
def auto_mask_call(monkeypatch):
    """What the append node gives the mask, with its other steps faked."""
    captured = {}

    def fake_auto_mask(image, params, **kwargs):
        captured.update(kwargs)
        return {"planes_stopped": np.zeros((1, 1, 2), dtype=bool)}

    monkeypatch.setattr(
        imager_continuum_base, "make_auto_mask_continuum", fake_auto_mask
    )
    monkeypatch.setattr(
        continuum_node,
        "_prepare_continuum_image",
        lambda image, input_params, **kwargs: (xr.Dataset(), None),
    )
    monkeypatch.setattr(
        continuum_node,
        "model_update_continuum_single_field",
        lambda input_data, input_params, **kwargs: {"image": input_data["image"]},
    )
    monkeypatch.setattr(
        continuum_node,
        "_prepare_post_update_continuum_model_state",
        lambda image, input_params, previous_model_xds=None, *, input_checked: (
            xr.Dataset(),
            None,
        ),
    )
    return captured


@pytest.mark.parametrize(
    "threshold, stokes_q, expected",
    [
        (0.1, 0.5, [True, False]),
        ([0.1, 0.5], 0.5, [True, True]),
        ([0.1, 0.0], 0.0, [True, False]),
        (0.0, 0.0, [False, False]),
        (0.1, None, [True, False]),
    ],
)
def test_append_takes_threshold_reached_from_the_record(
    auto_mask_call, threshold, stokes_q, expected
):
    """From the latest threshold_per_cycle of every plane in the forwarded record."""
    record = {}
    add_to_imaging_dict(record, {"threshold_per_cycle": 1.0}, time=0, pol=0, chan=0)
    add_to_imaging_dict(record, {"threshold_per_cycle": 0.1}, time=0, pol=0, chan=0)
    if stokes_q is not None:
        add_to_imaging_dict(record, {"threshold_per_cycle": 1.0}, time=0, pol=1, chan=0)
        add_to_imaging_dict(
            record, {"threshold_per_cycle": stokes_q}, time=0, pol=1, chan=0
        )

    continuum_node.continuum_cycle_append_node(
        {"image": xr.Dataset()},
        {
            "is_first_cycle": False,
            "deconvolution": record,
            "auto_mask_params": {},
            "auto_mask_state": {"planes_stopped": np.zeros((1, 1, 2), dtype=bool)},
            "cycle_control_params": {"threshold": threshold},
        },
    )

    np.testing.assert_array_equal(auto_mask_call["threshold_reached"][0, 0], expected)
    assert auto_mask_call["input_checked"] is True


@pytest.mark.parametrize("fft_backend", [None, "numpy", "scipy", "pyfftw"])
def test_append_hands_its_fft_backend_to_the_mask(auto_mask_call, fft_backend):
    """The append node hands fft_backend to the mask, "scipy" without one."""
    params = {
        "is_first_cycle": True,
        "imager": "continuum_single_field",
        "auto_mask_params": {},
        "cycle_control_params": {"threshold": 0.1},
    }
    if fft_backend is not None:
        params["fft_backend"] = fft_backend
    continuum_node.continuum_cycle_append_node({"image": xr.Dataset()}, params)

    assert auto_mask_call["fft_backend"] == (fft_backend or "scipy")


def test_append_has_no_threshold_reached_for_the_first_mask(auto_mask_call):
    continuum_node.continuum_cycle_append_node(
        {"image": xr.Dataset()},
        {
            "is_first_cycle": True,
            "imager": "continuum_single_field",
            "auto_mask_params": {},
            "cycle_control_params": {"threshold": 0.1},
        },
    )

    assert auto_mask_call["threshold_reached"] is None
    assert auto_mask_call["auto_mask_state"] is None


@pytest.mark.parametrize(
    "control_limit, expected_limit",
    [(None, 0.2), (0.35, 0.35), (0.0, 0.0)],
)
def test_append_gives_the_mask_the_limit_of_the_model_update(
    auto_mask_call, control_limit, expected_limit
):
    """The auto-mask receives the cutoff from cycle control."""
    controls = {"threshold": 0.1}
    if control_limit is not None:
        controls["primary_beam_limit"] = control_limit
    input_params = {
        "is_first_cycle": True,
        "imager": "continuum_single_field",
        "auto_mask_params": {},
        "cycle_control_params": controls,
    }

    continuum_node.continuum_cycle_append_node({"image": xr.Dataset()}, input_params)

    assert auto_mask_call["primary_beam_limit"] == expected_limit


def _empty_weight_image(**kwargs):
    """Return the image geometry expected by weighting node tests."""
    frequency = kwargs["frequency_coords"]
    return xr.Dataset(
        coords={
            "time": kwargs["time_coords"],
            "frequency": frequency,
            "polarization": kwargs["pol_coords"],
            "l": np.arange(2),
            "m": np.arange(2),
        }
    )


def _weight_node_params():
    """Return compact common parameters for weighting nodes."""
    return {
        "image_params": {
            "phase_direction": [0.0, 0.0],
            "fft_padding": 1.2,
            "image_size": [2, 2],
            "cell_size": [1.0, 1.0],
            "time_coords": [0.0],
            "polarization_coords": ["I", "Q"],
        },
        "imaging_weights_params": {"weighting": "briggs", "robust": 0.5},
        "task_coords": {"frequency": {"data": np.array([1.0e9, 1.1e9])}},
        "data_selection": {},
        "input_data_store": "unused",
        "processing_set_data_group_name": "base",
        "input_data": {"ms": xr.Dataset()},
        "task_id": 4,
    }


@pytest.mark.parametrize(
    "scale,storage", [(None, "in_place"), (2.5, "in_place"), (2.5, "in_processing_set")]
)
def test_first_cycle_uses_base_cache_and_publishes_effective_weights(
    monkeypatch, scale, storage
):
    """Scale the prepared weights once, publishing only the effective weights."""
    transactions = (
        {"ms": {"group_path": "ms"}} if storage == "in_processing_set" else {}
    )
    monkeypatch.setattr("xradio.image.make_empty_sky_image", _empty_weight_image)
    weight = xr.DataArray(
        np.ones((1, 1, 2, 2)),
        dims=("time", "baseline", "frequency", "polarization"),
    )
    processing_set = {
        "ms": xr.Dataset(
            {"WEIGHT_IMAGING": weight},
            attrs={"data_groups": {"base": {"weight_imaging": "WEIGHT_IMAGING"}}},
        )
    }
    calls = {"load": 0, "write": 0}
    processing_kwargs = {}

    def fake_load_weights(ps_xdt, *args, **kwargs):
        assert not args[-1]  # use the unscaled image-store cache
        calls["load"] += 1
        return ps_xdt

    monkeypatch.setattr(
        continuum_node, "_load_continuum_weights_in_place", fake_load_weights
    )

    def write_effective(ps, store, engine, targets):
        assert targets == transactions
        np.testing.assert_array_equal(ps["ms"].WEIGHT_IMAGING.values, scale)
        calls["write"] += 1

    monkeypatch.setattr(
        continuum_node, "_write_continuum_weights_in_place", write_effective
    )

    def fake_residual_update(ps_xdt, img_xds, *args, **kwargs):
        np.testing.assert_array_equal(ps_xdt["ms"].WEIGHT_IMAGING.values, scale or 1.0)
        processing_kwargs.update(kwargs)
        return pd.DataFrame({"imaging_weights_calculated": [0.0]})

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.residual_update_continuum_single_field",
        fake_residual_update,
    )
    params = _weight_node_params()
    params.update(
        make_primary_beam_taylor=False,
        image_store="image.zarr",
        weight_memory_mode=storage,
        persisted_imaging_weights=transactions,
        spectral_weight_scales=None if scale is None else {"ms": scale},
        weight_cache_is_active=True,
        imager="continuum_single_field",
        imager_params={"mvc_model_update_approximation": "local_beam_moments"},
        data_group={"correlated_data": "VISIBILITY"},
        input_data=processing_set,
    )

    result = continuum_node.residual_update_continuum_single_field(**params)

    assert calls == {"load": 1, "write": int(bool(transactions))}
    np.testing.assert_array_equal(weight.values, 1.0)
    assert processing_kwargs["imager_params"] == {
        "mvc_model_update_approximation": "local_beam_moments"
    }
    assert "weight_datasets" not in result


@pytest.mark.parametrize(
    "gridding_kernel_params",
    [None, {"type": "prolate_spheroidal", "support": 9, "oversampling": 300}],
)
def test_residual_update_node_passes_the_gridding_kernel_on(
    monkeypatch, gridding_kernel_params
):
    """The map node hands gridding_kernel_params to the processing function."""
    monkeypatch.setattr("xradio.image.make_empty_sky_image", _empty_weight_image)
    monkeypatch.setattr(
        continuum_node, "_load_continuum_weights_in_place", lambda ps, *a, **k: None
    )
    received = {}

    def fake_residual_update(ps_xdt, img_xds, *args, **kwargs):
        received.update(kwargs)
        return pd.DataFrame({"imaging_weights_calculated": [0.0]})

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.residual_update_continuum_single_field",
        fake_residual_update,
    )
    params = _weight_node_params()
    params["image_params"]["fft_padding"] = 1.2
    params.update(
        make_primary_beam_taylor=False,
        image_store="image.zarr",
        weight_memory_mode="in_place",
        weight_cache_is_active=True,
        imager="continuum_single_field",
        data_group={"correlated_data": "VISIBILITY"},
        gridding_kernel_params=gridding_kernel_params,
    )

    continuum_node.residual_update_continuum_single_field(**params)

    assert received["gridding_kernel_params"] == gridding_kernel_params


@pytest.mark.parametrize("gridder", ["anti_alias", "direct_fourier_transform"])
def test_residual_update_node_passes_the_gridder_on(monkeypatch, gridder):
    """GraphVIPER hands a node task only the keys of input_params it declares:
    the map node receives the gridder and hands it to the processing function
    (a node without it would grid with the anti-alias gridder)."""
    graph_map = importlib.import_module("graphviper.graph_tools.map")
    monkeypatch.setattr("xradio.image.make_empty_sky_image", _empty_weight_image)
    monkeypatch.setattr(
        continuum_node, "_load_continuum_weights_in_place", lambda ps, *a, **k: None
    )
    received = {}

    def fake_residual_update(ps_xdt, img_xds, *args, **kwargs):
        received.update(kwargs)
        return pd.DataFrame({"imaging_weights_calculated": [0.0]})

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.residual_update_continuum_single_field",
        fake_residual_update,
    )
    params = _weight_node_params()
    params.update(
        make_primary_beam_taylor=False,
        image_store="image.zarr",
        weight_memory_mode="in_place",
        weight_cache_is_active=True,
        imager="continuum_single_field",
        data_group={"correlated_data": "VISIBILITY"},
        gridder=gridder,
    )

    graph_map.make_graph_node_task(
        continuum_node.residual_update_continuum_single_field
    )(params)

    assert received["gridder"] == gridder


def test_append_preparation_normalizes_by_the_gridder_of_its_parameters(
    monkeypatch,
):
    """The append node's parameters carry the gridder: the reduced products of
    the direct Fourier transform are divided by their normalization, without a
    kernel or an inverse FFT."""
    image = make_runaway_taylor_image()
    dft = importlib.import_module(
        "astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform"
    )
    kernel = importlib.import_module(
        "astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term"
    )

    def no_kernel(*args, **kwargs):
        raise AssertionError("the direct Fourier transform needs no kernel")

    class Normalized(Exception):
        pass

    def normalize(img_xds, image_data_group_name, uv_sampling=False):
        assert img_xds is image
        assert (image_data_group_name, uv_sampling) == ("residual", False)
        raise Normalized

    monkeypatch.setattr(kernel, "make_gridding_kernel", no_kernel)
    monkeypatch.setattr(dft, "normalize_dft_image", normalize)
    with pytest.raises(Normalized):
        continuum_node._prepare_continuum_image(
            image,
            {
                "image_params": {"n_taylor_terms": 2, "reference_frequency": 1e9},
                "imager": "continuum_single_field",
                "gridder": "direct_fourier_transform",
                "input_checked": True,
            },
            initialize_static_products=True,
        )


@pytest.mark.parametrize(
    "polarization,stokes",
    [(["XX", "YY"], ["I", "Q"]), (["XX", "XY", "YX", "YY"], ["I", "Q", "U", "V"])],
)
def test_kept_mfs_normalizations_stay_in_the_correlation_basis(polarization, stokes):
    """The append preparation turns the reduced MFS image to Stokes but leaves
    the normalizations of the kept uv grids as the gridder made them, the sums
    of each correlation."""
    image_params = {
        "image_size": IMAGE_SIZE,
        "cell_size": CELL_SIZE,
        "phase_direction": np.array([1.0, 0.5]),
        "time_coords": [0],
        "polarization_coords": stokes,
        "fft_padding": 1.2,
        "n_taylor_terms": 1,
        "reference_frequency": FREQUENCY,
    }
    beam_params = {"effective_dish_diameter": 10.7, "blockage_diameter": 0.75}
    keep = ["visibility", "uv_sampling"]
    img_xds = _empty_image(polarization)
    residual_update_continuum_single_field(
        _point_source_processing_set("base", polarization=polarization),
        img_xds,
        image_params,
        {"weighting": "natural"},
        imager="continuum_single_field",
        primary_beam_params=beam_params,
        processing_set_data_group_name="base",
        single_precision_image=False,
        fft_backend="scipy",
        image_data_variables_keep=keep,
    )
    names = ("VISIBILITY_NORMALIZATION", "UV_SAMPLING_NORMALIZATION")
    made = {name: img_xds[name].values.copy() for name in names}
    continuum_node._prepare_continuum_image(
        img_xds,
        {
            "image_params": image_params,
            "imager": "continuum_single_field",
            "primary_beam_params": beam_params,
            "image_data_variables_keep": keep,
            "single_precision_image": False,
            "fft_backend": "scipy",
        },
        initialize_static_products=True,
        input_checked=True,
    )
    assert list(img_xds.polarization.values) == stokes
    assert "VISIBILITY" in img_xds and "UV_SAMPLING" in img_xds
    for name in names:
        np.testing.assert_array_equal(img_xds[name], made[name])


@pytest.mark.parametrize("spectral", [False, True])
def test_weight_density_node_returns_valid_reducer_leaf(monkeypatch, spectral):
    """The first weighting node packages density products and timings."""
    monkeypatch.setattr("xradio.image.make_empty_sky_image", _empty_weight_image)
    load_kwargs = {}

    def fake_load(*args, **kwargs):
        load_kwargs.update(kwargs)
        return {"ms": xr.Dataset()}

    load_module = importlib.import_module("xradio.measurement_set.load_processing_set")
    monkeypatch.setattr(load_module, "load_processing_set", fake_load)

    def fake_grid(ps_xdt, image, params, **kwargs):
        return xr.Dataset(
            {
                "WEIGHT_DENSITY_GRID": (
                    ("frequency", "weight_polarization", "u", "v"),
                    np.ones((1, 1, 2, 2)),
                ),
                "SUM_WEIGHT": (
                    ("frequency", "weight_polarization"),
                    np.ones((1, 1)),
                ),
            },
            coords={"frequency": [1.05e9]},
        )

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights."
        "grid_imaging_weight_density_continuum",
        fake_grid,
    )
    params = _weight_node_params()
    if spectral:
        params["imaging_weights_params"].update(
            weighting_scope="global", spectral_weighting="relative_error"
        )
    params.update(
        input_data=None,
        data_group={"correlated_data": "VISIBILITY"},
        io_engine="xradio",
    )
    result = continuum_node.grid_imaging_weight_density_continuum_node(**params)
    assert result["task_id"] == 4
    assert load_kwargs["drop_variables"] == ["VISIBILITY"]
    assert set(result["weight_density"]) == {"WEIGHT_DENSITY_GRID", "SUM_WEIGHT"}
    assert result["timing_node_tasks"].iloc[0].n_frequency_channels == 1
    assert {
        "start_unixtime",
        "hostname",
        "process_pid",
        "thread_native_id",
        "worker_name",
    } <= set(result["timing_node_tasks"])


def test_weight_degrid_node_extracts_only_registered_weight_arrays(monkeypatch):
    """The second weighting node returns lightweight per-child weight caches."""
    monkeypatch.setattr("xradio.image.make_empty_sky_image", _empty_weight_image)
    load_kwargs = {}

    def fake_load(*args, **kwargs):
        load_kwargs.update(kwargs)
        return {"ms": xr.Dataset()}

    load_module = importlib.import_module("xradio.measurement_set.load_processing_set")
    monkeypatch.setattr(load_module, "load_processing_set", fake_load)
    weight = xr.DataArray(
        np.ones((1, 1, 2, 2)),
        dims=("time", "baseline", "frequency", "polarization"),
        attrs={"units": "arbitrary"},
    )
    child = xr.Dataset(
        {"WEIGHT_IMAGING": weight},
        attrs={"data_groups": {"base": {"weight_imaging": "WEIGHT_IMAGING"}}},
    )
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights."
        "degrid_imaging_weights_continuum",
        lambda ps, *args, **kwargs: ps.update({"ms": child}),
    )
    params = _weight_node_params()
    params["global_weighting_xds"] = xr.Dataset()
    params["weight_memory_mode"] = "in_memory"
    params["image_store"] = "unused-image"
    params["input_data"] = None
    params["data_group"] = {"correlated_data": "VISIBILITY"}
    params["io_engine"] = "xradio"
    result = continuum_node.degrid_imaging_weights_continuum_node(**params)
    cached = result["weight_datasets"]["ms"]
    assert load_kwargs["drop_variables"] == ["VISIBILITY"]
    assert set(cached) == {"WEIGHT_IMAGING"}
    assert cached.WEIGHT_IMAGING.attrs["units"] == "arbitrary"
    assert result["timing_node_tasks"].iloc[0].n_processing_set_children == 1
    assert {
        "start_unixtime",
        "hostname",
        "process_pid",
        "thread_native_id",
        "worker_name",
    } <= set(result["timing_node_tasks"])


@pytest.mark.parametrize("method", ["briggs", "uniform"])
def test_global_spectral_degrid_reads_data_and_returns_sums(monkeypatch, method):
    monkeypatch.setattr("xradio.image.make_empty_sky_image", _empty_weight_image)
    dims = ("time", "baseline_id", "frequency", "polarization")
    shape = (1, 2, 2, 2)
    group = {"weight": "W", "flag": "F", "correlated_data": "V", "weight_imaging": "WI"}
    ms = xr.Dataset(
        {
            "W": (dims, np.full(shape, 2.0)),
            "F": (dims, np.zeros(shape, bool)),
            "V": (dims, np.full(shape, 3j)),
            "WI": (dims, np.full(shape, 0.5)),
        },
        coords={
            "baseline_antenna1_name": ("baseline_id", ["A", "B"]),
            "baseline_antenna2_name": ("baseline_id", ["A", "C"]),
        },
        attrs={"data_groups": {"base": group}},
    )
    reads = []

    def load(*args, load_correlated_data, **kwargs):
        reads.append(load_correlated_data)
        return {"ms": ms}

    monkeypatch.setattr(continuum_node, "load_task_visibilities", load)
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights."
        "degrid_imaging_weights_continuum",
        lambda *args, **kwargs: None,
    )
    params = _weight_node_params()
    params.update(
        imaging_weights_params={
            "weighting": method,
            "weighting_scope": "global",
            "spectral_weighting": "relative_error",
        },
        global_weighting_xds=xr.Dataset(),
        weight_memory_mode="in_memory",
        image_store="unused",
        input_checked=True,
    )
    result = continuum_node.degrid_imaging_weights_continuum_node(**params)
    assert reads == [True]
    np.testing.assert_array_equal(result["power_sums"]["ms"], [4, 8, 72, 2])
    assert set(result["weight_datasets"]["ms"]) == {"WI"}


def test_weight_degrid_node_writes_in_place_and_returns_no_array_cache(monkeypatch):
    """In-place global weighting writes locally and keeps the graph result small."""
    monkeypatch.setattr("xradio.image.make_empty_sky_image", _empty_weight_image)
    child = xr.Dataset(
        {
            "WEIGHT_IMAGING": xr.DataArray(
                np.ones((1, 1, 2, 2)),
                dims=("time", "baseline", "frequency", "polarization"),
            )
        },
        attrs={"data_groups": {"base": {"weight_imaging": "WEIGHT_IMAGING"}}},
    )
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights."
        "degrid_imaging_weights_continuum",
        lambda ps, *args, **kwargs: ps.update({"ms": child}),
    )
    written = {}
    monkeypatch.setattr(
        continuum_node,
        "_write_continuum_weights_in_place",
        lambda ps_xdt, ps_store, io_engine, persisted_imaging_weights=None: (
            written.update(processing_set=ps_xdt, store=ps_store)
        ),
    )
    params = _weight_node_params()
    params.update(global_weighting_xds=xr.Dataset(), image_store="image.zarr")

    result = continuum_node.degrid_imaging_weights_continuum_node(**params)

    assert result["weight_datasets"] == {}
    assert written == {"processing_set": {"ms": child}, "store": "image.zarr"}
    assert result["timing_node_tasks"].iloc[0].n_processing_set_children == 1


def test_model_update_passes_the_per_plane_limits_to_the_deconvolver(monkeypatch):
    import astroviper.processing_functions.imaging.model_update.deconvolve as deconvolve
    import astroviper.processing_functions.imaging.utils as imaging_utils

    dims = ("time", "taylor_term", "polarization", "l", "m")
    image = xr.Dataset(
        {
            "SKY_RESIDUAL": (dims, np.ones((1, 1, 1, 3, 3))),
            "SKY_MODEL": (dims, np.zeros((1, 1, 1, 3, 3))),
            "POINT_SPREAD_FUNCTION": (
                ("time", "psf_taylor_order", "polarization", "l", "m"),
                np.ones((1, 1, 1, 3, 3)),
            ),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                ("time", "polarization"),
                np.zeros((1, 1)),
            ),
        },
        attrs={
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                },
                "model": {"sky": "SKY_MODEL"},
            }
        },
    )
    params = {
        "max_iter": 17,
        "max_cycles": 3,
        "max_iter_per_cycle": 5,
        "threshold": 0.01,
        "gain": 0.1,
        "psf_sidelobe_factor": 1.5,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    controller = imaging_utils.make_cycle_control_state(**params)
    iterations = np.array([[[4]]], dtype=np.int64)
    thresholds = np.array([[[0.125]]])

    def controls(controller_arg, residual_imaging_dict):
        assert controller_arg is controller
        # controls use the refreshed residual
        assert residual_imaging_dict is not None
        return iterations, thresholds

    class ReachedBackend(Exception):
        pass

    def backend(image_arg, deconvolve_params, **kwargs):
        assert deconvolve_params["max_iter"] == 17
        assert deconvolve_params["max_cycles"] == 3
        np.testing.assert_array_equal(
            deconvolve_params["max_iter_per_cycle_updated"], iterations
        )
        np.testing.assert_array_equal(
            deconvolve_params["threshold_per_cycle"], thresholds
        )
        assert not {
            "niter",
            "cycleniter",
            "cyclethreshold",
            "niter_per_plane",
            "cyclethreshold_per_plane",
        }.intersection(deconvolve_params)
        assert image_arg.sizes["frequency"] == 1
        raise ReachedBackend

    monkeypatch.setattr(imaging_utils, "get_per_cycle_limits", controls)
    monkeypatch.setattr(deconvolve, "deconvolve", backend)
    with pytest.raises(ReachedBackend):
        continuum_node.model_update_continuum_single_field(
            {"image": image},
            {
                "cycle_control_params": params,
                "cycle_control_state": controller,
            },
        )
    assert params["max_iter_per_cycle"] == 5


@pytest.mark.parametrize("deconvolver", ["hogbom", "mtmfs"])
def test_continuum_node_updates_controller_and_cumulative_flux(
    monkeypatch, deconvolver
):
    """Both backends add to a copy of the previous model in place, as the cube
    does, and report its cumulative fluxes, which are booked unchanged."""
    from astroviper.processing_functions.imaging.utils import (
        StopCode,
        make_cycle_control_state,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_CONTINUE,
        MODEL_UPDATE_CONTINUE,
        MODEL_UPDATE_MAX_ITER_PER_CYCLE,
    )

    dims = ("time", "taylor_term", "polarization", "l", "m")
    image = xr.Dataset(
        {
            "SKY_RESIDUAL": (dims, np.ones((1, 2, 2, 4, 4))),
            "POINT_SPREAD_FUNCTION": (
                ("time", "psf_taylor_order", "polarization", "l", "m"),
                np.ones((1, 3, 2, 4, 4)),
            ),
            "PRIMARY_BEAM": (("l", "m"), np.ones((4, 4))),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                ("time", "polarization"),
                [[0.1, 0.2]],
            ),
        },
        coords={
            "time": [0.0],
            "taylor_term": [0, 1],
            "psf_taylor_order": [0, 1, 2],
            "polarization": ["I", "Q"],
            "l": np.arange(4),
            "m": np.arange(4),
        },
        attrs={
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "point_spread_function": "POINT_SPREAD_FUNCTION",
                    "primary_beam": "PRIMARY_BEAM",
                }
            }
        },
    )
    # Each backend gets products for its supported Taylor order. The MT-MFS
    # PSF moments have a positive definite Taylor Hessian.
    image.POINT_SPREAD_FUNCTION.loc[{"psf_taylor_order": 1}] = 0.0
    image.POINT_SPREAD_FUNCTION.loc[{"psf_taylor_order": 2}] = 0.25
    if deconvolver == "hogbom":
        image = image.isel(taylor_term=slice(1), psf_taylor_order=slice(1))
    params = {
        "max_iter": 10,
        "max_cycles": 3,
        "threshold": 0.0,
        "gain": 0.1,
        "max_iter_per_cycle": 2,
        "psf_sidelobe_factor": 1.0,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
        "primary_beam_limit": 0.2,
    }
    controller = make_cycle_control_state(
        **{key: value for key, value in params.items() if key != "primary_beam_limit"}
    )
    previous_model = xr.Dataset({"SKY_MODEL": xr.zeros_like(image.SKY_RESIDUAL)})
    previous_model.SKY_MODEL.loc[{"taylor_term": 0, "polarization": "I"}] = 2.0
    previous_model.SKY_MODEL.loc[{"taylor_term": 0, "polarization": "Q"}] = 3.0

    def native_backend(image_arg, selected_deconvolver, controls, **kwargs):
        assert selected_deconvolver == deconvolver
        assert controls["max_iter_per_cycle_updated"].shape == (1, 1, 2)
        assert controls["threshold_per_cycle"].shape == (1, 1, 2)
        xr.testing.assert_identical(image_arg.SKY_MODEL, previous_model.SKY_MODEL)
        model = image_arg.SKY_MODEL.values
        assert not np.shares_memory(model, previous_model.SKY_MODEL.values)
        start_flux = model[0, 0].sum(axis=(-2, -1))
        model[0, 0] += 1.0
        if deconvolver == "mtmfs":
            model[0, 1] -= 0.25
        result = {}
        for pol, iterations in enumerate((1, 2)):
            add_to_imaging_dict(
                result,
                {
                    "iter_done": iterations,
                    "peakres": 0.5,
                    "masksum": 16,
                    "start_model_flux": float(start_flux[pol]),
                    "model_flux": float(model[0, 0, pol].sum()),
                    "model_flux_positive": float(model[0, 0, pol].sum()),
                    "model_flux_negative": 0.0,
                    "max_psf_sidelobe": 0.1 * (pol + 1),
                    "stop_code": StopCode(
                        imaging=IMAGING_CONTINUE,
                        model_update=MODEL_UPDATE_MAX_ITER_PER_CYCLE,
                    ),
                    "stop_description": "Reached max_iter_per_cycle",
                    "scales": np.asarray([0.0]),
                    "hessian_condition_number": np.asarray([2.0 + pol]),
                },
                time=0,
                pol=pol,
                chan=0,
            )
        return result, pd.DataFrame({"T_mtmfs": [0.25]})

    monkeypatch.setattr(
        model_update, "model_update_continuum_single_field", native_backend
    )
    result = continuum_node.model_update_continuum_single_field(
        {"image": image},
        {
            "cycle_control_state": controller,
            "deconvolver": deconvolver,
            "cycle_control_params": params,
            "is_first_cycle": False,
            "model_xds": previous_model,
        },
    )

    assert not result["residual_converged"]
    # The model update is booked, not tested: the stop code is that of the
    # check on the refreshed residual, the model update codes are per plane.
    assert result["stopcode"] == StopCode(
        imaging=IMAGING_CONTINUE,
        model_update=MODEL_UPDATE_CONTINUE,
    )
    assert result["stopdesc"] == "Continue imaging cycles"
    assert controller["total_iter_done"] == 3
    assert controller["cycles_done"] == 1
    assert controller["max_cycles"] == 2
    np.testing.assert_array_equal(controller["max_iter_remaining"][0, 0], [9, 8])
    np.testing.assert_array_equal(
        controller["stop_code_model_update"][0, 0],
        [MODEL_UPDATE_MAX_ITER_PER_CYCLE, MODEL_UPDATE_MAX_ITER_PER_CYCLE],
    )
    assert result["timing_model_update"].loc[0, "T_mtmfs"] == pytest.approx(0.25)
    assert len(result["deconvolution"]) == 2
    for pol, fields in enumerate(result["deconvolution"].values()):
        assert fields["stop_code"].model_update == MODEL_UPDATE_MAX_ITER_PER_CYCLE
        assert np.isfinite(fields["hessian_condition_number"]).all()
        previous_flux = 16.0 * (pol + 2)
        assert fields["start_model_flux"] == [previous_flux]
        # the fluxes of the previous model plus 1 per Taylor-0 pixel, and the
        # residual statistics and times of the cycle
        assert fields["model_flux"] == [previous_flux + 16.0]
        assert fields["model_flux_positive"] == [previous_flux + 16.0]
        assert fields["model_flux_negative"] == [0.0]
        assert fields["start_rms_in_mask"] == [1.0]
        assert fields["t_model_update"][0] > 0
    increment = (result["image"].SKY_MODEL - previous_model.SKY_MODEL).values
    np.testing.assert_array_equal(increment[0, 0], 1.0)
    if deconvolver == "mtmfs":
        np.testing.assert_array_equal(increment[0, 1], -0.25)


@pytest.mark.parametrize(
    "max_iter_divergence,iterations,diverged_model_updates",
    [(1, 7, 1), (-1, 50, 0)],
)
def test_native_mtmfs_node_books_a_diverged_model_update(
    max_iter_divergence, iterations, diverged_model_updates
):
    """A plane the MT-MFS divergence test stops is booked as diverged."""
    from astroviper.processing_functions.imaging.utils import (
        StopCode,
        make_cycle_control_state,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_CONTINUE,
        MODEL_UPDATE_CONTINUE,
        MODEL_UPDATE_DIVERGENCE,
        MODEL_UPDATE_MAX_ITER_PER_CYCLE,
    )

    params = {
        "max_iter": 100,
        "max_cycles": 3,
        "threshold": 0.0,
        "gain": 0.1,
        "max_iter_per_cycle": 50,
        "psf_sidelobe_factor": 1.0,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    controller = make_cycle_control_state(**params)
    result = continuum_node.model_update_continuum_single_field(
        {"image": make_runaway_taylor_image()},
        {
            "cycle_control_state": controller,
            "deconvolver": "mtmfs",
            "cycle_control_params": {
                **params,
                "max_iter_divergence": max_iter_divergence,
            },
        },
    )

    stop_code = (
        MODEL_UPDATE_DIVERGENCE
        if diverged_model_updates
        else MODEL_UPDATE_MAX_ITER_PER_CYCLE
    )
    (fields,) = result["deconvolution"].values()
    assert fields["iter_done"] == [iterations]
    assert fields["stop_code"].model_update == stop_code
    assert result["stopcode"] == StopCode(
        imaging=IMAGING_CONTINUE,
        model_update=MODEL_UPDATE_CONTINUE,
    )
    assert not result["residual_converged"]
    assert controller["total_iter_done"] == iterations
    assert controller["stop_code_model_update"][0, 0, 0] == stop_code
    assert controller["diverged_model_updates"][0, 0, 0] == diverged_model_updates


@pytest.mark.parametrize(
    "mvc_model_update_approximation",
    ["local_beam_moments", "channel_psf"],
)
def test_mvc_stops_when_exact_taylor_zero_residual_grows_threefold(
    monkeypatch, mvc_model_update_approximation
):
    """Both MVC Hessian approximations stop before another runaway update.

    The first append establishes the exact Taylor-zero residual peak. The
    second represents the following map/reduce residual refresh and raises it
    by a factor of 3.1. The append returns stop code 5 without invoking the
    model-update kernel again, and emits the required unusable-image warning.
    """
    from astroviper.processing_functions.imaging.utils import (
        StopCode,
        make_cycle_control_state,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_DIVERGENCE,
        MODEL_UPDATE_CONTINUE,
    )

    params = {
        "max_iter": 100,
        "max_cycles": -1,
        "threshold": 0.0,
        "gain": 0.1,
        "max_iter_per_cycle": 1,
        "psf_sidelobe_factor": 1.0,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    controller = make_cycle_control_state(**params)
    backend_calls = 0

    def backend(image, deconvolver, controls, **kwargs):
        nonlocal backend_calls
        backend_calls += 1
        result = {}
        add_to_imaging_dict(
            result,
            {
                "iter_done": 1,
                "peakres": 0.5,
                "masksum": image.sizes["l"] * image.sizes["m"],
                "stop_code": StopCode(0, 1),
            },
            time=0,
            pol=0,
            chan=0,
        )
        image["SKY_MODEL"] = xr.zeros_like(image.SKY_RESIDUAL)
        return result, None

    warnings = []
    monkeypatch.setattr(model_update, "model_update_continuum_single_field", backend)
    monkeypatch.setattr("toolviper.utils.logger.warning", warnings.append)
    common = {
        "imager": "continuum_mvc_single_field",
        "imager_params": {
            "mvc_model_update_approximation": mvc_model_update_approximation
        },
        "cycle_control_state": controller,
        "deconvolver": "mtmfs",
        "cycle_control_params": params,
    }
    first_image = make_runaway_taylor_image()
    first = continuum_node.model_update_continuum_single_field(
        {"image": first_image}, common
    )
    second_image = make_runaway_taylor_image()
    second_image["SKY_RESIDUAL"] *= 3.1
    second = continuum_node.model_update_continuum_single_field(
        {"image": second_image},
        {**common, "is_first_cycle": False, "deconvolution": first["deconvolution"]},
    )

    assert backend_calls == 1
    assert second["residual_converged"]
    assert second["stopcode"] == StopCode(IMAGING_DIVERGENCE, MODEL_UPDATE_CONTINUE)
    assert controller["refreshed_residual_divergence_stopped"][0, 0, 0]
    assert any("not scientifically usable" in warning for warning in warnings)


@pytest.mark.parametrize("primary_beam_limit", [0.0, 0.2])
def test_native_mtmfs_imaging_cycles_clean_what_the_stop_test_measures(
    primary_beam_limit,
):
    """A source where the primary beam is 0.15 is cleaned at a zero cutoff, and the
    imaging cycles end on the threshold; with primary_beam_limit 0.2 neither
    the stop test nor the model update sees it.

    Real node task, adapter and kernel. The residual update is made in the
    image domain, residual_k = dirty_k - sum_j psf_(k+j) * model_j (linear
    convolutions), so a model update without iterations leaves the residual
    as it was. max_cycles is -1; the test stops after 30 imaging cycles,
    where the distributed application would go on.
    """
    from scipy.signal import fftconvolve

    from astroviper.processing_functions.imaging.utils import make_cycle_control_state
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_THRESHOLD,
    )

    n, centre, outer = 64, 32, (32, 57)

    def gaussian(size, middle, fwhm):
        yy, xx = np.indices((size, size))
        r2 = (yy - middle) ** 2 + (xx - middle) ** 2
        return np.exp(-4 * np.log(2) * r2 / fwhm**2)

    primary_beam = gaussian(n, centre, 30.0)
    psf_orders = (1.0, 0.1, 0.5)
    psf_big = gaussian(2 * n, n, 3.0)

    def convolve(image, order):
        full = fftconvolve(image, psf_orders[order] * psf_big, mode="full")
        return full[n : 2 * n, n : 2 * n]

    sky = np.zeros((n, n))
    sky[centre, centre] = 1.0
    sky[outer] = 0.5  # apparent flux, flat spectrum
    dirty = np.stack([convolve(sky, 0), convolve(sky, 1)])
    dims = ("time", "taylor_term", "polarization", "l", "m")
    psf = np.stack([order * gaussian(n, centre, 3.0) for order in psf_orders])

    def image(residual):
        return xr.Dataset(
            {
                "SKY_RESIDUAL": (dims, residual[None, :, None].copy()),
                "POINT_SPREAD_FUNCTION": (
                    ("time", "psf_taylor_order", "polarization", "l", "m"),
                    psf[None, :, None],
                ),
                "PRIMARY_BEAM": (("l", "m"), primary_beam),
                "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                    ("time", "polarization"),
                    [[0.2]],
                ),
            },
            coords={
                "time": [0.0],
                "taylor_term": [0, 1],
                "psf_taylor_order": [0, 1, 2],
                "polarization": ["I"],
                "l": np.arange(n),
                "m": np.arange(n),
            },
            attrs={
                "data_groups": {
                    "residual": {
                        "sky": "SKY_RESIDUAL",
                        "point_spread_function": "POINT_SPREAD_FUNCTION",
                        "primary_beam": "PRIMARY_BEAM",
                    }
                }
            },
        )

    params = {
        "max_iter": 1000,
        "max_cycles": -1,
        "threshold": 0.05,
        "gain": 0.1,
        "max_iter_per_cycle": -1,
        "psf_sidelobe_factor": 1.0,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    controller = make_cycle_control_state(**params)
    cycle_control_params = {**params, "scales": [0.0]}
    cycle_control_params["primary_beam_limit"] = primary_beam_limit
    model = np.zeros((2, n, n))
    residual = dirty
    deconvolution = None
    for _ in range(30):
        result = continuum_node.model_update_continuum_single_field(
            {"image": image(residual)},
            {
                "cycle_control_state": controller,
                "deconvolver": "mtmfs",
                "cycle_control_params": cycle_control_params,
                "deconvolution": deconvolution,
            },
        )
        if result["residual_converged"]:
            break
        deconvolution = result["deconvolution"]
        model += result["image"].SKY_MODEL.transpose(*dims).values[0, :, 0]
        residual = dirty - np.stack(
            [sum(convolve(model[j], k + j) for j in range(2)) for k in range(2)]
        )
    else:
        pytest.fail("The imaging cycles did not end within 30.")

    assert result["stopcode"].imaging == IMAGING_THRESHOLD
    level = params["threshold"] * (1 + controller["threshold_tolerance"])
    near_outer = (slice(outer[0] - 2, outer[0] + 3), slice(outer[1] - 2, outer[1] + 3))
    if primary_beam_limit == 0.0:
        assert primary_beam[outer] == pytest.approx(0.146, abs=1e-3)
        assert np.abs(residual[0]).max() <= level
        assert model[0][near_outer].sum() == pytest.approx(0.5, abs=level)
    else:
        assert np.abs(residual[0][primary_beam > 0.2]).max() <= level
        assert residual[0][outer] == pytest.approx(0.5, abs=0.01)
        np.testing.assert_array_equal(model[:, primary_beam <= 0.2], 0.0)
    assert model[0][centre, centre] == pytest.approx(1.0, abs=level)


@pytest.mark.parametrize(
    "asp_options", [True, False], ids=["asp_options_on", "asp_options_off"]
)
def test_asp_node_books_the_model_update_of_every_plane(asp_options):
    """The append node runs continuum Asp (real kernel) under the shared cycle
    control: the iterations and stop code of every (time, polarization) plane
    are booked with record_model_update, and the node stop code is that of
    the check on the refreshed residual."""
    from astroviper.processing_functions.imaging.utils import (
        StopCode,
        make_cycle_control_state,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_CONTINUE,
        MODEL_UPDATE_CONTINUE,
        MODEL_UPDATE_DIVERGENCE,
    )

    image, _, _ = make_single_term_continuum_image()
    params = {
        "max_iter": 100,
        "max_cycles": 3,
        "threshold": 0.0,
        "gain": 0.1,
        "max_iter_per_cycle": 40,
        "psf_sidelobe_factor": 1.0,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    controller = make_cycle_control_state(**params)
    result = continuum_node.model_update_continuum_single_field(
        {"image": image},
        {
            "cycle_control_state": controller,
            "deconvolver": "asp",
            "cycle_control_params": {
                **params,
                "asp_residual_components": asp_options,
                "asp_scale_significance": asp_options,
            },
        },
    )

    records = {
        (key.time, key.pol): fields for key, fields in result["deconvolution"].items()
    }
    assert sorted(records) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    iterations = np.array(
        [[records[(time, pol)]["iter_done"][-1] for pol in (0, 1)] for time in (0, 1)]
    )
    stop_codes = np.array(
        [
            [records[(time, pol)]["stop_code"].model_update for pol in (0, 1)]
            for time in (0, 1)
        ]
    )
    # Measured: every plane spends its 40 iterations (stop code 1).
    np.testing.assert_array_equal(iterations, 40)
    assert controller["total_iter_done"] == iterations.sum()
    assert controller["cycles_done"] == 1
    np.testing.assert_array_equal(
        controller["max_iter_remaining"][:, 0], 100 - iterations
    )
    np.testing.assert_array_equal(
        controller["stop_code_model_update"][:, 0], stop_codes
    )
    np.testing.assert_array_equal(
        controller["diverged_model_updates"][:, 0],
        (stop_codes == MODEL_UPDATE_DIVERGENCE).astype(int),
    )
    assert result["stopcode"] == StopCode(
        imaging=IMAGING_CONTINUE,
        model_update=MODEL_UPDATE_CONTINUE,
    )
    assert not result["residual_converged"]
    assert image.SKY_MODEL.dims == image.SKY_RESIDUAL.dims
    assert (image.SKY_MODEL.values.sum(axis=(-2, -1)) > 0).all()


@pytest.mark.parametrize(
    "max_iter_divergence,iterations,diverged_model_updates",
    [(1, 30, 1), (-1, 50, 0)],
)
def test_asp_node_books_a_diverged_model_update(
    max_iter_divergence, iterations, diverged_model_updates
):
    """A plane the Asp divergence test stops is booked as diverged."""
    from astroviper.processing_functions.imaging.utils import (
        StopCode,
        make_cycle_control_state,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_CONTINUE,
        MODEL_UPDATE_CONTINUE,
        MODEL_UPDATE_DIVERGENCE,
        MODEL_UPDATE_MAX_ITER_PER_CYCLE,
    )

    params = {
        "max_iter": 100,
        "max_cycles": 3,
        "threshold": 0.0,
        "gain": 0.1,
        "max_iter_per_cycle": 50,
        "psf_sidelobe_factor": 1.0,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    controller = make_cycle_control_state(**params)
    result = continuum_node.model_update_continuum_single_field(
        {"image": make_single_term_runaway_image()},
        {
            "cycle_control_state": controller,
            "deconvolver": "asp",
            "cycle_control_params": {
                **params,
                "max_iter_divergence": max_iter_divergence,
            },
        },
    )

    stop_code = (
        MODEL_UPDATE_DIVERGENCE
        if diverged_model_updates
        else MODEL_UPDATE_MAX_ITER_PER_CYCLE
    )
    (fields,) = result["deconvolution"].values()
    assert fields["iter_done"] == [iterations]
    assert fields["stop_code"].model_update == stop_code
    assert result["stopcode"] == StopCode(
        imaging=IMAGING_CONTINUE,
        model_update=MODEL_UPDATE_CONTINUE,
    )
    assert not result["residual_converged"]
    assert controller["total_iter_done"] == iterations
    assert controller["stop_code_model_update"][0, 0, 0] == stop_code
    assert controller["diverged_model_updates"][0, 0, 0] == diverged_model_updates


def test_later_mfs_cycle_predicts_with_all_accumulated_taylor_terms(monkeypatch):
    """Every Taylor increment reaches later-cycle MFS prediction unchanged."""
    previous = _model_dataset(0.0)
    previous.SKY_MODEL.loc[{"taylor_term": 0}] = 1.0
    previous.SKY_MODEL.loc[{"taylor_term": 1}] = 10.0
    increment = _model_dataset(0.0)
    increment.SKY_MODEL.loc[{"taylor_term": 0}] = 2.0
    increment.SKY_MODEL.loc[{"taylor_term": 1}] = 20.0
    predicted = xr.Dataset({"VISIBILITY_MODEL": ("marker", [1.0])})

    def prepare_model(model_xds, **kwargs):
        np.testing.assert_array_equal(model_xds.SKY_MODEL.isel(taylor_term=0), 3.0)
        np.testing.assert_array_equal(model_xds.SKY_MODEL.isel(taylor_term=1), 30.0)
        return predicted

    monkeypatch.setattr(
        imager_continuum_single_field,
        "prepare_model_uv_continuum_single_field",
        prepare_model,
    )
    accumulated, model_uv = continuum_node._prepare_post_update_continuum_model_state(
        increment,
        {
            "is_first_cycle": False,
            "model_xds": previous,
            "imager": "continuum_single_field",
            "image_params": {},
        },
        previous,
    )

    np.testing.assert_array_equal(accumulated.SKY_MODEL.isel(taylor_term=0), 3.0)
    np.testing.assert_array_equal(accumulated.SKY_MODEL.isel(taylor_term=1), 30.0)
    assert model_uv is predicted


def _with_single_term_psf(image):
    """Supply the valid single-term products required even when CLEAN stops."""
    image = image.isel(taylor_term=slice(1))
    image["POINT_SPREAD_FUNCTION"] = image.SKY_RESIDUAL.rename(
        {"taylor_term": "psf_taylor_order"}
    ).copy(deep=True)
    image["POINT_SPREAD_FUNCTION"].data[...] = 1.0
    image.attrs["data_groups"]["residual"]["point_spread_function"] = (
        "POINT_SPREAD_FUNCTION"
    )
    return image


def test_zero_max_iter_uses_current_controller_fields():
    from astroviper.processing_functions.imaging.utils import make_cycle_control_state

    image = _model_dataset(0.0).rename({"SKY_MODEL": "SKY_RESIDUAL"})
    image.attrs["data_groups"]["residual"] = {"sky": "SKY_RESIDUAL"}
    image["MAX_SIDELOBE_POINT_SPREAD_FUNCTION"] = (("time", "polarization"), [[0.1]])
    controller = make_cycle_control_state(max_iter=0)
    image = _with_single_term_psf(image)
    result = continuum_node.model_update_continuum_single_field(
        {"image": image},
        {"cycle_control_params": {"max_iter": 0}, "cycle_control_state": controller},
    )
    assert result["stopcode"].imaging == 1
    assert result["stopcode"].model_update == 0
    np.testing.assert_array_equal(controller["max_iter_remaining"], 0)


def test_refreshed_continuum_residual_can_stop_on_entropy(monkeypatch):
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_ENTROPY,
        ensure_planes,
        make_cycle_control_state,
    )

    rng = np.random.default_rng(20261013)
    residual = rng.standard_normal((1, 1, 1, 32, 32))
    image = xr.Dataset(
        {
            "SKY_RESIDUAL": (
                ("time", "taylor_term", "polarization", "l", "m"),
                residual,
            ),
            "PRIMARY_BEAM": (("l", "m"), np.ones((32, 32))),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                ("time", "polarization"),
                [[0.1]],
            ),
        },
        attrs={
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "primary_beam": "PRIMARY_BEAM",
                    "max_sidelobe_point_spread_function": (
                        "MAX_SIDELOBE_POINT_SPREAD_FUNCTION"
                    ),
                }
            }
        },
    )
    controller = make_cycle_control_state(max_iter=100, entropy_stop=True)
    ensure_planes(controller, 1, 1, 1)
    controller["max_entropy"][0, 0, 0] = 1.0e6

    def unexpected_update(*args, **kwargs):
        pytest.fail("An entropy-stopped residual must not run a model update")

    monkeypatch.setattr(
        model_update, "model_update_continuum_single_field", unexpected_update
    )
    image = _with_single_term_psf(image)
    result = continuum_node.model_update_continuum_single_field(
        {"image": image},
        {
            "cycle_control_state": controller,
            "cycle_control_params": {
                "max_iter": 100,
                "gain": 0.1,
                "primary_beam_limit": 0.2,
                "entropy_stop": True,
            },
        },
    )

    assert result["residual_converged"]
    assert result["stopcode"].imaging == IMAGING_ENTROPY
    assert controller["entropy_stopped"][0, 0, 0]
    fields = next(iter(result["residual_statistics"].values()))
    assert np.isfinite(fields["entropy"][0])
    assert np.isfinite(fields["residual_snr"][0])
    assert np.all(result["image"].SKY_MODEL.values == 0)


@pytest.mark.parametrize("legacy_cache", [False, True])
def test_continuum_transfer_preserves_arrays_metadata_and_nested_datasets(legacy_cache):
    import pickle

    image = _model_dataset(2.0)
    nested = _model_dataset(3.0)
    image.attrs["nested_dataset"] = nested
    original = image.copy(deep=True)
    array = image.SKY_MODEL.data
    _ = image.xr_img
    _ = nested.xr_img
    if legacy_cache:
        image._cache = {"xr_img": image.xr_img}
        nested._cache = {"xr_img": nested.xr_img}
    payload = {"image": image, "cache": [{0: (nested, image)}]}
    payload["alias"] = payload

    assert continuum_node.prepare_continuum_result_for_transfer(payload) is None

    assert image.SKY_MODEL.data is array
    assert not getattr(image, "_cache", None)
    assert not getattr(nested, "_cache", None)
    xr.testing.assert_equal(image, original)
    assert image.attrs["data_groups"] == original.attrs["data_groups"]
    assert image.attrs["nested_dataset"] is nested
    xr.testing.assert_identical(nested, original.attrs["nested_dataset"])
    restored = pickle.loads(pickle.dumps(payload))
    xr.testing.assert_equal(restored["image"], original)
    assert restored["image"].attrs["data_groups"] == original.attrs["data_groups"]
    xr.testing.assert_identical(
        restored["image"].attrs["nested_dataset"], original.attrs["nested_dataset"]
    )
    assert restored["alias"] is restored
    assert restored["cache"][0][0][1] is restored["image"]
    assert restored["image"].xr_img._xds is restored["image"]


@pytest.mark.parametrize(
    ("peak", "max_iter", "max_cycles", "masked", "reason"),
    [
        (0.05, 100, 3, False, "threshold"),
        (1.0, 0, 3, False, "iterations"),
        (1.0, 100, 0, False, "cycles"),
        (1.0, 100, 3, True, "mask"),
    ],
)
def test_refreshed_stop_skips_model_update_and_preserves_counters(
    monkeypatch, peak, max_iter, max_cycles, masked, reason
):
    """Verified stopping never runs CLEAN or charges a verification as an update."""
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_MAX_CYCLES,
        IMAGING_MAX_ITER,
        IMAGING_THRESHOLD,
        IMAGING_ZERO_MASK,
        make_cycle_control_state,
    )

    controller = make_cycle_control_state(
        max_iter=max_iter, max_cycles=max_cycles, threshold=0.1
    )
    image = xr.Dataset(
        {
            "SKY_RESIDUAL": (
                ("time", "taylor_term", "polarization", "l", "m"),
                np.full((1, 1, 1, 2, 2), peak),
            ),
            "PRIMARY_BEAM": (("l", "m"), np.ones((2, 2))),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (("time", "polarization"), [[0.1]]),
        },
        attrs={
            "data_groups": {
                "residual": {"sky": "SKY_RESIDUAL", "primary_beam": "PRIMARY_BEAM"}
            }
        },
    )
    if masked:
        image["MASK"] = (("l", "m"), np.zeros((2, 2), dtype=bool))
        image.attrs["data_groups"]["residual"]["mask"] = "MASK"

    def unexpected_update(*args, **kwargs):
        pytest.fail("A confirmed residual stop must not run a model update")

    monkeypatch.setattr(
        model_update, "model_update_continuum_single_field", unexpected_update
    )
    image = _with_single_term_psf(image)
    result = continuum_node.model_update_continuum_single_field(
        {"image": image},
        {
            "cycle_control_state": controller,
            "cycle_control_params": {
                "max_iter": max_iter,
                "primary_beam_limit": 0.2,
            },
        },
    )
    expected = {
        "threshold": IMAGING_THRESHOLD,
        "iterations": IMAGING_MAX_ITER,
        "cycles": IMAGING_MAX_CYCLES,
        "mask": IMAGING_ZERO_MASK,
    }[reason]
    assert result["residual_converged"]
    assert result["stopcode"].imaging == expected
    assert controller["total_iter_done"] == controller["cycles_done"] == 0
    assert controller["max_cycles"] == max_cycles
    assert np.all(controller["max_iter_remaining"] == max_iter)
    assert not result["deconvolution"]
    assert np.all(result["image"].SKY_MODEL.values == 0)


def test_model_update_constructs_controller_when_omitted():
    """A direct node call builds the documented continuum cycle controller."""
    image = xr.Dataset(
        {
            "SKY_RESIDUAL": (
                ("time", "taylor_term", "polarization", "l", "m"),
                np.ones((1, 1, 1, 2, 2)),
            ),
            "PRIMARY_BEAM": (("l", "m"), np.ones((2, 2))),
            "MAX_SIDELOBE_POINT_SPREAD_FUNCTION": (
                ("time", "polarization"),
                [[0.1]],
            ),
        },
        attrs={
            "data_groups": {
                "residual": {
                    "sky": "SKY_RESIDUAL",
                    "primary_beam": "PRIMARY_BEAM",
                }
            }
        },
    )
    params = {
        "max_iter": 0,
        "max_cycles": 2,
        "threshold": 0.0,
        "gain": 0.1,
        "psf_sidelobe_factor": 1.5,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
        "max_iter_per_cycle": 1,
    }

    image = _with_single_term_psf(image)
    result = continuum_node.model_update_continuum_single_field(
        {"image": image},
        {"cycle_control_params": params},
    )

    assert isinstance(result["cycle_control_state"], dict)
    assert result["cycle_control_state"]["max_cycles"] == 2
    assert result["residual_converged"]


def test_finalization_reuses_prepared_residual_without_another_transform(monkeypatch):
    from tests.unit.processing_functions.imaging.test_public_image_conventions import (
        image_case,
    )

    image, _, _ = image_case("mfs")
    model = image[["SKY_MODEL"]].copy(deep=True)
    original_residual = image.SKY_RESIDUAL.data

    def unexpected_prepare(*args, **kwargs):
        pytest.fail("A verified residual must not be transformed a second time")

    monkeypatch.setattr(continuum_node, "_prepare_continuum_image", unexpected_prepare)
    monkeypatch.setattr(
        continuum_node, "_prepare_cached_mfs_residual_grid", unexpected_prepare
    )
    result = continuum_node.continuum_finalize_node(
        {"image": image, "residual_converged": True},
        {
            "prepared_continuum_image": True,
            "imager": "continuum_single_field",
            "static_xds": xr.Dataset(),
            "model_xds": model,
            "restore": False,
        },
    )
    assert result["image"].SKY_RESIDUAL.data is not original_residual
    assert (
        result["image"].SKY_RESIDUAL.attrs["residual_representation"]
        == "coefficient_space"
    )
    np.testing.assert_allclose(
        result["image"].SKY_MODEL.values[:, 0], model.SKY_MODEL.values[:, 0] / 0.7
    )
    assert result["residual_converged"]


@pytest.mark.parametrize("mode", ["mfs", "mvc"])
@pytest.mark.parametrize(
    "restore,output",
    [
        (False, "both"),
        (True, "primary_beam_corrected"),
        (True, "apparent"),
        (True, "both"),
    ],
)
def test_finalization_retains_inputs_only_for_requested_apparent_restoration(
    monkeypatch, mode, restore, output
):
    """The final node converts principal residuals once and consumes temporary inputs."""
    from tests.unit.processing_functions.imaging.test_public_image_conventions import (
        image_case,
    )

    finalizer = importlib.import_module(
        "astroviper.processing_functions.imaging.imaging_conclude.finalize_image"
    )
    image, _, rho = image_case(mode)
    finalize = finalizer.finalize_image_products
    captured = []

    def record(*args, **kwargs):
        captured.append(kwargs["apparent_inputs"])
        return finalize(*args, **kwargs)

    monkeypatch.setattr(finalizer, "finalize_image_products", record)
    result = continuum_node.continuum_finalize_node(
        {"image": image, "residual_converged": True},
        {
            "imager": "continuum_single_field"
            if mode == "mfs"
            else "continuum_mvc_single_field",
            "prepared_continuum_image": True,
            "static_xds": xr.Dataset(),
            "model_xds": image[["SKY_MODEL"]].copy(deep=True),
            "restore": restore,
            "restoration_output": output,
            "continuum_mode": mode,
            "deconvolver": "mtmfs",
        },
    )["image"]
    np.testing.assert_allclose(result.SKY_RESIDUAL, rho)
    assert captured == ([{}] if restore and output in ("apparent", "both") else [None])
    assert ("SKY_RESTORED" in result) == (restore and output in ("apparent", "both"))


@pytest.mark.parametrize("fft_backend", [None, "numpy", "scipy", "pyfftw"])
def test_finalization_passes_its_fft_backend_to_restoration(monkeypatch, fft_backend):
    """The finalize node hands fft_backend to the restore, "scipy" without one."""
    image = _model_dataset(0.25).rename({"SKY_MODEL": "SKY_RESIDUAL"})
    image.attrs["data_groups"] = {"residual": {"sky": "SKY_RESIDUAL"}}
    received = {}

    def fake_restore(image, **kwargs):
        return pd.DataFrame({"T_restore": [0.0]})

    record_imager_method(
        monkeypatch,
        "continuum_single_field",
        "imaging_conclude",
        lambda image, **kwargs: received.update(kwargs),
        fake_restore,
    )
    params = {
        "imager": "continuum_single_field",
        "prepared_continuum_image": True,
        "static_xds": xr.Dataset(),
        "model_xds": _model_dataset(0.75),
        "restore": True,
        "deconvolver": "mtmfs",
    }
    if fft_backend is not None:
        params["fft_backend"] = fft_backend
    continuum_node.continuum_finalize_node(
        {"image": image, "residual_converged": True}, params
    )

    assert received["deconvolver"] == "mtmfs"
    assert received["fft_backend"] == (fft_backend or "scipy")


def _acceleration_image(seed, scale=1.0):
    """Residual Taylor stacks in ``[scale / 2, scale)`` on two polarization planes."""
    rng = np.random.default_rng(seed)
    return xr.Dataset(
        {
            "SKY_RESIDUAL": (
                ("time", "taylor_term", "polarization", "l", "m"),
                scale * rng.uniform(0.5, 1.0, (1, 2, 2, 4, 4)),
            ),
            "PRIMARY_BEAM": (
                ("time", "frequency", "polarization", "l", "m"),
                np.ones((1, 1, 2, 4, 4)),
            ),
        },
        attrs={"data_groups": {"residual": {"sky": "SKY_RESIDUAL"}}},
    )


def _stub_mvc_beam_diagnostic(monkeypatch):
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.imager_continuum_mvc_single_field."
        "fit_mvc_primary_beam_taylor",
        lambda image, **kwargs: xr.DataArray(0.0, name="PRIMARY_BEAM_TAYLOR"),
    )


def _run_accelerated_append(
    monkeypatch, input_params, seed=0, converged=False, scale=1.0
):
    """Run an MVC append whose model update adds ``z = r / 4`` to the model,
    with ``B z = z / 2``."""
    from astroviper.processing_functions.imaging.utils import (
        ensure_planes,
        make_cycle_control_state,
    )

    _stub_mvc_beam_diagnostic(monkeypatch)
    image = _acceleration_image(seed, scale)
    residual = image.SKY_RESIDUAL.copy(deep=True)
    controller = make_cycle_control_state(max_iter=100)
    ensure_planes(controller, 1, 1, 2)

    def fake_model_update(input_data, input_params, *, input_checked=False):
        assert input_checked is True
        image = input_data["image"]
        increment = (0.0 if converged else 0.25) * image.SKY_RESIDUAL
        previous = input_params.get("model_xds")
        # added to the previous model in place, as the model update does
        image["SKY_MODEL"] = (
            increment if previous is None else previous.SKY_MODEL + increment
        )
        image.SKY_RESIDUAL.values -= 0.5 * increment.values
        return {
            "image": image,
            "cycle_control_state": controller,
            "deconvolution": {},
            "residual_converged": converged,
            "timing_model_update": pd.DataFrame({"T_model_update": [0.0]}),
        }

    monkeypatch.setattr(
        continuum_node,
        "_prepare_continuum_image",
        lambda image, input_params, **kwargs: (xr.Dataset(), None),
    )
    monkeypatch.setattr(
        continuum_node, "model_update_continuum_single_field", fake_model_update
    )
    result = continuum_node.continuum_cycle_append_node(
        {"image": image}, {"imager": "continuum_mvc_single_field", **input_params}
    )
    return result, residual


@pytest.mark.parametrize("params", [{}, {"cycle_acceleration": "none"}])
def test_default_append_does_not_enter_cycle_acceleration(monkeypatch, params):
    """Without acceleration the next helper receives the model update's own image."""
    import astroviper.processing_functions.imaging.model_update.cycle_acceleration as acceleration

    def unexpected(*args, **kwargs):
        pytest.fail("The default imaging cycle must not run an acceleration")

    monkeypatch.setattr(
        continuum_node, "_accelerate_continuum_model_increment", unexpected
    )
    monkeypatch.setattr(acceleration, "conjugate_gradient_model_step", unexpected)
    monkeypatch.setattr(acceleration, "nesterov_momentum_model_step", unexpected)
    monkeypatch.setattr(
        continuum_node,
        "_prepare_continuum_image",
        lambda image, input_params, **kwargs: (xr.Dataset(), None),
    )
    monkeypatch.setattr(
        continuum_node,
        "model_update_continuum_single_field",
        lambda input_data, input_params, *, input_checked: {
            "image": input_data["image"],
            "timing_model_update": pd.DataFrame({"T_model_update": [0.0]}),
        },
    )
    captured = {}

    def prepare(
        model_update_xds, input_params, previous_model_xds=None, *, input_checked
    ):
        assert input_checked is True
        captured["model"] = model_update_xds
        captured["previous"] = previous_model_xds
        return xr.Dataset(), None

    monkeypatch.setattr(
        continuum_node, "_prepare_post_update_continuum_model_state", prepare
    )
    image = xr.Dataset()
    result = continuum_node.continuum_cycle_append_node(
        {"image": image}, {"is_first_cycle": False, "model_xds": xr.Dataset(), **params}
    )

    assert captured["model"] is image
    assert captured["previous"] is None
    assert "cycle_acceleration_state_xds" not in result
    assert list(result["timing_model_update"]) == [
        "T_model_update",
        "T_prepare_model_state",
    ]


def test_conjugate_gradient_append_accumulates_the_accelerated_step(monkeypatch):
    result, residual = _run_accelerated_append(
        monkeypatch, {"cycle_acceleration": "conjugate_gradient"}
    )

    # alpha = <r, z> / <z, B z> = 8, so the step is 8 z = 2 r.
    np.testing.assert_allclose(result["model_xds"].SKY_MODEL, 2.0 * residual)
    np.testing.assert_array_equal(result["model_xds"].PRIMARY_BEAM, 1.0)
    state = result["cycle_acceleration_state_xds"]
    assert state.attrs["cycle_acceleration"] == "conjugate_gradient"
    np.testing.assert_allclose(state.SKY_MODEL_DIRECTION, 0.25 * residual)
    np.testing.assert_allclose(state.SKY_MODEL_DIRECTION_CONVOLVED, 0.125 * residual)
    np.testing.assert_array_equal(state.SKY_RESIDUAL_PREVIOUS, residual)
    assert result["timing_model_update"].loc[0, "T_cycle_acceleration"] >= 0.0


def test_momentum_append_forwards_its_state_to_the_next_cycle(monkeypatch):
    """The first step is ``z``; the second uses ``min(0.2, 1 / 4) = 0.2``, so a
    dropped coefficient (default 0.5, ramp value 1 / 4) changes it."""
    params = {"cycle_acceleration": "nesterov_momentum", "momentum_coefficient": 0.2}
    first, residual = _run_accelerated_append(monkeypatch, params)
    np.testing.assert_allclose(first["model_xds"].SKY_MODEL, 0.25 * residual)

    second, residual_next = _run_accelerated_append(
        monkeypatch,
        {
            **params,
            "is_first_cycle": False,
            "model_xds": first["model_xds"],
            "cycle_acceleration_state_xds": first["cycle_acceleration_state_xds"],
        },
        seed=1,
        scale=0.5,
    )
    increment = 0.25 * residual_next
    momentum = 0.2 * 0.25 * residual + increment
    np.testing.assert_allclose(
        second["cycle_acceleration_state_xds"].SKY_MODEL_MOMENTUM, momentum
    )
    np.testing.assert_array_equal(
        second["cycle_acceleration_state_xds"].MOMENTUM_CYCLES, 2
    )
    np.testing.assert_allclose(
        second["model_xds"].SKY_MODEL,
        first["model_xds"].SKY_MODEL + increment + 0.2 * momentum,
    )
    # The momentum tests see the residual before the model update.
    for result, before in ((first, residual), (second, residual_next)):
        np.testing.assert_allclose(
            result["cycle_acceleration_state_xds"].SKY_RESIDUAL_PREVIOUS_NORM,
            np.sqrt((before**2).sum(("taylor_term", "l", "m"))),
            rtol=1e-12,
        )


@pytest.mark.parametrize("cycle_acceleration", ["CG", "Nesterov_Momentum", ""])
def test_append_refuses_an_unknown_cycle_acceleration(monkeypatch, cycle_acceleration):
    """Only the exact names select an acceleration; nothing falls back to momentum."""
    with pytest.raises(ValueError, match="cycle_acceleration must be"):
        _run_accelerated_append(
            monkeypatch,
            {"cycle_acceleration": cycle_acceleration, "momentum_coefficient": 0.5},
        )


def test_converged_appends_take_no_accelerated_step(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("A converged imaging cycle must not take an accelerated step")

    monkeypatch.setattr(
        continuum_node, "_accelerate_continuum_model_increment", unexpected
    )
    previous = _acceleration_image(9).rename(SKY_RESIDUAL="SKY_MODEL")
    later, _ = _run_accelerated_append(
        monkeypatch,
        {
            "cycle_acceleration": "conjugate_gradient",
            "is_first_cycle": False,
            "model_xds": previous,
            "cycle_acceleration_state_xds": xr.Dataset(),
        },
        converged=True,
    )
    assert later["model_xds"] is previous
    assert "cycle_acceleration_state_xds" not in later

    first, _ = _run_accelerated_append(
        monkeypatch,
        {"cycle_acceleration": "nesterov_momentum", "momentum_coefficient": 0.5},
        converged=True,
    )
    np.testing.assert_array_equal(first["model_xds"].SKY_MODEL, 0.0)
    assert "cycle_acceleration_state_xds" not in first


@pytest.mark.parametrize(
    "cycle_acceleration,expected",
    [
        ("conjugate_gradient", [True, False, False, True]),
        ("nesterov_momentum", [True, True, False, True]),
    ],
)
def test_plain_step_planes_follow_the_stop_test_after_the_model_update(
    monkeypatch, cycle_acceleration, expected
):
    """Threshold, budget and continuing planes map onto the plain-step rule;
    a continuing plane whose residual entropy is followed takes plain steps.
    The stop test is made on the deconvolver's residual (``peakres`` 0.101
    is within ``threshold_tolerance`` of 0.1) and changes neither the
    controller nor the history."""
    import copy

    import astroviper.processing_functions.imaging.model_update.cycle_acceleration as acceleration
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_CONTINUE,
        ensure_planes,
        make_cycle_control_state,
    )

    controller = make_cycle_control_state(max_iter=100, threshold=0.1)
    ensure_planes(controller, 1, 1, 4)
    controller["max_iter_remaining"][0, 0, 1] = 0
    controller["max_entropy"][0, 0, 3] = 1.0
    deconvolution = {}
    for pol, peak in enumerate((0.101, 0.5, 0.5, 0.5)):
        add_to_imaging_dict(
            deconvolution,
            {"iter_done": 1, "peakres": peak, "masksum": 16},
            time=0,
            pol=pol,
            chan=0,
        )
    controller_before = copy.deepcopy(controller)
    deconvolution_before = copy.deepcopy(deconvolution)
    captured = {}

    def step(*args, plain_step_planes, cycle_acceleration_state_xds, **kwargs):
        captured["planes"] = plain_step_planes
        return args[-1], xr.Dataset()

    monkeypatch.setattr(acceleration, "conjugate_gradient_model_step", step)
    monkeypatch.setattr(acceleration, "nesterov_momentum_model_step", step)
    image = _acceleration_image(0).isel(polarization=[0, 1, 1, 0])
    image["SKY_MODEL"] = image.SKY_RESIDUAL
    continuum_node._accelerate_continuum_model_increment(
        image,
        image.SKY_RESIDUAL,
        controller,
        deconvolution,
        {"cycle_acceleration": cycle_acceleration, "momentum_coefficient": 0.5},
    )
    assert captured["planes"].dims == ("time", "polarization")
    np.testing.assert_array_equal(captured["planes"], [expected])
    np.testing.assert_array_equal(controller["stop_code_imaging"], IMAGING_CONTINUE)
    for name, value in controller_before.items():
        np.testing.assert_equal(controller[name], value)
    assert deconvolution == deconvolution_before


@pytest.mark.parametrize(
    "cycle_acceleration,expected",
    [("conjugate_gradient", [True, False]), ("nesterov_momentum", [True, True])],
)
def test_plain_step_planes_follow_the_residual_the_model_update_ends_with(
    monkeypatch, cycle_acceleration, expected
):
    """Through the real model update, which books it with
    ``record_model_update``: the check before it lets both planes continue;
    the model update brings Stokes I to 0.101 (threshold 0.1) and uses up
    Q's ``max_iter``. The controller keeps the codes of the check before."""
    _stub_mvc_beam_diagnostic(monkeypatch)
    import astroviper.processing_functions.imaging.model_update.cycle_acceleration as acceleration
    from astroviper.processing_functions.imaging.utils import (
        StopCode,
        make_cycle_control_state,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_CONTINUE,
        MODEL_UPDATE_MAX_ITER_PER_CYCLE,
        MODEL_UPDATE_THRESHOLD_PER_CYCLE,
    )

    image = _acceleration_image(0).assign_coords(polarization=["I", "Q"])
    image["SKY_RESIDUAL"] = xr.ones_like(image.SKY_RESIDUAL)
    image["POINT_SPREAD_FUNCTION"] = (
        ("time", "psf_taylor_order", "polarization", "l", "m"),
        np.ones((1, 3, 2, 4, 4)),
    )
    # The central Taylor Hessian is the identity, not a singular all-ones matrix.
    image["POINT_SPREAD_FUNCTION"].values[:, 1] = 0.0
    image["MAX_SIDELOBE_POINT_SPREAD_FUNCTION"] = (
        ("time", "polarization"),
        [[0.1, 0.1]],
    )
    image.attrs["data_groups"]["residual"]["primary_beam"] = "PRIMARY_BEAM"
    controls = {
        "max_iter": 2,
        "max_cycles": 5,
        "threshold": 0.1,
        "gain": 0.1,
        "max_iter_per_cycle": 2,
        "psf_sidelobe_factor": 1.0,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    controller = make_cycle_control_state(**controls)

    def backend(image_arg, deconvolver, controls, **kwargs):
        image_arg["SKY_MODEL"] = 0.25 * image_arg.SKY_RESIDUAL
        result = {}
        for pol, (iterations, peak, code) in enumerate(
            (
                (1, 0.101, MODEL_UPDATE_THRESHOLD_PER_CYCLE),
                (2, 0.5, MODEL_UPDATE_MAX_ITER_PER_CYCLE),
            )
        ):
            add_to_imaging_dict(
                result,
                {
                    "iter_done": iterations,
                    "peakres": peak,
                    "masksum": 16,
                    "stop_code": StopCode(imaging=IMAGING_CONTINUE, model_update=code),
                },
                time=0,
                pol=pol,
                chan=0,
            )
        return result, None

    captured = {}

    def step(*args, plain_step_planes, cycle_acceleration_state_xds, **kwargs):
        captured["planes"] = plain_step_planes
        return args[-1], xr.Dataset()

    monkeypatch.setattr(model_update, "model_update_continuum_single_field", backend)
    monkeypatch.setattr(acceleration, "conjugate_gradient_model_step", step)
    monkeypatch.setattr(acceleration, "nesterov_momentum_model_step", step)
    monkeypatch.setattr(
        continuum_node,
        "_prepare_continuum_image",
        lambda image, input_params, **kwargs: (xr.Dataset(), None),
    )
    monkeypatch.setattr(
        continuum_node,
        "_prepare_post_update_continuum_model_state",
        lambda model_update_xds, input_params, previous_model_xds=None, *, input_checked: (
            xr.Dataset(),
            None,
        ),
    )
    result = continuum_node.continuum_cycle_append_node(
        {"image": image},
        {
            "imager": "continuum_mvc_single_field",
            "deconvolver": "mtmfs",
            "cycle_control_state": controller,
            "cycle_control_params": {**controls, "primary_beam_limit": 0.2},
            "cycle_acceleration": cycle_acceleration,
            "momentum_coefficient": 0.5,
        },
    )

    assert not result["residual_converged"]
    np.testing.assert_array_equal(captured["planes"], [expected])
    np.testing.assert_array_equal(controller["stop_code_imaging"], IMAGING_CONTINUE)
    np.testing.assert_array_equal(controller["max_iter_remaining"][0, 0], [1, 0])
    for fields in result["deconvolution"].values():
        assert fields["stop_code"].imaging == IMAGING_CONTINUE


@pytest.mark.parametrize(
    "cycle_acceleration", ["conjugate_gradient", "nesterov_momentum"]
)
def test_accelerated_imaging_cycles_book_the_flux_of_the_accelerated_model(
    monkeypatch, cycle_acceleration
):
    """The model update adds its increment ``z`` to the previous model in
    place and books ``model_flux`` as the flux of that model; the accelerated
    step replaces ``z``, so each model update's ``model_flux`` is the
    ``start_model_flux`` of the next and, like its ``model_flux_positive`` and
    ``model_flux_negative``, that of the model after its step. Two MVC imaging
    cycles, with residuals of both signs, through the real model update and
    model accumulation, with a model update giving ``z = r / 4`` and
    ``B z = z / 2``: the conjugate gradient's first step is ``8 z = 2 r``,
    momentum's second step ``z + mu_2 v``."""
    _stub_mvc_beam_diagnostic(monkeypatch)
    from astroviper.processing_functions.imaging.utils import (
        StopCode,
        make_cycle_control_state,
    )
    from astroviper.processing_functions.imaging.utils.cycle_control import (
        IMAGING_CONTINUE,
        MODEL_UPDATE_MAX_ITER_PER_CYCLE,
    )
    from astroviper.processing_functions.imaging.utils.imaging_dict import Key

    def image(seed, scale):
        image = _acceleration_image(seed, scale).assign_coords(polarization=["I", "Q"])
        image["SKY_RESIDUAL"] = image.SKY_RESIDUAL - 0.75 * scale
        image["POINT_SPREAD_FUNCTION"] = (
            ("time", "psf_taylor_order", "polarization", "l", "m"),
            np.ones((1, 3, 2, 4, 4)),
        )
        # The central Taylor Hessian is the identity, not a singular all-ones matrix.
        image["POINT_SPREAD_FUNCTION"].values[:, 1] = 0.0
        image["MAX_SIDELOBE_POINT_SPREAD_FUNCTION"] = (
            ("time", "polarization"),
            [[0.1, 0.1]],
        )
        image.attrs["data_groups"]["residual"]["primary_beam"] = "PRIMARY_BEAM"
        return image

    def taylor_zero_flux(sky_model):
        return sky_model.isel(time=0, taylor_term=0).sum(("l", "m")).values

    def backend(image_arg, deconvolver, controls, **kwargs):
        if "SKY_MODEL" not in image_arg:
            image_arg["SKY_MODEL"] = xr.zeros_like(image_arg.SKY_RESIDUAL)
        start_flux = taylor_zero_flux(image_arg.SKY_MODEL)
        increment = 0.25 * image_arg.SKY_RESIDUAL
        image_arg.SKY_MODEL.values += increment.values
        image_arg.SKY_RESIDUAL.values -= 0.5 * increment.values
        model_flux = taylor_zero_flux(image_arg.SKY_MODEL)
        model = image_arg.SKY_MODEL.isel(time=0, taylor_term=0).values
        result = {}
        for pol in range(2):
            add_to_imaging_dict(
                result,
                {
                    "iter_done": 1,
                    "peakres": float(
                        np.abs(image_arg.SKY_RESIDUAL[0, 0, pol]).max().values
                    ),
                    "masksum": 16,
                    "start_model_flux": float(start_flux[pol]),
                    "model_flux": float(model_flux[pol]),
                    "model_flux_positive": float(np.sum(model[pol].clip(min=0))),
                    "model_flux_negative": float(np.sum(model[pol].clip(max=0))),
                    "stop_code": StopCode(
                        imaging=IMAGING_CONTINUE,
                        model_update=MODEL_UPDATE_MAX_ITER_PER_CYCLE,
                    ),
                },
                time=0,
                pol=pol,
                chan=0,
            )
        return result, None

    monkeypatch.setattr(model_update, "model_update_continuum_single_field", backend)
    monkeypatch.setattr(
        continuum_node,
        "_prepare_continuum_image",
        lambda image, input_params, **kwargs: (xr.Dataset(), None),
    )
    controls = {
        "max_iter": 100,
        "max_cycles": 5,
        "threshold": 0.0,
        "gain": 0.1,
        "max_iter_per_cycle": 2,
        "psf_sidelobe_factor": 1.0,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    params = {
        "imager": "continuum_mvc_single_field",
        "deconvolver": "mtmfs",
        "cycle_control_params": {**controls, "primary_beam_limit": 0.2},
        "cycle_acceleration": cycle_acceleration,
        "momentum_coefficient": 0.5,
    }
    first_image = image(0, 1.0)
    first_residual = first_image.SKY_RESIDUAL.copy(deep=True)
    first = continuum_node.continuum_cycle_append_node(
        {"image": first_image},
        {**params, "cycle_control_state": make_cycle_control_state(**controls)},
    )
    second = continuum_node.continuum_cycle_append_node(
        {"image": image(1, 0.5)},
        {
            **params,
            "is_first_cycle": False,
            "cycle_control_state": first["cycle_control_state"],
            "deconvolution": first["deconvolution"],
            "model_xds": first["model_xds"],
            "cycle_acceleration_state_xds": first["cycle_acceleration_state_xds"],
        },
    )

    assert not first["residual_converged"] and not second["residual_converged"]
    first_flux = taylor_zero_flux(first["model_xds"].SKY_MODEL)
    final_flux = taylor_zero_flux(second["model_xds"].SKY_MODEL)
    if cycle_acceleration == "conjugate_gradient":
        np.testing.assert_allclose(
            first_flux, taylor_zero_flux(2.0 * first_residual), rtol=1e-12
        )
    for pol in range(2):
        fields = second["deconvolution"][Key(time=0, pol=pol, chan=0)]
        assert len(fields["model_flux"]) == len(fields["start_model_flux"]) == 2
        assert fields["start_model_flux"][0] == 0.0
        assert fields["model_flux"][0] == pytest.approx(first_flux[pol], rel=1e-12)
        assert fields["start_model_flux"][1] == pytest.approx(
            fields["model_flux"][0], rel=1e-12
        )
        assert fields["model_flux"][1] == pytest.approx(final_flux[pol], rel=1e-12)
        for cycle, result in enumerate((first, second)):
            plane = (
                result["model_xds"]
                .SKY_MODEL.isel(time=0, taylor_term=0, polarization=pol)
                .values
            )
            assert plane.min() < 0 < plane.max()
            assert fields["model_flux_positive"][cycle] == pytest.approx(
                plane[plane > 0].sum(), rel=1e-12
            )
            assert fields["model_flux_negative"][cycle] == pytest.approx(
                plane[plane < 0].sum(), rel=1e-12
            )


@pytest.mark.parametrize(
    "control_limit,expected_limit,expected_peak",
    [(None, 0.2, 0.05), (0.35, 0.35, 0.05), (0.0, 0.0, 5.0)],
)
def test_continuum_stopping_and_model_update_share_effective_beam_limit(
    monkeypatch, control_limit, expected_limit, expected_peak
):
    """An outer residual must affect cycle thresholds only if it can be cleaned."""
    image, _, _ = make_single_term_continuum_image()
    image.SKY_RESIDUAL.values.fill(0.05)
    image.SKY_RESIDUAL.values[..., 0, 0] = 5.0
    image.PRIMARY_BEAM.values[..., 0, 0] = 0.1
    image.MAX_SIDELOBE_POINT_SPREAD_FUNCTION.values.fill(0.5)
    controls = {
        "max_iter": 10,
        "max_cycles": 3,
        "threshold": 0.0,
        "gain": 0.1,
        "max_iter_per_cycle": 5,
        "psf_sidelobe_factor": 1.0,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    if control_limit is not None:
        controls["primary_beam_limit"] = control_limit
    original_controls = controls.copy()
    input_params = {"cycle_control_params": controls}

    class BackendReached(Exception):
        pass

    def inspect_model_update(image_arg, deconvolver, effective_controls, **kwargs):
        assert effective_controls["primary_beam_limit"] == expected_limit
        # The real residual statistics and cycle controller must use the same
        # support as the model update: half of the largest cleanable residual.
        np.testing.assert_allclose(
            effective_controls["threshold_per_cycle"], 0.5 * expected_peak
        )
        raise BackendReached

    monkeypatch.setattr(
        model_update, "model_update_continuum_single_field", inspect_model_update
    )
    with pytest.raises(BackendReached):
        continuum_node.model_update_continuum_single_field(
            {"image": image}, input_params
        )
    assert input_params["cycle_control_params"] is controls
    assert controls == original_controls


@pytest.mark.parametrize("input_checked", [False, True])
def test_preparation_checks_actual_taylor_layout_with_shared_predicate(
    monkeypatch, input_checked
):
    image = make_runaway_taylor_image()
    config = {
        "image_params": {},
        "n_taylor_terms": 2,
        "n_psf_taylor_terms": 3,
        "reference_frequency": 1e9,
        "image_data_group_in_name": "residual",
        "gridding_kernel_params": None,
        "gridder": "direct_fourier_transform",
        # arguments of the gridder's uv_to_image, unused by the direct
        # Fourier transform
        "image_data_variables_keep": [],
        "processing_function_threads": 1,
        "fft_backend": "pyfftw",
        "complex_dtype": np.complex64,
        "kernels": None,
    }
    monkeypatch.setattr(
        continuum_node,
        "_resolve_continuum_append_configuration",
        lambda *args, **kwargs: config,
    )
    dft = importlib.import_module(
        "astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform"
    )
    monkeypatch.setattr(dft, "normalize_dft_image", lambda *args, **kwargs: None)

    class LayoutChecked(Exception):
        pass

    def check(product, **kwargs):
        assert product.identical(image.SKY_RESIDUAL)
        assert kwargs == {
            "name": "SKY_RESIDUAL",
            "term_dimension": "taylor_term",
            "expected_count": 2,
        }
        raise LayoutChecked

    monkeypatch.setattr(taylor_planes, "check_continuum_taylor_layout", check)
    with pytest.raises(LayoutChecked):
        continuum_node._prepare_continuum_image(
            image,
            {"imager": "continuum_single_field"},
            initialize_static_products=True,
            input_checked=input_checked,
        )


def test_weight_density_node_preserves_broad_channel_boundaries(monkeypatch):
    """The loader and the image get the channel interval of the whole image axis."""
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        map_visibility_frequencies_to_image,
    )

    full = 4107516045.6904545 + np.arange(8) * 533950857.6451702
    observed = 4380616641.112875 + np.arange(13) * 8001126.285138
    params = _weight_node_params()
    params["image_params"]["frequency_coords"] = full
    params["task_coords"]["frequency"]["data"] = full[1:2]
    params["input_data"] = None
    params["data_selection"] = {"ms": {"frequency": slice(None)}}
    calls = []

    def load(*args, **kwargs):
        assert len(kwargs["frequency_boundaries"]) == 1
        np.testing.assert_array_equal(
            map_visibility_frequencies_to_image(
                observed, full[1:2], frequency_boundaries=kwargs["frequency_boundaries"]
            ),
            np.zeros(observed.size, dtype=np.int64),
        )
        calls.append("load")
        return {"ms": xr.Dataset(coords={"frequency": observed})}

    def grid(ps, image, *args, **kwargs):
        assert list(image.frequency.attrs["frequency_boundaries"]) == [
            str(float(full[1]))
        ]
        np.testing.assert_array_equal(ps["ms"].frequency.values, observed)
        calls.append("grid")
        return xr.Dataset(
            {
                "WEIGHT_DENSITY_GRID": (
                    ("frequency", "weight_polarization", "u", "v"),
                    np.ones((1, 1, 2, 2)),
                ),
                "SUM_WEIGHT": (("frequency", "weight_polarization"), np.ones((1, 1))),
            },
            coords={"frequency": full[1:2]},
        )

    monkeypatch.setattr("astroviper.node_tasks.load_data.load_processing_set", load)
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights.grid_imaging_weight_density_continuum",
        grid,
    )
    continuum_node.grid_imaging_weight_density_continuum_node(**params)
    assert calls == ["load", "grid"]


def test_weight_degrid_node_preserves_broad_channel_boundaries(monkeypatch):
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        map_visibility_frequencies_to_image,
    )

    full = np.array([1.0e9, 1.2e9, 1.4e9])
    observed = np.array([1.15e9, 1.16e9, 1.17e9])
    params = _weight_node_params()
    params["image_params"]["frequency_coords"] = full
    params["task_coords"]["frequency"]["data"] = full[1:2]
    params.update(
        input_data=None,
        data_selection={"ms": {"frequency": slice(None)}},
        global_weighting_xds=xr.Dataset(),
        weight_memory_mode="in_memory",
        image_store="unused-image",
    )
    child = xr.Dataset(
        {
            "WEIGHT_IMAGING": (
                ("time", "baseline_id", "frequency", "polarization"),
                np.ones((1, 1, 3, 2)),
            )
        },
        coords={"frequency": observed},
        attrs={"data_groups": {"base": {"weight_imaging": "WEIGHT_IMAGING"}}},
    )
    calls = []

    def load(*args, **kwargs):
        assert len(kwargs["frequency_boundaries"]) == 1
        np.testing.assert_array_equal(
            map_visibility_frequencies_to_image(
                observed, full[1:2], frequency_boundaries=kwargs["frequency_boundaries"]
            ),
            [0, 0, 0],
        )
        calls.append("load")
        return {"ms": child}

    def degrid(ps, image, *args, **kwargs):
        assert list(image.frequency.attrs["frequency_boundaries"]) == [
            str(float(full[1]))
        ]
        np.testing.assert_array_equal(ps["ms"].frequency.values, observed)
        calls.append("degrid")

    monkeypatch.setattr("astroviper.node_tasks.load_data.load_processing_set", load)
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights.degrid_imaging_weights_continuum",
        degrid,
    )
    result = continuum_node.degrid_imaging_weights_continuum_node(**params)
    np.testing.assert_array_equal(
        result["weight_datasets"]["ms"].WEIGHT_IMAGING, child.WEIGHT_IMAGING
    )
    assert calls == ["load", "degrid"]
