"""Generated temporary caches and finalization lifecycle regressions."""

import importlib

import numpy as np
import pytest
import xarray as xr
import zarr

from astroviper.processing_functions.imaging.config_check import CONTINUUM_SINGLE_FIELD
from astroviper.processing_functions.imaging.imager_registry import imager_name
from astroviper.utils.io.continuum_cache import remove_cache_group
from tests.utils.continuum_images import make_continuum_image

driver = importlib.import_module(
    "astroviper.distributed_applications.imaging.image_continuum_single_field"
)
node = importlib.import_module(
    "astroviper.node_tasks.imaging.image_continuum_single_field"
)
processing = importlib.import_module(
    "astroviper.processing_functions.imaging.imaging_conclude.restore"
)
finalization = importlib.import_module(
    "astroviper.processing_functions.imaging.imaging_conclude.finalize_image"
)


@pytest.mark.parametrize("prepared", [False, True])
@pytest.mark.parametrize(
    "restore,restoration_output",
    [(False, "apparent"), (True, "apparent"), (True, "primary_beam_corrected")],
)
def test_finalization_prepares_only_when_needed_and_restores_once(
    monkeypatch, prepared, restore, restoration_output
):
    image = make_continuum_image()
    model = image[["SKY_MODEL"]].copy(deep=True)
    model_snapshot = model.copy(deep=True)
    image["SKY_MODEL"] = xr.zeros_like(
        image.SKY_MODEL
    )  # Must install accumulated state.
    calls = []

    def prepare(data, params, **kwargs):
        calls.append("prepare")
        assert kwargs["initialize_static_products"] is False
        return xr.Dataset(), None

    original_restore = finalization.restore_finalized_image

    def restore_once(data, **kwargs):
        calls.append("restore")
        return original_restore(data, **kwargs)

    monkeypatch.setattr(node, "_prepare_continuum_image", prepare)
    monkeypatch.setattr(finalization, "restore_finalized_image", restore_once)
    result = node.continuum_finalize_node(
        {"image": image},
        {
            "imager": "continuum_single_field",
            "static_xds": xr.Dataset(),
            "model_xds": model,
            "prepared_continuum_image": prepared,
            "restore": restore,
            "restoration_output": restoration_output,
        },
    )
    finalization_timing = result["timing_finalization"]
    assert finalization_timing.T_correct_sky_by_primary_beam.item() > 0
    assert ("T_restore" in finalization_timing) == restore
    if restore:
        assert (
            finalization_timing.T_restore.item()
            == result["timing_restore"].T_restore.item()
        )
    assert calls == ([] if prepared else ["prepare"]) + (["restore"] if restore else [])
    xr.testing.assert_identical(model, model_snapshot)
    np.testing.assert_allclose(result["image"].SKY_MODEL, model.SKY_MODEL / 0.5)
    assert result["image"].SKY_MODEL.attrs["sky_convention"] == "flat_sky"
    assert not np.shares_memory(result["image"].SKY_MODEL, model.SKY_MODEL)
    if restore:
        expected = make_continuum_image()
        processing.restore_continuum_image(
            expected,
            restoration_output=restoration_output,
        )
        expected_name = (
            "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"
            if restoration_output == "primary_beam_corrected"
            else "SKY_RESTORED"
        )
        xr.testing.assert_allclose(
            result["image"][expected_name], expected[expected_name]
        )
    else:
        assert "SKY_RESTORED" not in result["image"]
        assert "SKY_PRIMARY_BEAM_CORRECTED_RESTORED" not in result["image"]
        assert result["timing_restore"] is None
    if restoration_output == "primary_beam_corrected":
        assert "SKY_RESTORED" not in result["image"]
        assert (
            result["image"].attrs["data_groups"]["primary_beam_corrected_restored"][
                "sky"
            ]
            == "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"
        )
        assert (
            "sky_flat_sky"
            not in result["image"].attrs["data_groups"][
                "primary_beam_corrected_restored"
            ]
        )
        assert "T_restore" in result["timing_restore"]
    else:
        assert "SKY_PRIMARY_BEAM_CORRECTED_RESTORED" not in result["image"]
        if restore:
            assert "T_correct_sky_by_primary_beam" not in result["timing_restore"]


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_continuum_finalization_exposes_only_the_flat_sky(continuum_mode):
    """Distributed restoration exposes only its intrinsic flat-sky product."""
    image = make_continuum_image(continuum_mode=continuum_mode)
    model = image[["SKY_MODEL"]].copy(deep=True)

    result = node.continuum_finalize_node(
        {"image": image, "residual_converged": True},
        {
            "prepared_continuum_image": True,
            "static_xds": xr.Dataset(),
            "model_xds": model,
            "restore": True,
            "restoration_output": "primary_beam_corrected",
            "imager": imager_name(CONTINUUM_SINGLE_FIELD, continuum_mode),
        },
    )

    restored = result["image"]
    assert "SKY_RESTORED" not in restored
    assert "SKY_PRIMARY_BEAM_CORRECTED_RESTORED" in restored
    assert (
        restored.attrs["data_groups"]["primary_beam_corrected_restored"]["sky"]
        == "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"
    )
    assert (
        "sky_flat_sky"
        not in restored.attrs["data_groups"]["primary_beam_corrected_restored"]
    )


@pytest.mark.parametrize("io_engine", ["chunk", "xradio"])
@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("kind", ["mfs", "mvc", "pb"])
@pytest.mark.parametrize("single_precision", [False, True])
def test_image_cache_replacement_and_repeated_cleanup(
    tmp_path, zarr_format, kind, single_precision, io_engine
):
    store = str(tmp_path / "image.zarr")
    root = zarr.open_group(store, mode="w", zarr_format=zarr_format)
    root.create_array("PUBLIC", data=np.array([42.0]))
    coords = dict(
        time=[0.0],
        frequency=[100.0, 110.0],
        polarization=["XX", "YY"],
        l=[0.0, 1.0],
        m=[0.0, 1.0],
    )
    image = xr.Dataset(coords=coords)
    if kind == "mfs":
        cache = xr.Dataset(
            {
                "VISIBILITY": (
                    ("time", "taylor_term", "polarization", "u", "v"),
                    np.ones(
                        (1, 2, 2, 2, 2),
                        dtype=np.complex64 if single_precision else np.complex128,
                    ),
                ),
                "VISIBILITY_NORMALIZATION": (
                    ("time", "taylor_term", "polarization"),
                    np.ones((1, 2, 2), dtype=np.float64),
                ),
            },
            coords={
                "time": [0.0],
                "taylor_term": [0, 1],
                "polarization": ["XX", "YY"],
            },
            attrs={
                "data_groups": {
                    "residual": {
                        "visibility": "VISIBILITY",
                        "visibility_normalization": "VISIBILITY_NORMALIZATION",
                    }
                },
                "visibility_grid_source": "observed_data",
            },
        )
        for value in (1.0, 7.0):
            cache.VISIBILITY.data[:] = value
            cache.VISIBILITY_NORMALIZATION.data[:] = value
            driver._create_mfs_visibility_grid_cache_store(
                store,
                image,
                {"fft_padding": 1.0, "n_taylor_terms": 2},
                ["XX", "YY"],
                single_precision,
                None,
            )
            node._write_mfs_visibility_grid_in_place(cache, store, io_engine)
            assert zarr.open_group(store).metadata.zarr_format == zarr_format
            np.testing.assert_array_equal(zarr.open_group(store)["PUBLIC"][:], [42.0])
            xr.testing.assert_equal(
                node._load_mfs_visibility_grid_in_place(store), cache
            )
        cache_name = "mfs_visibility_grid"
        group = "_MFS_VISIBILITY_GRID_CACHE"
    elif kind == "mvc":
        for value in (1.0, 7.0):
            driver._create_mvc_visibility_grid_cache_store(
                store,
                image,
                {"fft_padding": 1.0},
                image.frequency.values,
                ["XX", "YY"],
                single_precision,
                None,
            )
            blank = node._load_mvc_visibility_grid_in_place(image, store)
            assert np.isnan(blank.VISIBILITY).all()
            blank.VISIBILITY.data[:] = value + 2j
            blank.VISIBILITY_NORMALIZATION.data[:] = value
            node._write_mvc_visibility_grid_in_place(
                blank.isel(frequency=[1, 0]), store, io_engine
            )
            loaded = node._load_mvc_visibility_grid_in_place(image, store)
            np.testing.assert_array_equal(loaded.VISIBILITY, value + 2j)
            np.testing.assert_array_equal(loaded.VISIBILITY_NORMALIZATION, value)
            assert loaded.VISIBILITY.dtype == (
                np.complex64 if single_precision else np.complex128
            )
        cache_name = "mvc_visibility_grid"
        group = "_MVC_VISIBILITY_GRID_CACHE"
    else:
        for value in (1.0, 7.0):
            driver._create_wideband_primary_beam_cache_store(
                store,
                image,
                image.frequency.values,
                ["XX", "YY"],
                single_precision,
                None,
            )
            blank = node._load_wideband_primary_beam_in_place(image, store)
            assert np.isnan(blank.PRIMARY_BEAM).all()
            blank.PRIMARY_BEAM.data[:] = value
            node._write_wideband_primary_beam_in_place(blank, store, io_engine)
            np.testing.assert_array_equal(
                node._load_wideband_primary_beam_in_place(image, store).PRIMARY_BEAM,
                value,
            )
        cache_name = "wideband_primary_beam"
        group = "_WIDEBAND_PRIMARY_BEAM_CACHE"
    remove_cache_group(store, cache_name)
    remove_cache_group(store, cache_name)
    root = zarr.open_group(store, mode="r", use_consolidated=False)
    assert group not in root
    np.testing.assert_array_equal(root["PUBLIC"][:], [42.0])


@pytest.mark.parametrize("io_engine", ["chunk", "xradio"])
@pytest.mark.parametrize("zarr_format", [2, 3])
@pytest.mark.parametrize("interrupted", [False, True])
def test_weight_cache_activation_replacement_and_cleanup(
    tmp_path, zarr_format, interrupted, io_engine
):
    ps_store = str(tmp_path / "input.zarr")
    image_store = str(tmp_path / "image.zarr")
    name = "WEIGHT_IMAGING_CONTINUUM_CACHE"
    group = {"weight": "WEIGHT"}
    if interrupted:
        group["weight_imaging"] = name
    child = xr.Dataset(
        {"WEIGHT": ("frequency", np.array([1.0, 2.0], dtype=np.float32))},
        coords={"frequency": [100.0, 110.0]},
        attrs={"data_groups": {"base": group}},
    )
    zarr.open_group(ps_store, mode="w", zarr_format=zarr_format)
    child.to_zarr(
        ps_store,
        group="child",
        mode="a",
        consolidated=False,
        zarr_format=zarr_format,
    )
    zarr.consolidate_metadata(ps_store)
    zarr.open_group(image_store, mode="w", zarr_format=zarr_format)
    ps = xr.DataTree.from_dict({"child": child})
    for value in (3.0, 7.0):
        driver._create_continuum_weight_cache_store(
            ps, ps_store, image_store, "base", None
        )
        root = zarr.open_group(image_store, mode="r+", use_consolidated=False)
        cache = root["_CONTINUUM_WEIGHT_CACHE"]["child"]
        assert np.isnan(cache[name][:]).all()
        assert cache[name].dtype == np.dtype("float64")
        assert cache[name].chunks == (1,)
        task_child = child.copy(deep=True)
        task_child["CALCULATED"] = ("frequency", [value, value + 1])
        task_child.attrs["data_groups"]["base"]["weight_imaging"] = "CALCULATED"
        node._write_continuum_weights_in_place(
            xr.DataTree.from_dict({"child": task_child}), image_store, io_engine
        )
        root = zarr.open_group(image_store, mode="r", use_consolidated=False)
        cache = root["_CONTINUUM_WEIGHT_CACHE"]["child"]
        np.testing.assert_array_equal(cache[name][:], [value, value + 1])
        for consolidated in (False, True):
            view = zarr.open_group(
                image_store, mode="r", use_consolidated=consolidated
            )["_CONTINUUM_WEIGHT_CACHE"]["child"]
            np.testing.assert_array_equal(view[name][:], [value, value + 1])
    remove_cache_group(image_store, "imaging_weights")
    remove_cache_group(image_store, "imaging_weights")
    root = zarr.open_group(image_store, mode="r", use_consolidated=False)
    assert "_CONTINUUM_WEIGHT_CACHE" not in root
    for consolidated in (False, True):
        view = zarr.open_group(ps_store, mode="r", use_consolidated=consolidated)[
            "child"
        ]
        assert name not in view
        assert ("weight_imaging" in view.attrs["data_groups"]["base"]) is interrupted
        np.testing.assert_array_equal(view["WEIGHT"][:], [1.0, 2.0])


@pytest.mark.parametrize("node,params", [(None, {}), (lambda: None, None)])
def test_graph_pair_rejected_before_graph_construction(node, params):
    from astroviper.distributed_applications.imaging.image_continuum_single_field import (
        compute_continuum_graph,
    )

    with pytest.raises(ValueError, match="append_"):
        compute_continuum_graph(
            ps_xdt=None,
            node_task_data_mapping=None,
            cycle_input_params=None,
            reduce_input_params=None,
            disk_chunk_sizes=None,
            processing_set_data_group_name=None,
            monitor_resources_seconds=None,
            task_priorities=None,
            reduce_mode=None,
            reduce_n_batch=None,
            append_node=node,
            append_input_params=params,
        )
