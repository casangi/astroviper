"""Unit tests for :mod:`astroviper.utils.io.image_store` helpers."""

import pytest

from astroviper.utils.io.image_store import (
    image_data_groups_for_kept_variables,
    imaging_data_variable_data_group_roles,
    imaging_data_variables_and_dims_double_precision,
    imaging_data_variables_and_dims_single_precision,
)


class TestImageDataGroupsForKeptVariables:
    def test_standard_clean_keep_list(self):
        """The notebook/driver CLEAN keep list produces the documented groups."""
        keep = [
            "sky_residual",
            "sky_model",
            "mask",
            "point_spread_function",
            "primary_beam",
            "beam_fit_params_point_spread_function",
        ]
        groups = image_data_groups_for_kept_variables(keep)
        assert groups == {
            "residual": {
                "sky": "SKY_RESIDUAL",
                "mask": "MASK",
                "point_spread_function": "POINT_SPREAD_FUNCTION",
                "primary_beam": "PRIMARY_BEAM",
                "beam_fit_params_point_spread_function": (
                    "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
                ),
            },
            "model": {"sky": "SKY_MODEL"},
        }

    def test_restored_goes_to_its_own_group(self):
        groups = image_data_groups_for_kept_variables(["sky_restored"])
        assert groups == {"restored": {"sky": "SKY_RESTORED"}}

    def test_restoring_beam_is_the_beam_of_the_restored_group(self):
        """xradio exports the restored image with the beam of this role."""
        groups = image_data_groups_for_kept_variables(
            ["sky_restored", "beam_fit_params_sky_restored"]
        )
        assert groups == {
            "restored": {
                "sky": "SKY_RESTORED",
                "beam_fit_params_sky": "BEAM_FIT_PARAMS_SKY_RESTORED",
            }
        }

    def test_continuum_spectral_products_join_the_restored_group(self):
        """Alpha, its error, and beta have stable public registry roles."""
        groups = image_data_groups_for_kept_variables(["alpha", "alpha_error", "beta"])
        assert groups == {
            "restored": {
                "alpha": "ALPHA",
                "alpha_error": "ALPHA_ERROR",
                "beta": "BETA",
            }
        }

    def test_the_number_of_taylor_terms_is_a_product_of_the_setup(self):
        """It stays an integer in a single-precision store."""
        groups = image_data_groups_for_kept_variables(["n_taylor_terms"])
        assert groups == {"residual": {"n_taylor_terms": "N_TAYLOR_TERMS"}}
        for registry in (
            imaging_data_variables_and_dims_double_precision,
            imaging_data_variables_and_dims_single_precision,
        ):
            assert registry["n_taylor_terms"]["dtype"] == "|u1"

    def test_variables_without_membership_are_skipped(self):
        # sky_dirty has no data-group membership; only sky_residual registers.
        groups = image_data_groups_for_kept_variables(["sky_dirty", "sky_residual"])
        assert groups == {"residual": {"sky": "SKY_RESIDUAL"}}

    def test_empty_keep_list(self):
        assert image_data_groups_for_kept_variables([]) == {}

    def test_membership_keys_exist_in_both_registries(self):
        """Every group-role key must be a real variable in both precision maps."""
        for key in imaging_data_variable_data_group_roles:
            assert key in imaging_data_variables_and_dims_double_precision
            assert key in imaging_data_variables_and_dims_single_precision
            # Variable names must agree across precisions (groups store names).
            assert (
                imaging_data_variables_and_dims_double_precision[key]["name"]
                == imaging_data_variables_and_dims_single_precision[key]["name"]
            )


class TestBeamFitParamsStorage:
    def test_beam_fits_are_float64_in_both_registries(self):
        for registry in (
            imaging_data_variables_and_dims_double_precision,
            imaging_data_variables_and_dims_single_precision,
        ):
            for key, definition in registry.items():
                if key.startswith("beam_fit_params"):
                    assert definition["dtype"] == "<f8", key

    def test_a_fit_survives_a_single_precision_store(self, tmp_path):
        """A fit written to and read from a single-precision store is unchanged;
        the restoring beam carries the attributes of xradio's beam variable."""
        import numpy as np
        import xarray as xr

        from astroviper.utils.io.image_store import (
            create_empty_data_variables_on_disk,
            write_result_chunk_to_disk_using_zarr,
            write_zarr_image_store,
        )

        img_xds = TestWriteZarrImageStore._image_xds()
        image_store = write_zarr_image_store(img_xds, str(tmp_path / "cube.img.zarr"))
        keep = [
            "sky_residual",
            "beam_fit_params_point_spread_function",
            "beam_fit_params_sky_restored",
        ]
        create_empty_data_variables_on_disk(
            image_store,
            keep,
            shape_dict=img_xds.sizes,
            parallel_coords=None,
            compressor=None,
            double_precision=False,
            data_variable_definitions="imaging",
        )
        rng = np.random.default_rng(5)
        beam_shape = (1, 2, 1, 3)
        fit = rng.uniform(1e-6, 1e-5, beam_shape)
        target = np.broadcast_to(fit.max(axis=1, keepdims=True), beam_shape)
        beam_dims = ["time", "frequency", "polarization", "beam_params_label"]
        chunk_xds = img_xds.assign(
            SKY_RESIDUAL=(
                ["time", "frequency", "polarization", "l", "m"],
                rng.standard_normal((1, 2, 1, 8, 6)).astype(np.float32),
            ),
            BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION=(beam_dims, fit),
            BEAM_FIT_PARAMS_SKY_RESTORED=(beam_dims, target),
        )
        write_result_chunk_to_disk_using_zarr(
            image_store, keep, {"frequency": {"slice": slice(0, 2)}}, chunk_xds
        )
        stored = xr.open_zarr(image_store)
        assert stored["SKY_RESIDUAL"].dtype == np.float32
        for name, values in (
            ("BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION", fit),
            ("BEAM_FIT_PARAMS_SKY_RESTORED", target),
        ):
            assert stored[name].dtype == np.float64
            np.testing.assert_array_equal(stored[name].values, values)
        attrs = stored["BEAM_FIT_PARAMS_SKY_RESTORED"].attrs
        assert attrs["type"] == "beam_fit_params_sky"
        assert attrs["units"] == "rad"


def test_create_empty_data_variables_in_a_format_2_store(tmp_path):
    """Variables added to a Zarr format 2 group (an MSv4 of an older XRADIO)
    are format 2 arrays that xarray reads with their dtypes."""
    import numpy as np
    import xarray as xr
    import zarr
    from numcodecs import Blosc

    from astroviper.utils.io.image_store import create_empty_data_variables_on_disk

    store = str(tmp_path / "ms.zarr")
    zarr.open_group(store, mode="w", zarr_format=2)
    dims = ["time", "frequency"]
    create_empty_data_variables_on_disk(
        store,
        ["data", "flag", "count"],
        shape_dict={"time": 4, "frequency": 3},
        parallel_coords={"time": {"data_chunks": [[0, 1], [2, 3]]}},
        compressor=Blosc(cname="lz4", clevel=5),
        double_precision=False,
        data_variable_definitions={
            "data": {"dims": dims, "dtype": "<c8", "name": "DATA"},
            "flag": {"dims": dims, "dtype": "|b1", "name": "FLAG"},
            "count": {"dims": dims, "dtype": "<i4", "name": "COUNT"},
        },
    )
    group = zarr.open_group(store, mode="r+")
    assert group["DATA"].metadata.zarr_format == 2
    assert group["DATA"].chunks == (2, 3)
    group["FLAG"][2:4] = True
    group["COUNT"][...] = np.arange(12, dtype=np.int32).reshape(4, 3)
    stored = xr.open_zarr(store)
    assert stored["DATA"].dtype == np.complex64
    assert np.isnan(stored["DATA"].values).all()
    assert stored["FLAG"].dtype == bool
    np.testing.assert_array_equal(stored["FLAG"].values.any(axis=1), [0, 0, 1, 1])
    assert stored["COUNT"].dtype == np.int32
    np.testing.assert_array_equal(stored["COUNT"].values.ravel(), np.arange(12))
    with pytest.raises(ValueError, match="needs a Zarr format 3 store"):
        create_empty_data_variables_on_disk(
            store,
            ["data"],
            shape_dict={"time": 4, "frequency": 3},
            parallel_coords=None,
            compressor=None,
            double_precision=False,
            data_variable_definitions={
                "data": {"dims": dims, "dtype": "<c8", "name": "DATA_SHARDED"}
            },
            image_sharding={"time": 4},
        )


class TestCreateEmptyDataVariablesImageChunkingSharding:
    """On-disk chunk and shard shapes produced by ``image_chunking`` and
    ``image_sharding`` (4 tasks x 2 channels on an 8-channel, 16x16 image)."""

    @staticmethod
    def _make_store(tmp_path, image_chunking=None, image_sharding=None):
        import zarr

        from astroviper.utils.io.image_store import create_empty_data_variables_on_disk

        store = str(tmp_path / "img.zarr")
        zarr.open_group(store, mode="w")
        shape_dict = {
            "time": 1,
            "frequency": 8,
            "polarization": 2,
            "l": 16,
            "m": 16,
        }
        freq_chunks = [list(range(2)) for _ in range(4)]  # 4 tasks x 2 channels
        create_empty_data_variables_on_disk(
            store,
            ["sky_residual"],
            shape_dict=shape_dict,
            parallel_coords={"frequency": {"data_chunks": freq_chunks}},
            compressor=None,
            double_precision=False,
            data_variable_definitions="imaging",
            image_chunking=image_chunking,
            image_sharding=image_sharding,
        )
        return store

    def test_default_chunks_span_full_lm(self, tmp_path):
        import zarr

        store = self._make_store(tmp_path)
        arr = zarr.open_array(store + "/SKY_RESIDUAL")
        assert arr.chunks == (1, 2, 2, 16, 16)

    def test_chunking_subdivides_lm_and_frequency(self, tmp_path):
        import zarr

        store = self._make_store(
            tmp_path, image_chunking={"l": 8, "m": 4, "frequency": 1}
        )
        arr = zarr.open_array(store + "/SKY_RESIDUAL")
        assert arr.chunks == (1, 1, 2, 8, 4)

    def test_chunking_larger_than_task_extent_raises(self, tmp_path):
        import pytest

        # Larger than the axis / per-task chunk -> rejected, never clipped.
        with pytest.raises(ValueError, match=r"image_chunking\['l'\]=999 exceeds"):
            self._make_store(tmp_path, image_chunking={"l": 999})
        with pytest.raises(ValueError, match=r"image_chunking\['frequency'\]=999"):
            self._make_store(tmp_path, image_chunking={"frequency": 999})

    def test_sharded_inner_chunking_keeps_one_shard_per_channel_block(self, tmp_path):
        import zarr

        store = self._make_store(
            tmp_path,
            image_chunking={"l": 8, "m": 8},
            image_sharding={"frequency": 4},
        )
        arr = zarr.open_array(store + "/SKY_RESIDUAL")
        # Shard: 4 channels per shard file, FULL l/m extent.
        assert arr.shards == (1, 4, 2, 16, 16)
        # Inner (read/write) chunk carries the l/m sub-chunking.
        assert arr.chunks == (1, 2, 2, 8, 8)

    def test_sharding_on_any_dimension(self, tmp_path):
        import zarr

        store = self._make_store(
            tmp_path,
            image_chunking={"l": 4, "m": 8},
            image_sharding={"frequency": 4, "l": 8, "m": 8},
        )
        arr = zarr.open_array(store + "/SKY_RESIDUAL")
        assert arr.shards == (1, 4, 2, 8, 8)
        assert arr.chunks == (1, 2, 2, 4, 8)

    def test_shard_larger_than_axis_is_clipped(self, tmp_path):
        import zarr

        store = self._make_store(tmp_path, image_sharding={"frequency": 200})
        arr = zarr.open_array(store + "/SKY_RESIDUAL")
        assert arr.shards == (1, 8, 2, 16, 16)
        assert arr.chunks == (1, 2, 2, 16, 16)

    def test_shard_not_multiple_of_chunk_raises(self, tmp_path):
        import pytest

        with pytest.raises(ValueError, match="must be a multiple of the on-disk chunk"):
            self._make_store(tmp_path, image_sharding={"frequency": 3})
        # A shard on l needs an l chunk that divides it (default chunk = 16).
        with pytest.raises(ValueError, match=r"image_sharding\['l'\]=8"):
            self._make_store(tmp_path, image_sharding={"l": 8})


class TestWriteZarrImageStore:
    """``write_zarr_image_store`` returns the store ``write_image`` wrote: XRADIO
    versions that give image Zarr stores the ``.img.zarr`` extension return the
    paths they wrote, earlier versions return ``None`` and keep the name."""

    @staticmethod
    def _image_xds():
        import numpy as np
        from xradio.image import make_empty_sky_image

        return make_empty_sky_image(
            phase_center=[0.6, -0.2],
            image_size=[8, 6],
            cell_size=[1e-5, 1e-5],
            frequency_coords=np.array([1.4e9, 1.5e9]),
            pol_coords=["I"],
            time_coords=[0],
        )

    def test_img_zarr_name_is_the_store_written(self, tmp_path):
        import xarray as xr

        from astroviper.utils.io.image_store import write_zarr_image_store

        image_store = str(tmp_path / "cube.img.zarr")
        assert write_zarr_image_store(self._image_xds(), image_store) == image_store
        assert xr.open_zarr(image_store).sizes["frequency"] == 2

    def test_returned_path_is_the_store_written(self, tmp_path):
        """A bare ``.zarr`` name is kept or becomes ``.img.zarr``, depending on
        the XRADIO version; the path returned is the store on disk."""
        import os

        import xarray as xr

        from astroviper.utils.io.image_store import write_zarr_image_store

        image_store = write_zarr_image_store(
            self._image_xds(), str(tmp_path / "cube.zarr")
        )
        assert image_store in (
            str(tmp_path / "cube.zarr"),
            str(tmp_path / "cube.img.zarr"),
        )
        assert os.listdir(tmp_path) == [os.path.basename(image_store)]
        assert xr.open_zarr(image_store).sizes["l"] == 8

    @pytest.mark.parametrize(
        "returned, expected",
        [(None, "cube.zarr"), (["/data/cube.img.zarr"], "/data/cube.img.zarr")],
        ids=["xradio_returns_none", "xradio_returns_paths"],
    )
    def test_uses_path_returned_by_write_image(self, monkeypatch, returned, expected):
        import xradio.image

        from astroviper.utils.io.image_store import write_zarr_image_store

        calls = []

        def fake_write_image(xds, imagename, out_format, overwrite):
            calls.append((xds, imagename, out_format, overwrite))
            return returned

        monkeypatch.setattr(xradio.image, "write_image", fake_write_image)
        img_xds = object()
        assert write_zarr_image_store(img_xds, "cube.zarr", overwrite=True) == expected
        assert calls == [(img_xds, "cube.zarr", "zarr", True)]


class TestImageOutputDestination:
    @pytest.mark.parametrize(
        "name",
        ["cube", "cube.zarr", "cube.ps.zarr", "cube.IMG.ZARR", "cube.img.zarr.zarr"],
    )
    def test_matches_installed_writer_names(self, tmp_path, name):
        from astroviper.utils.io.image_store import (
            check_image_output_destination,
            write_zarr_image_store,
        )

        requested = str(tmp_path / name)
        written = write_zarr_image_store(
            TestWriteZarrImageStore._image_xds(), requested
        )
        with pytest.raises(FileExistsError, match="overwrite=True"):
            check_image_output_destination(requested)
        assert (tmp_path / written).is_dir()

    @pytest.mark.parametrize("format", ["zarr", "fits"])
    @pytest.mark.parametrize("kind", ["file", "directory", "dangling_link"])
    def test_read_only_for_every_existing_destination(self, tmp_path, format, kind):
        import os

        from astroviper.utils.io.image_store import check_image_output_destination

        path = tmp_path / ("cube.img.zarr" if format == "zarr" else "cube.fits")
        if kind == "file":
            path.write_bytes(b"keep output")
        elif kind == "directory":
            path.mkdir()
            (path / "marker").write_bytes(b"keep output")
        else:
            path.symlink_to(tmp_path / "absent")
        before = path.lstat()
        with pytest.raises(FileExistsError):
            check_image_output_destination(path, output_image_format=format)
        check_image_output_destination(path, overwrite=True, output_image_format=format)
        assert path.lstat() == before
        assert os.path.lexists(path)
        if kind == "file":
            assert path.read_bytes() == b"keep output"
        elif kind == "directory":
            assert list(path.iterdir()) == [path / "marker"]
            assert (path / "marker").read_bytes() == b"keep output"

    def test_legacy_writer_keeps_requested_name(self, tmp_path, monkeypatch):
        from xradio.image import image as image_module

        from astroviper.utils.io.image_store import check_image_output_destination

        monkeypatch.delattr(image_module, "zarr_store_name", raising=False)
        path = tmp_path / "legacy.zarr"
        path.write_bytes(b"old output")
        with pytest.raises(FileExistsError):
            check_image_output_destination(path)
        check_image_output_destination(tmp_path / "legacy.img.zarr")

    def test_unresolved_name_is_not_a_collision(self, tmp_path):
        from xradio.image import image as image_module

        from astroviper.utils.io.image_store import check_image_output_destination

        if not hasattr(image_module, "zarr_store_name"):
            pytest.skip("XRADIO keeps the requested name")
        path = tmp_path / "cube.zarr"
        path.write_bytes(b"unrelated old store")
        check_image_output_destination(path)
        assert path.read_bytes() == b"unrelated old store"
        assert not (tmp_path / "cube.img.zarr").exists()

    def test_normalizes_trailing_separator_and_expands_home(
        self, tmp_path, monkeypatch
    ):
        import os

        from xradio.image import image as image_module

        from astroviper.utils.io.image_store import check_image_output_destination

        if not hasattr(image_module, "zarr_store_name"):
            pytest.skip("XRADIO keeps the requested name")
        real_expand = os.path.expanduser
        monkeypatch.setattr(
            os.path,
            "expanduser",
            lambda path: (
                str(tmp_path / path[2:]) if path.startswith("~/") else real_expand(path)
            ),
        )
        (tmp_path / "cube.img.zarr").mkdir()
        with pytest.raises(FileExistsError):
            check_image_output_destination("~/cube.zarr/")

    def test_writer_still_refuses_a_destination_created_after_check(self, tmp_path):
        from astroviper.utils.io.image_store import (
            check_image_output_destination,
            write_zarr_image_store,
        )

        path = tmp_path / "raced.img.zarr"
        check_image_output_destination(path)
        path.mkdir()
        marker = path / "marker"
        marker.write_bytes(b"keep concurrent output")
        with pytest.raises(FileExistsError):
            write_zarr_image_store(TestWriteZarrImageStore._image_xds(), str(path))
        assert list(path.iterdir()) == [marker]
        assert marker.read_bytes() == b"keep concurrent output"


class TestWriteResultChunk:
    @staticmethod
    def _image_store(tmp_path, name, image_sharding=None, kept=("sky_residual",)):
        import zarr

        from astroviper.utils.io.image_store import create_empty_data_variables_on_disk

        store = str(tmp_path / name)
        zarr.open_group(store, mode="w")
        create_empty_data_variables_on_disk(
            store,
            list(kept),
            shape_dict={
                "time": 1,
                "frequency": 4,
                "polarization": 2,
                "l": 8,
                "m": 8,
                "point_source": 3,
                "sky_dir_label": 2,
            },
            parallel_coords={"frequency": {"data_chunks": [[0], [1], [2], [3]]}},
            compressor=zarr.codecs.BloscCodec(cname="lz4", clevel=5),
            double_precision=False,
            data_variable_definitions="imaging",
            image_sharding=image_sharding,
        )
        return store

    @pytest.mark.parametrize(
        "io_engine, image_sharding",
        [("xradio", None), ("chunk", None), ("chunk", {"frequency": 2})],
    )
    def test_writes_the_chunk(self, tmp_path, io_engine, image_sharding):
        import numpy as np
        import xarray as xr
        import zarr

        from astroviper.utils.io.image_store import write_result_chunk

        store = self._image_store(tmp_path, "img.zarr", image_sharding)
        values = np.random.default_rng(2).standard_normal((1, 1, 2, 8, 8))
        chunk = xr.Dataset(
            {
                "SKY_RESIDUAL": (
                    ["time", "frequency", "polarization", "l", "m"],
                    values.astype("<f4"),
                )
            }
        )
        write_result_chunk(
            io_engine,
            store,
            ["sky_residual"],
            {"frequency": {"slice": slice(2, 3)}},
            chunk,
            image_sharding=image_sharding,
        )
        back = zarr.open_array(store + "/SKY_RESIDUAL")[:]
        np.testing.assert_array_equal(back[:, 2:3], values.astype("<f4"))
        assert np.isnan(np.delete(back, 2, axis=1)).all()

    @pytest.mark.parametrize(
        "io_engine, image_sharding",
        [("xradio", None), ("chunk", None), ("chunk", {"frequency": 2})],
    )
    def test_a_list_of_point_sources_keeps_its_bits(
        self, tmp_path, io_engine, image_sharding
    ):
        """In a store of single precision, with an unused place."""
        import numpy as np
        import xarray as xr
        import zarr

        from astroviper.utils.io.image_store import write_result_chunk

        kept = ["sky_model", "point_source_flux", "point_source_ra_dec"]
        assert image_data_groups_for_kept_variables(kept)["model"] == {
            "sky": "SKY_MODEL",
            "point_source_flux": "POINT_SOURCE_FLUX",
            "point_source_ra_dec": "POINT_SOURCE_RA_DEC",
        }
        store = self._image_store(tmp_path, "img.zarr", image_sharding, kept[1:])
        rng = np.random.default_rng(2)
        flux, ra_dec = rng.normal(size=(1, 1, 2, 3)), rng.normal(size=(1, 1, 3, 2))
        flux[..., 2], ra_dec[..., 2, :] = np.nan, np.nan
        planes = ["time", "frequency"]
        chunk = xr.Dataset(
            {
                "POINT_SOURCE_FLUX": ([*planes, "polarization", "point_source"], flux),
                "POINT_SOURCE_RA_DEC": (
                    [*planes, "point_source", "sky_dir_label"],
                    ra_dec,
                ),
            }
        )
        write_result_chunk(
            io_engine,
            store,
            kept[1:],
            {"frequency": {"slice": slice(2, 3)}},
            chunk,
            image_sharding=image_sharding,
        )
        for name, values in (("FLUX", flux), ("RA_DEC", ra_dec)):
            stored = zarr.open_array(f"{store}/POINT_SOURCE_{name}")
            assert stored.dtype == np.float64
            np.testing.assert_array_equal(stored[:, 2:3], values)
            assert np.isnan(np.delete(stored[:], 2, axis=1)).all()
        assert dict(stored.attrs)["units"] == "rad"

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"io_engine": "zarr"}, "io_engine must be"),
            ({"io_engine": "xradio", "output_image_format": "fits"}, "chunk"),
            ({"io_engine": "xradio", "image_sharding": {"frequency": 2}}, "chunk"),
        ],
    )
    def test_refuses(self, kwargs, match):
        from astroviper.utils.io.image_store import write_result_chunk

        engine = kwargs.pop("io_engine")
        with pytest.raises(ValueError, match=match):
            write_result_chunk(engine, "unused", [], {}, None, **kwargs)


@pytest.mark.parametrize("io_engine", ["chunk", "xradio"])
def test_planes_of_a_continuum_image(tmp_path, io_engine):
    """An image that is written plane after plane, in any order, is the whole one. What no
    call has written is not a number."""
    import numpy as np
    import xarray as xr
    import zarr
    from numcodecs import Blosc

    from astroviper.utils.io.image_store import write_image_planes

    store = str(tmp_path / "image.zarr")
    stokes = list("IQUV")
    zarr.open_group(store, mode="w")
    sky = np.random.default_rng(1).normal(size=(1, 2, 4, 5, 3)).astype(np.float32)
    beam = np.broadcast_to(np.linspace(0.0, 1.0, 15).reshape(1, 1, 5, 3), (1, 4, 5, 3))
    dims = ("time", "taylor_term", "polarization", "l", "m")
    img_xds = xr.Dataset(
        {
            "SKY_RESIDUAL": (dims, sky, {"units": "Jy/beam", "largest": 1.5}),
            "MASK": (dims, sky > 0, {"type": "mask"}),
            "PRIMARY_BEAM": (("time", *dims[2:]), beam),
        },
        coords={"polarization": stokes},
    )
    for planes in (slice(1, 3), slice(0, 1)):
        write_image_planes(
            store,
            img_xds.isel(polarization=planes),
            ["SKY_RESIDUAL", "MASK"],
            stokes,
            Blosc(cname="lz4", clevel=5),
            io_engine,
        )
    write_image_planes(store, img_xds, ["PRIMARY_BEAM"], stokes, io_engine=io_engine)

    with xr.open_zarr(store) as found:
        np.testing.assert_array_equal(found.SKY_RESIDUAL[:, :, :3], sky[:, :, :3])
        assert np.isnan(found.SKY_RESIDUAL[:, :, 3]).all()
        assert found.SKY_RESIDUAL.attrs == {"units": "Jy/beam", "largest": 1.5}
        assert found.SKY_RESIDUAL.dtype == np.float32
        assert found.MASK.dtype == bool
        np.testing.assert_array_equal(found.MASK[:, :, :3], sky[:, :, :3] > 0)
        assert not found.MASK[:, :, 3].any()
        np.testing.assert_array_equal(found.PRIMARY_BEAM, beam)
        assert found.SKY_RESIDUAL.encoding["chunks"] == (1, 1, 1, 5, 3)
