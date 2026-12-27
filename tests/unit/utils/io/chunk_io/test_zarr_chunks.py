"""Unit tests for the Zarr reads and writes of the chunk I/O engine.

Builds tiny synthetic Zarr stores (v3 sharded, v3 plain, v2, v3 fixed-length
strings) and checks that the low-level reader matches ``zarr.open_array`` for
multi-channel selections, that the direct chunk writer round-trips through Zarr
(uncompressed, Blosc, and partial/edge chunks), and that
``load_processing_set`` reconstructs a usable, mutable processing
set from the chunk blobs alone. The lazy image readers ``open_image`` and
``load_image`` match ``xarray.open_zarr`` and XRADIO's ``load_image`` and read
only the shard index and the compressed chunks of a selection.
"""

from __future__ import annotations

import errno
import json
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import xarray as xr
import zarr

from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    map_visibility_frequencies_to_image,
)
from astroviper.utils.io.chunk_io import (
    load_processing_set,
    read_array_region,
    write_zarr,
    write_zarr_sharded,
)
from astroviper.utils.io.image_store import create_empty_data_variables_on_disk

DIMS = ("time", "baseline_id", "frequency", "polarization")


def _equal(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind == "c" or b.dtype.kind == "c":
        return _equal(a.real, b.real) and _equal(a.imag, b.imag)
    if a.dtype.kind == "f" or b.dtype.kind == "f":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)


@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize(
    "expected, corrupted",
    [
        (complex(float("nan"), float("inf")), complex(float("nan"), float("nan"))),
        (complex(float("-inf"), float("nan")), complex(float("nan"), float("nan"))),
        (complex(float("nan"), float("inf")), complex(float("nan"), float("-inf"))),
        (complex(1, float("nan")), complex(2, float("nan"))),
    ],
)
def test_equal_checks_both_complex_components(dtype, expected, corrupted):
    """A NaN in one component must not hide corruption in the other."""
    original = np.array([expected], dtype=dtype)
    changed = np.array([corrupted], dtype=dtype)
    assert _equal(original, original.copy())
    assert not _equal(original, changed)
    assert not _equal(changed, original)


# --------------------------------------------------------------------------- #
# Low-level reader
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "fsel",
    [
        slice(0, 1),
        slice(1, 4),
        slice(0, 4),
        slice(2, 4),
        np.array([3, 2]),
        np.array([1, 3, 0]),
    ],
)
def test_read_v3_sharded_multichannel(tmp_path, fsel):
    """Sharded reader matches Zarr for contiguous and irregular selections."""
    shape = (3, 5, 4, 2)
    data = (np.random.default_rng(0).standard_normal(shape)).astype("<c8")
    path = str(tmp_path / "VIS")
    arr = zarr.create_array(
        path,
        shape=shape,
        chunks=(3, 5, 1, 2),  # inner (read) chunk: one channel
        shards=(3, 5, 4, 2),  # one shard for the whole array
        dtype="complex64",
        dimension_names=DIMS,
        compressors=zarr.codecs.ZstdCodec(),
    )
    arr[:] = data
    got, dims = read_array_region(path, {"frequency": fsel})
    assert dims == list(DIMS)
    assert _equal(got, zarr.open_array(path)[:, :, fsel, :])


@pytest.mark.parametrize("layout", ["v2", "v3", "sharded"])
@pytest.mark.parametrize(
    "dtype, fill",
    [
        ("complex64", 0j),
        ("complex64", 2 - 3j),
        ("complex128", 2 - 3j),
        ("complex64", complex(float("nan"), float("inf"))),
        ("complex128", complex(float("nan"), float("inf"))),
        ("complex64", complex(float("-inf"), float("nan"))),
        ("complex128", complex(float("-inf"), float("nan"))),
        ("float32", float("nan")),
        ("float64", float("-inf")),
        ("int32", -7),
        ("bool", True),
        ("bool", False),
    ],
)
def test_read_encoded_fill_values(tmp_path, layout, dtype, fill):
    """Missing/empty chunks and masked units fill the caller's existing buffer."""
    path = str(tmp_path / "fills")
    kwargs = {"dimension_names": ("frequency", "polarization")}
    if layout == "v2":
        kwargs = {"zarr_format": 2}
    elif layout == "sharded":
        kwargs["shards"] = (4, 4)
    arr = zarr.create_array(
        path, shape=(7, 4), chunks=(2, 4), dtype=dtype, fill_value=fill, **kwargs
    )
    if layout == "v2":
        arr.attrs["_ARRAY_DIMENSIONS"] = ["frequency", "polarization"]
    # One stored chunk, one empty inner chunk, and an entirely absent shard.
    stored_value = not fill if dtype == "bool" else 1
    arr[:2, :] = stored_value
    out = np.empty((6, 4), dtype=dtype)
    counters = {}
    got, dims = read_array_region(
        path, {"frequency": slice(1, 7)}, out=out, counters=counters
    )
    assert got is out
    assert dims == ["frequency", "polarization"]
    assert _equal(got, arr[1:7, :])
    assert counters["bytes"] > 0  # A fill-only write would omit the chunk.
    if dtype == "bool":
        np.testing.assert_array_equal(got[0], np.full(4, stored_value))
        np.testing.assert_array_equal(got[1:], np.full((5, 4), fill))
        if layout == "sharded":
            # Distinguish an omitted inner chunk in an existing shard from
            # an entirely missing shard; both return the fill without data I/O.
            for selection, expected_opens in [(slice(2, 4), 1), (slice(4, 7), 0)]:
                missing_counters = {}
                missing, _ = read_array_region(
                    path, {"frequency": selection}, counters=missing_counters
                )
                np.testing.assert_array_equal(missing, np.full(missing.shape, fill))
                assert missing_counters["bytes"] == 0
                assert missing_counters["shard_opens"] == expected_opens
                assert (missing_counters["index_bytes"] > 0) == bool(expected_opens)
    got, _ = read_array_region(
        path, {"frequency": slice(1, 7)}, out=out, chunk_mask=np.array(False)
    )
    assert got is out
    assert _equal(got, np.full(out.shape, fill, dtype=dtype))


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("fully_written", [False, True])
@pytest.mark.parametrize(
    "dtype, encoded",
    [
        ("float16", "0x7e00"),
        ("float32", "0x7fc00000"),
        ("float64", "0x7ff8000000000000"),
        ("float32", "0x80000000"),
        ("float64", "0x3ff8000000000000"),
        ("complex64", ["0x7fc00000", "0x7f800000"]),
        ("complex128", ["0xfff0000000000000", "0x7ff8000000000000"]),
    ],
)
def test_read_hex_fill_values(tmp_path, sharded, fully_written, dtype, encoded):
    """Hex fills must not block stored chunks; missing chunks match Zarr."""
    path = tmp_path / "hex_fill"
    kwargs = {"shards": (4, 2)} if sharded else {}
    arr = zarr.create_array(
        str(path),
        shape=(6, 2),
        chunks=(2, 2),
        dtype=dtype,
        dimension_names=("frequency", "polarization"),
        **kwargs,
    )
    arr[: (6 if fully_written else 2), :] = 3
    meta_path = path / "zarr.json"
    meta = json.loads(meta_path.read_text())
    meta["fill_value"] = encoded
    meta_path.write_text(json.dumps(meta))
    expected = zarr.open_array(str(path), mode="r")[:]
    out = np.empty((6, 2), dtype=dtype)
    got, _ = read_array_region(str(path), {}, out=out)
    assert got is out
    for actual_part, expected_part in [
        (got.real, expected.real),
        (got.imag, expected.imag),
    ]:
        np.testing.assert_array_equal(actual_part, expected_part)
        np.testing.assert_array_equal(
            np.signbit(actual_part), np.signbit(expected_part)
        )


@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "complex64"])
def test_big_endian_v3_rejected_before_chunk_io(tmp_path, sharded, dtype):
    """Refuse valid big-endian stores without reading bad values or writing."""
    from astroviper.utils.io.chunk_io.zarr_chunks import precreate_sharded_files

    path = tmp_path / "SKY_RESIDUAL"
    dims = ("time", "frequency", "polarization", "l", "m")
    shape = (1, 2, 1, 2, 2)
    kwargs = {"shards": shape} if sharded else {}
    arr = zarr.create_array(
        str(path),
        shape=shape,
        chunks=(1, 1, 1, 2, 2),
        dtype=dtype,
        dimension_names=dims,
        serializer=zarr.codecs.BytesCodec(endian="big"),
        **kwargs,
    )
    data = np.arange(1, 9, dtype=np.float32).reshape(shape).astype(dtype)
    arr[:] = data
    np.testing.assert_array_equal(zarr.open_array(str(path), mode="r")[:], data)
    before = {
        p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()
    }
    out = np.full(shape, 42, dtype=dtype)
    with pytest.raises(NotImplementedError, match="Big-endian Zarr v3 bytes codecs"):
        read_array_region(str(path), {}, out=out)
    np.testing.assert_array_equal(out, np.full(shape, 42, dtype=dtype))
    img = xr.Dataset({"SKY_RESIDUAL": (dims, data)})
    writer = write_zarr_sharded if sharded else write_zarr
    with pytest.raises(NotImplementedError, match="Big-endian Zarr v3 bytes codecs"):
        writer(
            str(tmp_path), ["sky_residual"], {"frequency": {"slice": slice(0, 2)}}, img
        )
    if sharded:
        with pytest.raises(
            NotImplementedError, match="Big-endian Zarr v3 bytes codecs"
        ):
            precreate_sharded_files(str(path))
    after = {
        p.relative_to(path): p.read_bytes() for p in path.rglob("*") if p.is_file()
    }
    assert after == before


def test_big_endian_shard_index_rejected(tmp_path):
    """The same restriction applies to the shard's uint64 index codec."""
    from astroviper.utils.io.chunk_io.zarr_chunks import _read_array_meta

    path = tmp_path / "index"
    zarr.create_array(
        str(path),
        shape=(4,),
        chunks=(2,),
        shards=(4,),
        dtype="float32",
        dimension_names=("frequency",),
    )
    meta_path = path / "zarr.json"
    meta = json.loads(meta_path.read_text())
    for codec in meta["codecs"][0]["configuration"]["index_codecs"]:
        if codec["name"] == "bytes":
            codec["configuration"]["endian"] = "big"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(NotImplementedError, match="Big-endian Zarr v3 bytes codecs"):
        _read_array_meta(str(path))


@pytest.mark.parametrize(
    "dtype, fill",
    [("S3", b"ab"), ("S4", b"\xff\x00ab"), ("V4", np.void(b"\xff\x00ab"))],
)
def test_v2_base64_fills_read_and_edge_padding(tmp_path, dtype, fill):
    """Decode byte fills for missing/masked chunks and actual edge padding."""
    path = tmp_path / "SKY_RESIDUAL"
    dtype = np.dtype(dtype)
    arr = zarr.create_array(
        str(path),
        zarr_format=2,
        shape=(5,),
        chunks=(2,),
        dtype=dtype,
        fill_value=fill,
        compressors=None,
    )
    arr.attrs["_ARRAY_DIMENSIONS"] = ["frequency"]
    arr[:2] = dtype.type(b"xy")
    out = np.empty(5, dtype=dtype)
    got, dims = read_array_region(str(path), {}, out=out)
    assert got is out
    assert dims == ["frequency"]
    np.testing.assert_array_equal(got, arr[:])
    got, _ = read_array_region(str(path), {}, out=out, chunk_mask=np.array(False))
    np.testing.assert_array_equal(got, np.full(5, fill, dtype=dtype))

    values = np.array([dtype.type(b"end")], dtype=dtype)
    image = xr.Dataset({"SKY_RESIDUAL": (["frequency"], values)})
    write_zarr(
        str(tmp_path),
        ["sky_residual"],
        {"frequency": {"slice": slice(4, 5)}},
        image,
    )
    np.testing.assert_array_equal(zarr.open_array(str(path), mode="r")[4:], values)
    # Inspect the full uncompressed edge chunk: its second cell is padding,
    # beyond the array extent and therefore invisible in a normal Zarr read.
    edge = np.frombuffer((path / "2").read_bytes(), dtype=dtype)
    expected = np.full(2, fill, dtype=dtype)
    expected[0] = values[0]
    np.testing.assert_array_equal(edge, expected)


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_base64_fill_decoding_is_format_and_dtype_specific(zarr_format):
    """Unicode stays literal; the v2 rule must not alter v3 byte metadata."""
    from astroviper.utils.io.chunk_io.zarr_chunks import _decode_fill_value

    assert _decode_fill_value("YWI=", np.dtype("U4"), zarr_format=zarr_format) == "YWI="
    if zarr_format == 3:
        assert _decode_fill_value("YWI=", np.dtype("S4"), zarr_format=3) == "YWI="
    assert _decode_fill_value(None, np.dtype("S4"), zarr_format=zarr_format) is None


@pytest.mark.parametrize(
    "dtype, stored",
    [
        ("float32", 3),
        ("float64", 3),
        ("complex64", 3 - 2j),
        ("complex128", 3 - 2j),
        ("int32", 3),
        ("uint32", 3),
        ("bool", True),
        ("U4", "xy"),
        ("S4", b"xy"),
        ("V4", np.void(b"abcd")),
        ("datetime64[ns]", "2026-01-01"),
        ("timedelta64[ns]", 3),
    ],
)
def test_v2_null_fill_defaults_match_zarr(tmp_path, dtype, stored):
    """Null fills follow a documented compatibility policy, not a v2 mandate."""
    path = tmp_path / "SKY_RESIDUAL"
    dtype = np.dtype(dtype)
    arr = zarr.create_array(
        str(path),
        zarr_format=2,
        shape=(5,),
        chunks=(2,),
        dtype=dtype,
        compressors=None,
    )
    arr.attrs["_ARRAY_DIMENSIONS"] = ["frequency"]
    values = np.full(1, stored, dtype=dtype)
    arr[:2] = values[0]
    # Set actual JSON null: creation APIs can substitute their own defaults.
    meta_path = path / ".zarray"
    meta = json.loads(meta_path.read_text())
    meta["fill_value"] = None
    meta_path.write_text(json.dumps(meta))
    expected = zarr.open_array(str(path), mode="r")[:]
    default = expected[2]
    out = np.empty(5, dtype=dtype)
    got, _ = read_array_region(str(path), {}, out=out)
    assert got is out
    np.testing.assert_array_equal(got.real, expected.real)
    if dtype.kind == "c":
        np.testing.assert_array_equal(got.imag, expected.imag)
    got, _ = read_array_region(str(path), {}, out=out, chunk_mask=np.array(False))
    assert got is out
    np.testing.assert_array_equal(got, np.full(5, default, dtype=dtype))

    image = xr.Dataset({"SKY_RESIDUAL": (["frequency"], values)})
    write_zarr(
        str(tmp_path), ["sky_residual"], {"frequency": {"slice": slice(4, 5)}}, image
    )
    expected[4] = values[0]
    np.testing.assert_array_equal(zarr.open_array(str(path), mode="r")[:], expected)
    # Padding outside the logical array is undefined by v2, but our writer
    # deliberately uses the same deterministic fallback as the reader.
    padded = np.frombuffer((path / "2").read_bytes(), dtype=dtype)
    expected_padding = np.full(2, default, dtype=dtype)
    expected_padding[0] = values[0]
    np.testing.assert_array_equal(padded, expected_padding)
    assert json.loads(meta_path.read_text())["fill_value"] is None


def _write_minimal_processing_set_child(store, ms_name, frequencies, offset=0):
    """Write one tiny child used by direct-loader frequency-selection tests."""
    frequencies = np.asarray(frequencies, dtype=np.float64)
    shape = (1, 2, frequencies.size, 2)
    values = np.arange(np.prod(shape), dtype=np.float64).reshape(shape) + offset
    arrays = {
        "VISIBILITY": values.astype(np.complex128),
        "WEIGHT": values.astype(np.float64),
        "FLAG": np.zeros(shape, dtype=np.int8),
    }
    for name, data in arrays.items():
        array = zarr.create_array(
            f"{store}/{ms_name}/{name}",
            shape=data.shape,
            dtype=data.dtype,
            dimension_names=DIMS,
            chunks=(1, 2, 1, 2),
        )
        array[:] = data
    uvw = zarr.create_array(
        f"{store}/{ms_name}/UVW",
        shape=(1, 2, 3),
        dtype=np.float64,
        dimension_names=("time", "baseline_id", "uvw_label"),
        chunks=(1, 2, 3),
    )
    uvw[:] = 0.0
    frequency = zarr.create_array(
        f"{store}/{ms_name}/frequency",
        shape=frequencies.shape,
        dtype=frequencies.dtype,
        dimension_names=("frequency",),
        chunks=frequencies.shape,
    )
    frequency[:] = frequencies
    return arrays


def _minimal_data_group():
    return {
        "correlated_data": "VISIBILITY",
        "uvw": "UVW",
        "weight": "WEIGHT",
        "flag": "FLAG",
    }


def test_load_processing_set_supports_descending_frequency_selection(tmp_path):
    """The direct loader bounds and reorders descending child channels."""
    store = str(tmp_path / "descending.ps.zarr")
    frequencies = np.array([4.0e9, 3.0e9, 2.0e9, 1.0e9])
    arrays = _write_minimal_processing_set_child(store, "ms0", frequencies)

    loaded = load_processing_set(
        store,
        {"ms0": {"frequency": np.array([3, 2])}},
        _minimal_data_group(),
        "base",
        np.array([1.0e9, 2.0e9]),
        map_frequencies=map_visibility_frequencies_to_image,
    )["ms0"]

    np.testing.assert_array_equal(loaded.frequency, [1.0e9, 2.0e9])
    np.testing.assert_array_equal(
        loaded.VISIBILITY,
        arrays["VISIBILITY"][:, :, [3, 2], :],
    )


def test_load_processing_set_labels_each_child_in_a_multi_child_task(tmp_path):
    """Each child receives only its own frequencies when one task spans children."""
    store = str(tmp_path / "multiple.ps.zarr")
    _write_minimal_processing_set_child(store, "lower", [1.0e9, 2.0e9])
    _write_minimal_processing_set_child(store, "upper", [3.0e9, 4.0e9], offset=100)

    loaded = load_processing_set(
        store,
        {
            "lower": {"frequency": slice(0, 2)},
            "upper": {"frequency": slice(0, 2)},
        },
        _minimal_data_group(),
        "base",
        np.array([1.0e9, 2.0e9, 3.0e9, 4.0e9]),
        map_frequencies=map_visibility_frequencies_to_image,
    )

    np.testing.assert_array_equal(loaded["lower"].frequency, [1.0e9, 2.0e9])
    np.testing.assert_array_equal(loaded["upper"].frequency, [3.0e9, 4.0e9])


def test_load_processing_set_maps_children_onto_the_nearest_task_frequency(tmp_path):
    """Children whose channel centres differ slightly from the task frequencies,
    as execution blocks converted to LSRK do (a few kHz on 488 kHz channels),
    load with their own frequencies: each selected channel maps onto its
    nearest task frequency within half a channel, the rule the gridders and the
    graph's channel selection use."""
    store = str(tmp_path / "offset.ps.zarr")
    task_frequencies = np.array([231.6224e9, 231.6229e9])
    shifted = task_frequencies - np.array([1709.5, -2968.8])
    _write_minimal_processing_set_child(store, "eb0", task_frequencies)
    arrays = _write_minimal_processing_set_child(store, "eb1", shifted, offset=100)

    loaded = load_processing_set(
        store,
        {"eb0": {"frequency": slice(0, 2)}, "eb1": {"frequency": slice(0, 2)}},
        _minimal_data_group(),
        "base",
        task_frequencies,
        map_frequencies=map_visibility_frequencies_to_image,
    )

    np.testing.assert_array_equal(loaded["eb0"].frequency, task_frequencies)
    np.testing.assert_array_equal(loaded["eb1"].frequency, shifted)
    np.testing.assert_array_equal(loaded["eb1"].VISIBILITY, arrays["VISIBILITY"])


def test_load_processing_set_refuses_a_channel_far_from_every_task_frequency(
    tmp_path,
):
    """A selected channel more than half a channel from every task frequency
    is not imaged onto any of them."""
    store = str(tmp_path / "far.ps.zarr")
    _write_minimal_processing_set_child(store, "ms0", [1.0e9, 2.6e9])

    with pytest.raises(ValueError, match="half an image channel width"):
        load_processing_set(
            store,
            {"ms0": {"frequency": slice(0, 2)}},
            _minimal_data_group(),
            "base",
            np.array([1.0e9, 2.0e9]),
            map_frequencies=map_visibility_frequencies_to_image,
        )


def test_read_v3_plain(tmp_path):
    shape = (3, 5, 3)
    data = np.random.default_rng(1).standard_normal(shape).astype("<f8")
    path = str(tmp_path / "UVW")
    arr = zarr.create_array(
        path,
        shape=shape,
        chunks=shape,
        dtype="float64",
        dimension_names=("time", "baseline_id", "uvw_label"),
        compressors=zarr.codecs.ZstdCodec(),
    )
    arr[:] = data
    got, _ = read_array_region(path, {})
    assert _equal(got, data)


@pytest.mark.parametrize("fsel", [slice(0, 2), slice(1, 4)])
def test_read_v3_multi_shard(tmp_path, fsel):
    """Several shards along frequency, inner chunk = 1 channel."""
    shape = (2, 4, 4, 2)
    data = np.random.default_rng(2).standard_normal(shape).astype("<f4")
    path = str(tmp_path / "W")
    arr = zarr.create_array(
        path,
        shape=shape,
        chunks=(2, 4, 1, 2),
        shards=(2, 4, 2, 2),  # 2 shards of 2 channels each
        dtype="float32",
        dimension_names=DIMS,
    )
    arr[:] = data
    got, _ = read_array_region(path, {"frequency": fsel})
    assert _equal(got, zarr.open_array(path)[:, :, fsel, :])


def test_read_v3_fixed_length_utf32(tmp_path):
    names = np.array(
        ["DA42_W203", "DV01_A001", "PM03_T704", "DA50", "DV22"], dtype="<U9"
    )
    path = str(tmp_path / "baseline_antenna1_name")
    arr = zarr.create_array(
        path,
        shape=names.shape,
        chunks=names.shape,
        dtype=names.dtype,
        dimension_names=("baseline_id",),
        compressors=zarr.codecs.ZstdCodec(),
    )
    arr[:] = names
    got, dims = read_array_region(path, {})
    assert dims == ["baseline_id"]
    assert list(got) == list(names)


def test_read_v2_multichannel(tmp_path):
    pytest.importorskip("zarr")
    shape = (3, 5, 4, 2)
    data = np.random.default_rng(3).standard_normal(shape).astype("<f4")
    data[0, 0, 0, 0] = np.nan  # ensure NaN handling is exercised
    path = str(tmp_path / "v2arr")
    z = zarr.open(
        path,
        mode="w",
        shape=shape,
        chunks=shape,
        dtype="<f4",
        zarr_format=2,
        dimension_separator=".",
    )
    z[:] = data
    # zarr v2 needs _ARRAY_DIMENSIONS for the reader to map dims.
    z.attrs["_ARRAY_DIMENSIONS"] = list(DIMS)
    got, dims = read_array_region(path, {"frequency": slice(1, 3)})
    assert dims == list(DIMS)
    assert _equal(got, data[:, :, 1:3, :])


# --------------------------------------------------------------------------- #
# Transient-I/O (Lustre client eviction) retry in the reader
# --------------------------------------------------------------------------- #
def _sharded_store(tmp_path):
    shape = (3, 5, 4, 2)
    data = np.random.default_rng(7).standard_normal(shape).astype("<f4")
    path = str(tmp_path / "EV")
    arr = zarr.create_array(
        path,
        shape=shape,
        chunks=(3, 5, 1, 2),
        shards=(3, 5, 4, 2),
        dtype="float32",
        dimension_names=DIMS,
        compressors=zarr.codecs.ZstdCodec(),
    )
    arr[:] = data
    return path, data


def test_read_retries_transient_eviction(tmp_path, monkeypatch):
    """First preads fail like an in-flight read on an evicted Lustre client
    (ESHUTDOWN -- the job 7856457 failure mode); the reader must reopen,
    retry, and still return the correct data."""
    path, data = _sharded_store(tmp_path)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    real_pread = os.pread
    fails = {"n": 2}

    def flaky_pread(fd, n, off):
        if fails["n"] > 0:
            fails["n"] -= 1
            raise OSError(
                errno.ESHUTDOWN, "Cannot send after transport endpoint shutdown"
            )
        return real_pread(fd, n, off)

    monkeypatch.setattr(os, "pread", flaky_pread)
    got, _ = read_array_region(path, {"frequency": slice(0, 4)})
    assert fails["n"] == 0
    assert _equal(got, data)


def test_read_retry_exhaustion_raises(tmp_path, monkeypatch):
    """A persistent EIO (client never reconnects) exhausts the schedule and
    surfaces the original error."""
    path, _ = _sharded_store(tmp_path)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    monkeypatch.setattr(
        os,
        "pread",
        lambda fd, n, off: (_ for _ in ()).throw(OSError(errno.EIO, "I/O error")),
    )
    with pytest.raises(OSError) as excinfo:
        read_array_region(path, {"frequency": slice(0, 4)})
    assert excinfo.value.errno == errno.EIO


def test_read_non_transient_errno_propagates_immediately(tmp_path, monkeypatch):
    """Non-eviction errnos (here EBADF) must not be retried or slept on."""
    path, _ = _sharded_store(tmp_path)
    calls = {"n": 0}

    def bad_pread(fd, n, off):
        calls["n"] += 1
        raise OSError(errno.EBADF, "Bad file descriptor")

    monkeypatch.setattr(os, "pread", bad_pread)
    # ``time.sleep`` is process-global, so a background thread elsewhere in
    # the session (a leaked poller, say) would be recorded too. The reader's
    # retry backoff runs on the calling thread, so only count sleeps from this
    # thread, and report any other sleeper so a contaminated session shows up.
    slept, foreign = [], {}
    test_thread = threading.get_ident()

    def record_sleep(seconds):
        if threading.get_ident() == test_thread:
            slept.append(seconds)
        else:
            foreign[threading.current_thread().name] = seconds

    monkeypatch.setattr(time, "sleep", record_sleep)
    with pytest.raises(OSError):
        read_array_region(path, {"frequency": slice(0, 4)})
    assert calls["n"] == 1 and not slept
    if foreign:
        warnings.warn(
            f"time.sleep was called by other threads during this test: {foreign}",
            RuntimeWarning,
            stacklevel=1,
        )


def test_read_missing_shard_still_fills(tmp_path):
    """Absent chunk blobs are now detected via the open's ENOENT (not an
    os.path.exists pre-check); a never-written shard must still read as the
    fill value."""
    path, _ = _sharded_store(tmp_path)
    for root, _dirs, files in os.walk(path):
        for f in files:
            if f != "zarr.json":
                os.remove(os.path.join(root, f))
    got, _ = read_array_region(path, {"frequency": slice(0, 4)})
    assert _equal(got, np.zeros_like(got))


def _chunk_files(store):
    """Every data (chunk/shard) file under a store, i.e. everything but metadata."""
    return sorted(
        os.path.join(root, f)
        for root, _dirs, files in os.walk(store)
        for f in files
        if f != "zarr.json"
    )


def test_read_short_pread_is_retried(tmp_path, monkeypatch):
    """A short ``pread`` (Lustre eviction window: fewer bytes than requested,
    NO error raised) must be detected, retried with a fresh descriptor, and
    still return correct data -- previously the truncated buffer went straight
    to the decoder and killed the task with 'invalid input data'."""
    path, data = _sharded_store(tmp_path)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    real_pread = os.pread
    state = {"calls": 0, "truncated": 0}
    lock = threading.Lock()

    def flaky_pread(fd, n, off):
        raw = real_pread(fd, n, off)
        # Truncate one inner-chunk read (call 1 is the shard index) once;
        # every pread after that is honest. Inner chunks are read concurrently.
        with lock:
            state["calls"] += 1
            truncate = state["calls"] >= 2 and not state["truncated"]
            state["truncated"] |= truncate
        return raw[:-1] if truncate else raw

    monkeypatch.setattr(os, "pread", flaky_pread)
    got, _ = read_array_region(path, {"frequency": slice(0, 4)})
    assert state["truncated"] == 1
    assert _equal(got, data)


def test_read_corrupt_inner_chunk_raises_labeled_eio(tmp_path, monkeypatch):
    """Genuine on-disk corruption must exhaust the retry schedule and surface
    as OSError(EIO) NAMING the shard file and inner chunk (not as a bare
    numcodecs 'Zstd decompression error')."""
    path, _ = _sharded_store(tmp_path)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    (shard_file,) = _chunk_files(path)
    with open(shard_file, "r+b") as fh:  # first blob starts at offset 0
        fh.write(b"\xde\xad\xbe\xef")
    with pytest.raises(OSError) as excinfo:
        read_array_region(path, {"frequency": slice(0, 4)})
    assert excinfo.value.errno == errno.EIO
    msg = str(excinfo.value)
    assert "decode of inner chunk" in msg and shard_file in msg


def test_read_truncated_shard_raises_labeled_eio(tmp_path, monkeypatch):
    """A shard file smaller than its own index (truncated write) must surface
    as OSError(EIO) naming the file, not as an unlabeled struct/pread error."""
    path, _ = _sharded_store(tmp_path)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    (shard_file,) = _chunk_files(path)
    os.truncate(shard_file, 10)
    with pytest.raises(OSError) as excinfo:
        read_array_region(path, {"frequency": slice(0, 4)})
    assert excinfo.value.errno == errno.EIO
    msg = str(excinfo.value)
    assert "smaller than its index" in msg and shard_file in msg


def test_read_corrupt_plain_chunk_raises_labeled_eio(tmp_path, monkeypatch):
    """The plain (non-sharded) branch gets the same treatment: a corrupt chunk
    blob surfaces as OSError(EIO) naming the chunk file, after retries."""
    shape = (3, 5, 3)
    data = np.random.default_rng(11).standard_normal(shape).astype("<f8")
    path = str(tmp_path / "UVW")
    arr = zarr.create_array(
        path,
        shape=shape,
        chunks=shape,
        dtype="float64",
        dimension_names=("time", "baseline_id", "uvw_label"),
        compressors=zarr.codecs.ZstdCodec(),
    )
    arr[:] = data
    monkeypatch.setattr(time, "sleep", lambda s: None)
    (chunk_file,) = _chunk_files(path)
    with open(chunk_file, "r+b") as fh:
        fh.write(b"\xde\xad\xbe\xef")
    with pytest.raises(OSError) as excinfo:
        read_array_region(path, {})
    assert excinfo.value.errno == errno.EIO
    assert "decode of chunk" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# Direct chunk writer
# --------------------------------------------------------------------------- #
def _make_image_store(
    tmp_path,
    compressor,
    freq_chunks,
    variables=("sky_residual",),
    image_chunking=None,
    image_sharding=None,
    image_size=16,
):
    store = str(tmp_path / "img.zarr")
    zarr.open_group(store, mode="w")
    shape_dict = {
        "time": 1,
        "frequency": sum(len(c) for c in freq_chunks),
        "polarization": 2,
        "l": image_size,
        "m": image_size,
    }
    parallel_coords = {"frequency": {"data_chunks": freq_chunks}}
    create_empty_data_variables_on_disk(
        store,
        list(variables),
        shape_dict=shape_dict,
        parallel_coords=parallel_coords,
        compressor=compressor,
        double_precision=False,
        data_variable_definitions="imaging",
        image_chunking=image_chunking,
        image_sharding=image_sharding,
    )
    return store


@pytest.mark.parametrize("processing_function_threads", [1, 4])
@pytest.mark.parametrize(
    "compressor",
    [None, zarr.codecs.BloscCodec(cname="lz4", clevel=5)],
    ids=["uncompressed", "blosc"],
)
def test_write_roundtrip(tmp_path, compressor, processing_function_threads):
    # 3 equal chunks of 2 channels; write three variables so the threaded
    # (per-variable) path is exercised.
    freq_chunks = [list(range(2)), list(range(2)), list(range(2))]
    variables = ["sky_residual", "sky_model", "point_spread_function"]
    store = _make_image_store(tmp_path, compressor, freq_chunks, variables)
    rng = np.random.default_rng(4)
    vals = {v: rng.standard_normal((1, 2, 2, 16, 16)).astype("<f4") for v in variables}
    img = xr.Dataset(
        {
            v.upper(): (["time", "frequency", "polarization", "l", "m"], vals[v])
            for v in variables
        }
    )
    task_coords = {"frequency": {"slice": slice(2, 4), "data": [0, 1]}}
    write_zarr(
        store,
        variables,
        task_coords,
        img,
        processing_function_threads=processing_function_threads,
    )
    for v in variables:
        back = zarr.open_array(store + "/" + v.upper())[:, 2:4, :, :, :]
        assert _equal(back, vals[v])


@pytest.mark.parametrize(
    "dtype, fill",
    [("float32", float("nan")), ("complex64", 2 - 3j), ("complex128", 2 - 3j)],
)
@pytest.mark.parametrize("hex_fill", [False, True])
def test_write_roundtrip_edge_chunk(tmp_path, dtype, fill, hex_fill):
    """Last chunk is partial (5 channels, chunk size 2): pad to full chunk."""
    freq_chunks = [list(range(2)), list(range(2)), list(range(1))]
    store = _make_image_store(tmp_path, None, freq_chunks)
    zarr.create_array(
        store + "/SKY_RESIDUAL",
        shape=(1, 5, 2, 16, 16),
        chunks=(1, 2, 2, 16, 16),
        dtype=dtype,
        fill_value=fill,
        dimension_names=("time", "frequency", "polarization", "l", "m"),
        overwrite=True,
    )
    if hex_fill:
        from pathlib import Path

        meta_path = Path(store) / "SKY_RESIDUAL" / "zarr.json"
        meta = json.loads(meta_path.read_text())
        meta["fill_value"] = (
            ["0x7fc00000", "0x00000000"]
            if dtype.startswith("complex")
            else "0x7fc00000"
        )
        meta_path.write_text(json.dumps(meta))
    vals = np.random.default_rng(5).standard_normal((1, 1, 2, 16, 16)).astype(dtype)
    img = xr.Dataset(
        {"SKY_RESIDUAL": (["time", "frequency", "polarization", "l", "m"], vals)}
    )
    task_coords = {"frequency": {"slice": slice(4, 5), "data": [0]}}
    write_zarr(store, ["sky_residual"], task_coords, img)
    back = zarr.open_array(store + "/SKY_RESIDUAL")[:, 4:5, :, :, :]
    assert _equal(back, vals)


@pytest.mark.parametrize("layout", ["v2", "v3", "sharded"])
@pytest.mark.parametrize("dtype", ["complex64", "complex128"])
@pytest.mark.parametrize(
    "fill",
    [2 - 3j, complex(float("nan"), float("nan")), complex(float("nan"), float("inf"))],
)
def test_complex_uv_edge_padding(tmp_path, layout, dtype, fill):
    """Partial u/v edge chunks retain complex fills in all storage layouts."""
    from astroviper.utils.io.chunk_io.zarr_chunks import precreate_sharded_files

    path = tmp_path / "VISIBILITY"
    dims = ("time", "frequency", "polarization", "u", "v")
    shape = (1, 1, 1, 3, 5)
    chunks = (1, 1, 1, 2, 2)
    kwargs = {"dimension_names": dims}
    if layout == "v2":
        kwargs = {"zarr_format": 2}
    elif layout == "sharded":
        kwargs["shards"] = (1, 1, 1, 4, 4)
    arr = zarr.create_array(
        str(path),
        shape=shape,
        chunks=chunks,
        dtype=dtype,
        fill_value=fill,
        compressors=None,
        **kwargs,
    )
    if layout == "v2":
        arr.attrs["_ARRAY_DIMENSIONS"] = list(dims)
    elif layout == "sharded":
        # The fixed-slot writer requires the CRC-free index used by the
        # production image/cache creation path. No data have been written yet.
        meta_path = path / "zarr.json"
        meta = json.loads(meta_path.read_text())
        meta["codecs"][0]["configuration"]["index_codecs"] = [
            {"name": "bytes", "configuration": {"endian": "little"}}
        ]
        meta_path.write_text(json.dumps(meta))
        precreate_sharded_files(str(path))

    values = np.full((1, 1, 1, 1, 1), 7 - 11j, dtype=dtype)
    image = xr.Dataset({"VISIBILITY": (dims, values)})
    task_coords = {"u": {"slice": slice(2, 3)}, "v": {"slice": slice(4, 5)}}
    writer = write_zarr_sharded if layout == "sharded" else write_zarr
    writer(str(tmp_path), ["visibility"], task_coords, image)

    expected = np.full(shape, fill, dtype=dtype)
    expected[..., 2:3, 4:5] = values
    back = zarr.open_array(str(path), mode="r")[:]
    ours, _ = read_array_region(str(path), {})
    assert _equal(back, expected)
    assert _equal(ours, expected)

    # Inspect padding beyond BOTH logical u/v edges, which ordinary array
    # reads omit. Each file is uncompressed; sharded blobs use an index offset.
    if layout == "sharded":
        with (path / "c/0/0/0/0/1").open("rb") as fh:
            fh.seek(-4 * 16, os.SEEK_END)
            index = np.frombuffer(fh.read(4 * 16), dtype="<u8").reshape(4, 2)
            offset, length = map(int, index[2])  # Inner u/v position (1, 0).
            fh.seek(offset)
            blob = fh.read(length)
    else:
        key = "0.0.0.1.2" if layout == "v2" else "c/0/0/0/1/2"
        blob = (path / key).read_bytes()
    padded = np.frombuffer(blob, dtype=dtype).reshape(chunks)
    expected_padding = np.full(chunks, fill, dtype=dtype)
    expected_padding[..., :1, :1] = values
    assert _equal(padded, expected_padding)


@pytest.mark.parametrize("processing_function_threads", [1, 4])
@pytest.mark.parametrize(
    "compressor",
    [None, zarr.codecs.BloscCodec(cname="lz4", clevel=5)],
    ids=["uncompressed", "blosc"],
)
def test_write_roundtrip_sharded(tmp_path, compressor, processing_function_threads):
    """Sharded writer: many single-channel tasks write concurrently into shared,
    pre-created shard files; read back correctly by stock zarr AND our reader;
    the last (partial) shard and an unwritten channel are handled; the file count
    is reduced (fewer shard files than channels)."""
    import glob

    nfreq, shard = 5, 2  # 5 channels, 2/shard -> ceil(5/2) = 3 shard files/variable
    freq_chunks = [[c] for c in range(nfreq)]  # 1 channel per imaging chunk (inner=1)
    variables = ["sky_residual", "point_spread_function"]
    store = _make_image_store(
        tmp_path,
        compressor,
        freq_chunks,
        variables,
        image_sharding={"frequency": shard},
    )
    rng = np.random.default_rng(11)
    vals = {
        v: rng.standard_normal((1, nfreq, 2, 16, 16)).astype("<f4") for v in variables
    }

    def _write(k):
        img = xr.Dataset(
            {
                v.upper(): (
                    ["time", "frequency", "polarization", "l", "m"],
                    vals[v][:, k : k + 1, :, :, :],
                )
                for v in variables
            }
        )
        write_zarr_sharded(
            store,
            variables,
            {"frequency": {"slice": slice(k, k + 1)}},
            img,
            processing_function_threads=processing_function_threads,
        )

    # Write channels 0..3 concurrently; leave channel 4 UNWRITTEN.
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_write, range(nfreq - 1)))

    for v in variables:
        apath = store + "/" + v.upper()
        z = zarr.open_array(apath)[:]  # stock zarr reader
        ours, _ = read_array_region(apath, {})  # our reader
        for k in range(nfreq - 1):
            assert _equal(z[:, k], vals[v][:, k]) and _equal(ours[:, k], vals[v][:, k])
        # Unwritten channel 4 reads back as fill (nan) both ways.
        assert np.isnan(z[:, 4]).all() and np.isnan(ours[:, 4]).all()
        # Actually sharded: 3 shard files, not 5 one-file-per-channel.
        n_files = len(
            [
                f
                for f in glob.glob(apath + "/c/**", recursive=True)
                if __import__("os").path.isfile(f)
            ]
        )
        assert n_files == 3, f"{v}: expected 3 shard files, got {n_files}"


def test_sharded_slot_overflow_raises(tmp_path):
    """A compressed inner chunk that would exceed its fixed slot raises clearly
    rather than corrupting the shard (guarded in _ShardSlot)."""
    from astroviper.utils.io.chunk_io import zarr_chunks

    store = _make_image_store(
        tmp_path, None, [[0], [1]], ["sky_residual"], image_sharding={"frequency": 2}
    )
    vals = np.random.default_rng(12).standard_normal((1, 1, 2, 16, 16)).astype("<f4")
    img = xr.Dataset(
        {"SKY_RESIDUAL": (["time", "frequency", "polarization", "l", "m"], vals)}
    )
    # Force a tiny slot so the (uncompressed) chunk cannot fit.
    orig = zarr_chunks._shard_slot_size
    zarr_chunks._shard_slot_size = lambda meta: 16
    try:
        with pytest.raises(ValueError, match="shard slot"):
            write_zarr_sharded(
                store, ["sky_residual"], {"frequency": {"slice": slice(0, 1)}}, img
            )
    finally:
        zarr_chunks._shard_slot_size = orig


# --------------------------------------------------------------------------- #
# Full processing-set reconstruction
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("processing_function_threads", [1, 4])
@pytest.mark.parametrize("load_correlated_data", [True, False])
def test_load_processing_set_reconstruction(
    tmp_path,
    processing_function_threads,
    load_correlated_data,
):
    ntime, nbl, nfreq, npol = 2, 6, 4, 2
    rng = np.random.default_rng(6)
    store = str(tmp_path / "ps.zarr")
    ms_name = "ms0"
    ms_path = f"{store}/{ms_name}"

    def _write(name, data, dims, **kw):
        kw.setdefault("chunks", data.shape)
        a = zarr.create_array(
            f"{ms_path}/{name}",
            shape=data.shape,
            dtype=data.dtype,
            dimension_names=dims,
            **kw,
        )
        a[:] = data

    vis = rng.standard_normal((ntime, nbl, nfreq, npol)).astype("<c8")
    uvw = rng.standard_normal((ntime, nbl, 3)).astype("<f8")
    weight = rng.standard_normal((ntime, nbl, nfreq, npol)).astype("<f4")
    flag = (rng.random((ntime, nbl, nfreq, npol)) > 0.5).astype("|i1")
    _write("VISIBILITY", vis, DIMS, shards=vis.shape, chunks=(ntime, nbl, 1, npol))
    _write("UVW", uvw, ("time", "baseline_id", "uvw_label"))
    _write("WEIGHT", weight, DIMS, shards=weight.shape, chunks=(ntime, nbl, 1, npol))
    _write("FLAG", flag, DIMS)
    ant1 = np.array(["A", "A", "B", "B", "C", "C"], dtype="<U4")
    ant2 = np.array(["A", "B", "B", "C", "C", "A"], dtype="<U4")
    _write("baseline_antenna1_name", ant1, ("baseline_id",))
    _write("baseline_antenna2_name", ant2, ("baseline_id",))

    data_group = {
        "correlated_data": "VISIBILITY",
        "uvw": "UVW",
        "weight": "WEIGHT",
        "flag": "FLAG",
    }
    freq_values = np.linspace(1.0e9, 1.3e9, nfreq)[1:3]  # task selects channels 1:3
    sel = {ms_name: {"frequency": slice(1, 3)}}

    ps = load_processing_set(
        store,
        sel,
        data_group,
        "base",
        freq_values,
        "linear",
        processing_function_threads=processing_function_threads,
        load_correlated_data=load_correlated_data,
        map_frequencies=map_visibility_frequencies_to_image,
    )
    ms = ps[ms_name]
    if load_correlated_data:
        assert _equal(ms["VISIBILITY"].values, vis[:, :, 1:3, :])
    else:
        assert "VISIBILITY" not in ms
    assert _equal(ms["UVW"].values, uvw)
    assert _equal(ms["WEIGHT"].values, weight[:, :, 1:3, :])
    assert _equal(ms["FLAG"].values, flag[:, :, 1:3, :])
    assert _equal(ms.frequency.values, freq_values)
    assert list(ms.polarization.values) == ["XX", "YY"]
    assert list(ms["baseline_antenna1_name"].values) == list(ant1)
    assert ms.attrs["data_groups"]["base"]["correlated_data"] == "VISIBILITY"

    # The science writes WEIGHT_IMAGING back; the reconstructed tree must allow it.
    ps[ms_name]["WEIGHT_IMAGING"] = xr.ones_like(ms["WEIGHT"])
    assert "WEIGHT_IMAGING" in ps[ms_name].dataset.data_vars

    # drop_auto_correlations: antenna1 != antenna2 keeps the 3 cross-corrs.
    mask = ms["baseline_antenna1_name"] != ms["baseline_antenna2_name"]
    assert int(mask.sum()) == 3


@pytest.mark.parametrize("load_correlated_data", [True, False])
def test_load_processing_set_selects_the_needed_correlations(
    tmp_path, load_correlated_data
):
    """A ``polarization`` entry in the selection keeps only those correlations
    (the parallel hands of four-correlation data for Stokes I, Q)."""
    ntime, nbl, nfreq, npol = 2, 3, 4, 4
    rng = np.random.default_rng(8)
    store = str(tmp_path / "ps.zarr")
    ms_name = "ms0"
    arrays = {
        "VISIBILITY": rng.standard_normal((ntime, nbl, nfreq, npol)).astype("<c8"),
        "WEIGHT": rng.standard_normal((ntime, nbl, nfreq, npol)).astype("<f4"),
        "FLAG": (rng.random((ntime, nbl, nfreq, npol)) > 0.5).astype("|i1"),
    }
    uvw = rng.standard_normal((ntime, nbl, 3)).astype("<f8")
    for name, data in arrays.items():
        # Cached-grid loading must succeed without an observed visibility store.
        if name == "VISIBILITY" and not load_correlated_data:
            continue
        array = zarr.create_array(
            f"{store}/{ms_name}/{name}",
            shape=data.shape,
            dtype=data.dtype,
            dimension_names=DIMS,
            chunks=(ntime, nbl, 1, npol),
        )
        array[:] = data
    array = zarr.create_array(
        f"{store}/{ms_name}/UVW",
        shape=uvw.shape,
        dtype=uvw.dtype,
        dimension_names=("time", "baseline_id", "uvw_label"),
        chunks=uvw.shape,
    )
    array[:] = uvw
    data_group = {
        "correlated_data": "VISIBILITY",
        "uvw": "UVW",
        "weight": "WEIGHT",
        "flag": "FLAG",
    }
    freq_values = np.linspace(1.0e9, 1.3e9, nfreq)[1:3]

    everything = load_processing_set(
        store,
        {ms_name: {"frequency": slice(1, 3)}},
        data_group,
        "base",
        freq_values,
        load_correlated_data=load_correlated_data,
        map_frequencies=map_visibility_frequencies_to_image,
    )[ms_name]
    assert list(everything.polarization.values) == ["XX", "XY", "YX", "YY"]

    selection = {ms_name: {"frequency": slice(1, 3), "polarization": [0, 3]}}
    ms = load_processing_set(
        store,
        selection,
        data_group,
        "base",
        freq_values,
        load_correlated_data=load_correlated_data,
        map_frequencies=map_visibility_frequencies_to_image,
    )[ms_name]
    assert list(ms.polarization.values) == ["XX", "YY"]
    assert ("VISIBILITY" in everything) == load_correlated_data
    assert ("VISIBILITY" in ms) == load_correlated_data
    for name, data in arrays.items():
        if name == "VISIBILITY" and not load_correlated_data:
            continue
        assert _equal(ms[name].values, data[:, :, 1:3, :][..., [0, 3]]), name
        assert ms[name].values.flags["C_CONTIGUOUS"]
    assert _equal(ms["UVW"].values, uvw)


# --------------------------------------------------------------------------- #
# Transient-EIO retry in the sharded pwrite path
# --------------------------------------------------------------------------- #
def _make_flaky_pwrite(monkeypatch, fail_first_n, errno_value):
    """Patch os.pwrite to raise OSError(errno_value) for the first N calls."""
    import errno as _errno  # noqa: F401
    import os

    real_pwrite = os.pwrite
    calls = {"n": 0}

    def flaky(fd, data, offset):
        calls["n"] += 1
        if calls["n"] <= fail_first_n:
            raise OSError(errno_value, "Input/output error")
        return real_pwrite(fd, data, offset)

    monkeypatch.setattr(os, "pwrite", flaky)
    return calls


def test_pwrite_eio_retry_recovers(tmp_path, monkeypatch):
    """A transient EIO burst (first two pwrite calls) heals on retry with a
    fresh fd, and both ranges land correctly."""
    import errno

    from astroviper.utils.io.chunk_io.zarr_chunks import (
        pwrite_with_retry,
    )

    monkeypatch.setattr("time.sleep", lambda s: None)  # no real backoff in tests
    shard = tmp_path / "c0"
    shard.write_bytes(b"\0" * 64)
    calls = _make_flaky_pwrite(monkeypatch, 2, errno.EIO)

    pwrite_with_retry(str(shard), [(0, b"payload!"), (32, b"index")], "create")

    raw = shard.read_bytes()
    assert raw[:8] == b"payload!"
    assert raw[32:37] == b"index"
    assert calls["n"] > 2  # retried past the failures


def test_a_repeated_write_does_not_keep_its_data(tmp_path, monkeypatch):
    """The data go with the call, also without a garbage collection."""
    import errno
    import gc
    import weakref

    from astroviper.utils.io.chunk_io.zarr_chunks import pwrite_with_retry

    monkeypatch.setattr("time.sleep", lambda s: None)
    shard = tmp_path / "c0"
    shard.write_bytes(b"\0" * 64)
    calls = _make_flaky_pwrite(monkeypatch, 2, errno.EIO)
    payload = np.arange(8, dtype=np.uint8)
    is_alive = weakref.ref(payload)
    gc.disable()
    try:
        pwrite_with_retry(str(shard), [(0, payload)], "create")
        del payload
        assert is_alive() is None
    finally:
        gc.enable()
    assert calls["n"] == 3
    assert shard.read_bytes()[:8] == bytes(range(8))


def test_pwrite_eio_retry_exhausts_and_raises(tmp_path, monkeypatch):
    """Persistent EIO raises after the retry schedule is exhausted."""
    import errno

    from astroviper.utils.io.chunk_io.zarr_chunks import (
        EIO_RETRY_BACKOFF_SECONDS,
        pwrite_with_retry,
    )

    monkeypatch.setattr("time.sleep", lambda s: None)
    shard = tmp_path / "c0"
    shard.write_bytes(b"\0" * 64)
    calls = _make_flaky_pwrite(monkeypatch, 10_000, errno.EIO)

    with pytest.raises(OSError) as excinfo:
        pwrite_with_retry(str(shard), [(0, b"payload!"), (32, b"index")], "create")
    assert excinfo.value.errno == errno.EIO
    # one pwrite attempt per open (the first of the pair fails each time)
    assert calls["n"] == 1 + len(EIO_RETRY_BACKOFF_SECONDS)


def test_pwrite_non_eio_oserror_propagates_immediately(tmp_path, monkeypatch):
    """Only EIO is retried; e.g. ENOSPC must fail fast."""
    import errno

    from astroviper.utils.io.chunk_io.zarr_chunks import (
        pwrite_with_retry,
    )

    monkeypatch.setattr("time.sleep", lambda s: None)
    shard = tmp_path / "c0"
    shard.write_bytes(b"\0" * 64)
    calls = _make_flaky_pwrite(monkeypatch, 10_000, errno.ENOSPC)

    with pytest.raises(OSError) as excinfo:
        pwrite_with_retry(str(shard), [(0, b"payload!"), (32, b"index")], "create")
    assert excinfo.value.errno == errno.ENOSPC
    assert calls["n"] == 1  # no retry


def test_pwrite_missing_shard_keeps_actionable_error(tmp_path):
    from astroviper.utils.io.chunk_io.zarr_chunks import (
        pwrite_with_retry,
    )

    with pytest.raises(FileNotFoundError, match="precreate_sharded_files"):
        pwrite_with_retry(
            str(tmp_path / "missing"), [(0, b"x")], "precreate_sharded_files"
        )


def _make_flaky_close(monkeypatch, fail_first_n, errno_value):
    """Patch os.close to ACTUALLY close the fd, then raise OSError for the
    first N calls — mirroring Linux semantics where a failing close() (e.g. a
    Lustre writeback EIO after an eviction) still releases the descriptor."""
    import os

    real_close = os.close
    calls = {"n": 0}

    def flaky(fd):
        calls["n"] += 1
        real_close(fd)
        if calls["n"] <= fail_first_n:
            raise OSError(errno_value, "Input/output error")

    monkeypatch.setattr(os, "close", flaky)
    return calls


def test_close_eio_after_successful_pwrites_retries(tmp_path, monkeypatch):
    """An eviction can surface failed writeback as EIO at close() even though
    both pwrites succeeded. The data may not be durable,
    so the write must be redone on a fresh descriptor — not swallowed, and
    not allowed to escape the retry loop."""
    import errno

    from astroviper.utils.io.chunk_io.zarr_chunks import (
        pwrite_with_retry,
    )

    monkeypatch.setattr("time.sleep", lambda s: None)
    shard = tmp_path / "c0"
    shard.write_bytes(b"\0" * 64)
    calls = _make_flaky_close(monkeypatch, 1, errno.EIO)

    pwrite_with_retry(str(shard), [(0, b"payload!"), (32, b"index")], "create")

    raw = shard.read_bytes()
    assert raw[:8] == b"payload!"
    assert raw[32:37] == b"index"
    assert calls["n"] == 2  # first close failed transiently; retry's close won


def test_close_non_transient_error_propagates_immediately(tmp_path, monkeypatch):
    """A non-eviction close error (e.g. EDQUOT) must fail fast, not retry."""
    import errno

    from astroviper.utils.io.chunk_io.zarr_chunks import (
        pwrite_with_retry,
    )

    monkeypatch.setattr("time.sleep", lambda s: None)
    shard = tmp_path / "c0"
    shard.write_bytes(b"\0" * 64)
    calls = _make_flaky_close(monkeypatch, 10_000, errno.EDQUOT)

    with pytest.raises(OSError) as excinfo:
        pwrite_with_retry(str(shard), [(0, b"payload!"), (32, b"index")], "create")
    assert excinfo.value.errno == errno.EDQUOT
    assert calls["n"] == 1  # no retry


# --------------------------------------------------------------------------- #
# Shard-aware task priorities
# --------------------------------------------------------------------------- #
def test_compute_shard_task_priorities_wave_order(tmp_path):
    """6 single-channel chunks, 2 channels/shard -> 3 shards (ips=2). Ranks must
    interleave shards: rank = within * n_shards + shard, priority = -rank, so
    the dispatch order (descending priority) steps through every shard once
    before revisiting one -- exactly the writer's shard arithmetic."""
    from astroviper.utils.io.chunk_io import compute_shard_task_priorities

    freq_chunks = [[c] for c in range(6)]
    store = _make_image_store(
        tmp_path, None, freq_chunks, image_sharding={"frequency": 2}
    )

    node_task_data_mapping = {
        i: {"task_coords": {"frequency": {"slice": slice(i, i + 1), "data": [i]}}}
        for i in range(6)
    }
    priorities = compute_shard_task_priorities(
        store, "sky_residual", node_task_data_mapping
    )
    # task i: shard = i // 2, within = i % 2, rank = (i % 2) * 3 + i // 2.
    assert priorities == {0: 0, 1: -3, 2: -1, 3: -4, 4: -2, 5: -5}
    # Dispatch order (higher priority first): each wave of 3 hits all 3 shards.
    order = sorted(priorities, key=lambda t: -priorities[t])
    assert order == [0, 2, 4, 1, 3, 5]
    shards_first_wave = {t // 2 for t in order[:3]}
    assert shards_first_wave == {0, 1, 2}


def test_compute_shard_task_priorities_unsharded_returns_none(tmp_path):
    """A plain (non-sharded) array has no shard layout -> None (no reordering)."""
    from astroviper.utils.io.chunk_io import compute_shard_task_priorities

    freq_chunks = [[c] for c in range(4)]
    store = _make_image_store(tmp_path, None, freq_chunks, image_sharding=None)
    mapping = {
        i: {"task_coords": {"frequency": {"slice": slice(i, i + 1)}}} for i in range(4)
    }
    assert compute_shard_task_priorities(store, "sky_residual", mapping) is None


# --------------------------------------------------------------------------- #
# Shard -> OST recording (lfs getstripe)
# --------------------------------------------------------------------------- #
def _fake_getstripe_output(paths, ost_of):
    """Canonical ``lfs getstripe`` layout report for each path."""
    blocks = []
    for p in paths:
        ost = ost_of(p)
        blocks.append(
            f"{p}\n"
            "lmm_stripe_count:  1\n"
            "lmm_stripe_size:   1048576\n"
            "lmm_pattern:       raid0\n"
            "lmm_layout_gen:    0\n"
            f"lmm_stripe_offset: {ost}\n"
            "\tobdidx\t\t objid\t\t objid\t\t group\n"
            f"\t    {ost}\t      1234567\t    0x12d687\t             0\n"
        )
    return "\n".join(blocks)


def test_parse_lfs_getstripe():
    from astroviper.utils.io.chunk_io.zarr_chunks import _parse_lfs_getstripe

    paths = ["/scratch/store/VAR/c/0/0", "/scratch/store/VAR/c/0/1"]
    text = _fake_getstripe_output(paths, ost_of=lambda p: 40 + int(p[-1]))
    parsed = _parse_lfs_getstripe(text, paths)
    assert parsed == {
        paths[0]: {"stripe_count": 1, "ost_indices": [40]},
        paths[1]: {"stripe_count": 1, "ost_indices": [41]},
    }


def test_record_shard_ost_map(tmp_path, monkeypatch):
    """With a fake ``lfs``: one row per pre-created shard file per sharded
    variable, OSTs parsed from getstripe, saved as the sibling feather."""
    import subprocess
    from types import SimpleNamespace

    import pandas as pd

    from astroviper.utils.io.chunk_io import record_shard_ost_map

    def fake_run(cmd, **kwargs):
        assert cmd[:2] == ["lfs", "getstripe"]
        # Deterministic OST per file: its index in the argument list, mod 4.
        ost_of = {p: i % 4 for i, p in enumerate(cmd[2:])}
        return SimpleNamespace(
            returncode=0,
            stdout=_fake_getstripe_output(cmd[2:], ost_of=ost_of.get),
            stderr="",
        )

    # Patch BEFORE creating the store: create_empty_data_variables_on_disk
    # itself calls record_shard_ost_map after pre-creating the shard files, and
    # on a real Lustre host that call would otherwise use the real lfs.
    monkeypatch.setattr("shutil.which", lambda name: "/fake/lfs")
    monkeypatch.setattr(subprocess, "run", fake_run)

    nfreq, shard = 5, 2  # ceil(5/2) = 3 shard files per variable
    freq_chunks = [[c] for c in range(nfreq)]
    variables = ["sky_residual", "point_spread_function"]
    store = _make_image_store(
        tmp_path, None, freq_chunks, variables, image_sharding={"frequency": shard}
    )

    df = record_shard_ost_map(store, ["SKY_RESIDUAL", "POINT_SPREAD_FUNCTION"])
    assert df is not None
    assert sorted(df["variable"].unique()) == ["POINT_SPREAD_FUNCTION", "SKY_RESIDUAL"]
    assert len(df) == 6  # 3 shard files x 2 variables
    assert df["ost_index"].tolist() == [0, 1, 2, 3, 0, 1]
    assert (df["stripe_count"] == 1).all()
    # Shard indices enumerate the frequency-axis shard grid (axis 1 of 5 axes).
    freq_shard_indices = [
        si[1] for si in df[df["variable"] == "SKY_RESIDUAL"]["shard_index"]
    ]
    assert freq_shard_indices == [0, 1, 2]
    # Saved as a sibling feather of the store, round-trippable.
    sibling = store.rstrip("/") + "_shard_osts.ft"
    assert os.path.exists(sibling)
    back = pd.read_feather(sibling)
    assert back["ost_index"].tolist() == [0, 1, 2, 3, 0, 1]


def test_record_shard_ost_map_without_lfs(tmp_path, monkeypatch):
    """No ``lfs`` on PATH (any non-Lustre host) -> returns None, writes nothing."""
    from astroviper.utils.io.chunk_io import record_shard_ost_map

    # Patch BEFORE creating the store (store creation triggers the io-level
    # record_shard_ost_map call, which on a Lustre host would write the sibling).
    monkeypatch.setattr("shutil.which", lambda name: None)
    freq_chunks = [[c] for c in range(4)]
    store = _make_image_store(
        tmp_path, None, freq_chunks, image_sharding={"frequency": 2}
    )
    assert record_shard_ost_map(store, ["SKY_RESIDUAL"]) is None
    assert not os.path.exists(store.rstrip("/") + "_shard_osts.ft")


def test_parse_lfs_getstripe_composite_pfl_layout():
    """PFL/composite output: OSTs live in ``l_ost_idx:`` object rows and
    ``lmm_stripe_count`` appears once per component (first one must win)."""
    from astroviper.utils.io.chunk_io.zarr_chunks import _parse_lfs_getstripe

    path = "/scratch/store/VAR/c/0/0"
    text = (
        f"{path}\n"
        "  lcm_layout_gen:    3\n"
        "  lcm_mirror_count:  1\n"
        "  lcm_entry_count:   2\n"
        "    lcme_id:             1\n"
        "    lcme_extent.e_start: 0\n"
        "      lmm_stripe_count:  1\n"
        "      lmm_stripe_size:   1048576\n"
        "      lmm_pattern:       raid0\n"
        "      lmm_stripe_offset: 5\n"
        "      lmm_objects:\n"
        "      - 0: { l_ost_idx: 5, l_fid: [0x100050000:0x20f0:0x0] }\n"
        "    lcme_id:             2\n"
        "    lcme_extent.e_start: 1073741824\n"
        "      lmm_stripe_count:  4\n"
        "      lmm_stripe_size:   1048576\n"
        "      lmm_pattern:       raid0\n"
        "      lmm_stripe_offset: -1\n"
    )
    parsed = _parse_lfs_getstripe(text, [path])
    assert parsed[path]["ost_indices"] == [5]
    assert parsed[path]["stripe_count"] == 1


# --------------------------------------------------------------------------- #
# image_chunking: a task's region spans SEVERAL on-disk chunks
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("processing_function_threads", [1, 4])
def test_write_roundtrip_image_chunking(tmp_path, processing_function_threads):
    """Plain-Zarr writer with image_chunking: each task's region is
    split into several chunk files (l/m sub-chunking + frequency finer than the
    per-task chunk) and still round-trips through stock zarr."""
    import glob

    freq_chunks = [list(range(2)), list(range(2))]  # 2 tasks x 2 channels
    variables = ["sky_residual", "sky_model"]
    store = _make_image_store(
        tmp_path,
        zarr.codecs.BloscCodec(cname="lz4", clevel=5),
        freq_chunks,
        variables,
        image_chunking={"l": 8, "m": 8, "frequency": 1},
    )
    rng = np.random.default_rng(21)
    vals = {v: rng.standard_normal((1, 2, 2, 16, 16)).astype("<f4") for v in variables}
    img = xr.Dataset(
        {
            v.upper(): (["time", "frequency", "polarization", "l", "m"], vals[v])
            for v in variables
        }
    )
    task_coords = {"frequency": {"slice": slice(2, 4), "data": [0, 1]}}
    write_zarr(
        store,
        variables,
        task_coords,
        img,
        processing_function_threads=processing_function_threads,
    )
    for v in variables:
        apath = store + "/" + v.upper()
        back = zarr.open_array(apath)[:, 2:4, :, :, :]
        assert _equal(back, vals[v])
        ours, _ = read_array_region(apath, {"frequency": slice(2, 4)})
        assert _equal(ours, vals[v])
        # 2 freq x 2 l x 2 m = 8 chunk files written for this task.
        n_files = len(
            [f for f in glob.glob(apath + "/c/**", recursive=True) if os.path.isfile(f)]
        )
        assert n_files == 8, f"{v}: expected 8 chunk files, got {n_files}"


@pytest.mark.parametrize("processing_function_threads", [1, 4])
def test_write_roundtrip_sharded_image_chunking(tmp_path, processing_function_threads):
    """Sharded writer with l/m inner sub-chunking: each single-channel task
    writes several inner chunks into its shared shard file; readable by stock
    zarr AND our reader; the shard count stays one per image_sharding['frequency']."""
    import glob

    nfreq, shard = 4, 2
    freq_chunks = [[c] for c in range(nfreq)]
    variables = ["sky_residual", "point_spread_function"]
    store = _make_image_store(
        tmp_path,
        zarr.codecs.BloscCodec(cname="lz4", clevel=5),
        freq_chunks,
        variables,
        image_sharding={"frequency": shard},
        image_chunking={"l": 8, "m": 8},
    )
    rng = np.random.default_rng(22)
    vals = {
        v: rng.standard_normal((1, nfreq, 2, 16, 16)).astype("<f4") for v in variables
    }

    def _write(k):
        img = xr.Dataset(
            {
                v.upper(): (
                    ["time", "frequency", "polarization", "l", "m"],
                    vals[v][:, k : k + 1, :, :, :],
                )
                for v in variables
            }
        )
        write_zarr_sharded(
            store,
            variables,
            {"frequency": {"slice": slice(k, k + 1)}},
            img,
            processing_function_threads=processing_function_threads,
        )

    # Write channels 0..2 concurrently; leave channel 3 UNWRITTEN.
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_write, range(nfreq - 1)))

    for v in variables:
        apath = store + "/" + v.upper()
        z = zarr.open_array(apath)[:]
        ours, _ = read_array_region(apath, {})
        for k in range(nfreq - 1):
            assert _equal(z[:, k], vals[v][:, k]) and _equal(ours[:, k], vals[v][:, k])
        assert np.isnan(z[:, 3]).all() and np.isnan(ours[:, 3]).all()
        # Still one shard file per image_sharding['frequency'] channels (inner sub-chunking
        # multiplies slots per shard, not shard files).
        n_files = len(
            [f for f in glob.glob(apath + "/c/**", recursive=True) if os.path.isfile(f)]
        )
        assert n_files == 2, f"{v}: expected 2 shard files, got {n_files}"


@pytest.mark.parametrize("processing_function_threads", [1, 4])
def test_write_roundtrip_sharded_on_l_and_m(tmp_path, processing_function_threads):
    """Sharding on any dimension: shards of 2 channels x 16 l x 8 m with
    8x8 inner chunks -> 2 (frequency) x 1 (l) x 2 (m) = 4 shard files per
    variable; four single-channel tasks write their inner chunks into them
    concurrently and everything round-trips through stock zarr and our reader."""
    import glob

    nfreq = 4
    freq_chunks = [[c] for c in range(nfreq)]
    variables = ["sky_residual", "sky_model"]
    store = _make_image_store(
        tmp_path,
        zarr.codecs.BloscCodec(cname="lz4", clevel=5),
        freq_chunks,
        variables,
        image_chunking={"l": 8, "m": 8},
        image_sharding={"frequency": 2, "l": 16, "m": 8},
    )
    for v in variables:
        arr = zarr.open_array(store + "/" + v.upper())
        assert arr.shards == (1, 2, 2, 16, 8) and arr.chunks == (1, 1, 2, 8, 8)
    rng = np.random.default_rng(24)
    vals = {
        v: rng.standard_normal((1, nfreq, 2, 16, 16)).astype("<f4") for v in variables
    }

    def _write(k):
        img = xr.Dataset(
            {
                v.upper(): (
                    ["time", "frequency", "polarization", "l", "m"],
                    vals[v][:, k : k + 1, :, :, :],
                )
                for v in variables
            }
        )
        write_zarr_sharded(
            store,
            variables,
            {"frequency": {"slice": slice(k, k + 1)}},
            img,
            processing_function_threads=processing_function_threads,
        )

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_write, range(nfreq)))

    for v in variables:
        apath = store + "/" + v.upper()
        assert _equal(zarr.open_array(apath)[:], vals[v])
        ours, _ = read_array_region(apath, {})
        assert _equal(ours, vals[v])
        n_files = len(
            [f for f in glob.glob(apath + "/c/**", recursive=True) if os.path.isfile(f)]
        )
        assert n_files == 4, f"{v}: expected 4 shard files, got {n_files}"


def test_write_misaligned_region_raises(tmp_path):
    """A task region not aligned to the on-disk chunk grid must be rejected (a
    direct chunk write would clobber the neighbouring task's data)."""
    freq_chunks = [list(range(2)), list(range(2))]  # chunk grid of 2 channels
    store = _make_image_store(tmp_path, None, freq_chunks)
    vals = np.random.default_rng(23).standard_normal((1, 2, 2, 16, 16)).astype("<f4")
    img = xr.Dataset(
        {"SKY_RESIDUAL": (["time", "frequency", "polarization", "l", "m"], vals)}
    )
    task_coords = {"frequency": {"slice": slice(1, 3), "data": [0, 1]}}
    with pytest.raises(ValueError, match="not aligned"):
        write_zarr(store, ["sky_residual"], task_coords, img)


# --------------------------------------------------------------------------- #
# Lazy image reads
# --------------------------------------------------------------------------- #
_IMAGE_SELECTIONS = [
    {},
    {"frequency": slice(1, 4), "l": slice(2, 15, 3), "m": [9, 1, 5]},
    {"frequency": 2, "polarization": 1},
    {"l": slice(None, None, -2)},
    {"frequency": slice(3, 3)},
]


def _fixed_slot_image(tmp_path, n_frequency=8, shard=4, image_chunking=None):
    """A fixed-slot sharded image store written by :func:`write_zarr_sharded`."""
    from astroviper.utils.io.chunk_io import write_zarr_sharded

    store = str(tmp_path / "fixed_slot.img.zarr")
    zarr.open_group(store, mode="w")
    create_empty_data_variables_on_disk(
        store,
        ["sky_residual"],
        shape_dict={
            "time": 1,
            "frequency": n_frequency,
            "polarization": 2,
            "l": 16,
            "m": 16,
        },
        parallel_coords={
            "frequency": {"data_chunks": [[k] for k in range(n_frequency)]}
        },
        compressor=zarr.codecs.BloscCodec(cname="lz4", clevel=5),
        double_precision=False,
        data_variable_definitions="imaging",
        image_chunking=image_chunking,
        image_sharding={"frequency": shard},
    )
    dims = ["time", "frequency", "polarization", "l", "m"]
    sky = (
        np.random.default_rng(3)
        .standard_normal((1, n_frequency, 2, 16, 16))
        .astype("<f4")
    )
    for k in range(n_frequency):
        write_zarr_sharded(
            store,
            ["sky_residual"],
            {"frequency": {"slice": slice(k, k + 1)}},
            xr.Dataset({"SKY_RESIDUAL": (dims, sky[:, k : k + 1])}),
        )
    return store, sky


@pytest.mark.parametrize("selection", _IMAGE_SELECTIONS)
def test_open_image_matches_open_zarr(tmp_path, selection):
    from astroviper.utils.io.chunk_io import open_image

    store, _ = _fixed_slot_image(tmp_path, image_chunking={"l": 8, "m": 8})
    ours = open_image(store).isel(selection)
    reference = xr.open_zarr(store, chunks=None).isel(selection)
    xr.testing.assert_identical(ours.load(), reference.load())
    for key in ("chunks", "shards", "preferred_chunks", "dtype"):
        assert ours.SKY_RESIDUAL.encoding.get(key) == (
            reference.SKY_RESIDUAL.encoding.get(key)
        )


@pytest.mark.parametrize("selection", _IMAGE_SELECTIONS[:3])
def test_load_image_matches_xradio(tmp_path, selection):
    from xradio.image import load_image as xradio_load_image

    from astroviper.utils.io.chunk_io import load_image
    from tests.unit.processing_functions.image_analysis.moments_test_utils import (
        make_test_image_xds,
        write_test_image,
    )

    store = str(tmp_path / "image.img.zarr")
    write_test_image(make_test_image_xds(n_frequency=6, n_l=16, n_m=16), store)
    xradio_selection = {
        dim: sel for dim, sel in selection.items() if dim in ("frequency", "l", "m")
    }
    ours = load_image(store, xradio_selection)
    reference = xradio_load_image(store, block_des=xradio_selection)
    xr.testing.assert_identical(ours.load(), reference.load())


def test_open_image_reads_only_what_is_indexed(tmp_path, monkeypatch):
    from astroviper.utils.io.chunk_io import open_image, zarr_chunks

    store, sky = _fixed_slot_image(tmp_path)
    calls = []
    real = zarr_chunks.read_array_region

    def counting(array_path, sel):
        calls.append(dict(sel))
        return real(array_path, sel)

    monkeypatch.setattr(zarr_chunks, "read_array_region", counting)
    tile = open_image(store).SKY_RESIDUAL.isel(frequency=slice(2, 5), l=0)
    assert calls == []
    np.testing.assert_array_equal(tile.values, sky[:, 2:5, :, 0])
    assert len(calls) == 1


def test_tile_read_takes_only_the_compressed_chunks(tmp_path, monkeypatch):
    """On a file system whose ``st_blksize`` is 4 MiB (Lustre), a tile read
    from a fixed-slot sharded image store reads the shard index and each inner
    chunk's compressed bytes, not the 4 MiB a buffered ``open()`` reads."""
    import glob
    import io
    from pathlib import Path

    from astroviper.utils.io.chunk_io import open_image

    shard = 4
    store, sky = _fixed_slot_image(
        tmp_path, shard=shard, image_chunking={"l": 8, "m": 8}
    )
    # Expected reads per shard for the tile l 0..7, m 8..15: the index and
    # inner chunk (l 0, m 1) of each channel, at the lengths the index records.
    index_nbytes = 16 * shard * 2 * 2
    expected = {}
    paths = sorted(
        p
        for p in glob.glob(store + "/SKY_RESIDUAL/c/**", recursive=True)
        if os.path.isfile(p)
    )
    for path in paths:
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            f.seek(size - index_nbytes)
            index = np.frombuffer(f.read(), dtype="<u8").reshape(shard, 2, 2, 2)
        expected[os.stat(path).st_ino] = sorted(
            [(size - index_nbytes, index_nbytes)]
            + [tuple(int(v) for v in index[f, 0, 1]) for f in range(shard)]
        )

    blksize = 4 << 20
    reads = []
    real_open, real_pread = io.open, os.pread

    class LustreFileIO(io.FileIO):
        def readinto(self, buffer):
            offset = self.tell()
            n = super().readinto(buffer)
            reads.append((os.fstat(self.fileno()).st_ino, offset, n))
            return n

        def readall(self):
            offset = self.tell()
            data = super().readall()
            reads.append((os.fstat(self.fileno()).st_ino, offset, len(data)))
            return data

    def lustre_open(file, mode="r", buffering=-1, *args, **kwargs):
        if mode == "rb" and buffering == -1:
            return io.BufferedReader(LustreFileIO(file), blksize)
        return real_open(file, mode, buffering, *args, **kwargs)

    def counting_pread(fd, n, offset):
        data = real_pread(fd, n, offset)
        reads.append((os.fstat(fd).st_ino, offset, len(data)))
        return data

    monkeypatch.setattr(io, "open", lustre_open)
    monkeypatch.setattr(os, "pread", counting_pread)

    # A read the way zarr's LocalStore makes it fills the whole buffer.
    inode = os.stat(paths[0]).st_ino
    offset, nbytes = expected[inode][0]
    with Path(paths[0]).open("rb") as f:
        f.seek(offset)
        f.read(nbytes)
    assert reads == [(inode, offset, blksize)]
    reads.clear()

    tile = open_image(store).SKY_RESIDUAL.isel(l=slice(0, 8), m=slice(8, 16)).values
    np.testing.assert_array_equal(tile, sky[..., 0:8, 8:16])
    per_shard = {}
    for inode, offset, n in reads:
        if inode in expected:
            per_shard.setdefault(inode, []).append((offset, n))
    assert {inode: sorted(r) for inode, r in per_shard.items()} == expected


def test_inner_chunks_of_a_shard_are_read_concurrently(tmp_path, monkeypatch):
    from astroviper.utils.io.chunk_io import open_image, zarr_chunks

    store, sky = _fixed_slot_image(tmp_path, image_chunking={"l": 8, "m": 8})
    threads = set()
    real = zarr_chunks._read_inner_chunk

    def recording(*args, **kwargs):
        threads.add(threading.get_ident())
        time.sleep(0.01)
        return real(*args, **kwargs)

    monkeypatch.setattr(zarr_chunks, "_read_inner_chunk", recording)
    np.testing.assert_array_equal(open_image(store).SKY_RESIDUAL.values, sky)
    assert len(threads) > 1

    threads.clear()
    monkeypatch.setattr(zarr_chunks, "_READ_CONCURRENCY", 1)
    np.testing.assert_array_equal(open_image(store).SKY_RESIDUAL.values, sky)
    assert threads == {threading.get_ident()}


@pytest.mark.parametrize("processing_function_threads", [1, 3])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("cname, shuffle", [("lz4", "shuffle"), ("zstd", "bitshuffle")])
def test_a_chunk_in_parts_is_the_frame_of_the_whole_chunk(
    tmp_path, monkeypatch, cname, shuffle, sharded, processing_function_threads
):
    """The blocks of the parts behind a common header are the bytes that Blosc gives for the
    whole chunk with one thread: for an array that is not in one piece, for a mask, and for
    one with numbers that Blosc cannot make smaller, in all of it or in some parts."""
    import numcodecs

    from astroviper.utils.io.chunk_io import zarr_chunks

    monkeypatch.setattr(zarr_chunks, "PART_BYTES", 1 << 20)
    monkeypatch.setattr(zarr_chunks, "_BYTES_PER_OPEN", 1 << 21)
    n = 700
    rng = np.random.default_rng(8)
    noise = rng.standard_normal((1, 1, 2, n, n)).astype("<f4")
    any_bits = rng.integers(0, 1 << 32, noise.shape, "u4").view("<f4")
    mixed = noise.copy()
    mixed[0, 0, 1] = any_bits[0, 0, 1]
    arrays = {
        "sky_residual": noise,
        "point_spread_function": np.broadcast_to(noise[:, :, :1], noise.shape),
        "sky_model": any_bits,
        "primary_beam": mixed,
        "mask": np.repeat(noise > 2.0, 4, axis=0)[:1],
    }
    store = _make_image_store(
        tmp_path,
        zarr.codecs.BloscCodec(cname=cname, clevel=5, shuffle=shuffle),
        [[0], [1]],
        list(arrays),
        image_sharding={"frequency": 2} if sharded else None,
        image_size=n,
    )
    write = write_zarr_sharded if sharded else write_zarr
    write(
        store,
        list(arrays),
        {"frequency": {"slice": slice(1, 2)}},
        xr.Dataset({name.upper(): (IMAGE_DIMS, a) for name, a in arrays.items()}),
        processing_function_threads=processing_function_threads,
    )

    codec = numcodecs.Blosc(cname, 5, {"shuffle": 1, "bitshuffle": 2}[shuffle])
    for name, array in arrays.items():
        path = os.path.join(store, name.upper(), "c", "0", "0" if sharded else "1")
        with open(os.path.join(path, "0", "0", "0"), "rb") as fh:
            if sharded:
                fh.seek(-16, os.SEEK_END)
                offset, length = np.frombuffer(fh.read(), "<u8").tolist()
                fh.seek(offset)
                blob = fh.read(length)
            else:
                blob = fh.read()
        # Blosc has one thread in all but the main one.
        with ThreadPoolExecutor(1) as pool:
            frame = pool.submit(codec.encode, np.ascontiguousarray(array)).result()
        assert blob == frame, name
        back, _ = read_array_region(
            os.path.join(store, name.upper()), {"frequency": slice(1, 2)}
        )
        assert _equal(back, array)


@pytest.mark.parametrize("processing_function_threads", [1, 3])
@pytest.mark.parametrize("sharded", [False, True])
def test_an_error_leaves_no_chunk_with_some_of_its_data(
    tmp_path, monkeypatch, sharded, processing_function_threads
):
    """If a later part of a chunk cannot be encoded, the store has the fill value there and
    no other file. The chunks before it are complete, and the next try writes this one."""
    from astroviper.utils.io.chunk_io import zarr_chunks

    monkeypatch.setattr(zarr_chunks, "PART_BYTES", 1 << 20)
    n = 700
    images = np.random.default_rng(9).standard_normal((2, 1, 1, 2, n, n)).astype("<f4")
    names = ["sky_residual", "sky_model"]
    store = _make_image_store(
        tmp_path,
        zarr.codecs.BloscCodec(cname="lz4", clevel=5),
        [[0]],
        names,
        image_sharding={"frequency": 1} if sharded else None,
        image_size=n,
    )
    img_xds = xr.Dataset(
        {name.upper(): (IMAGE_DIMS, a) for name, a in zip(names, images, strict=True)}
    )

    def write():
        writer = write_zarr_sharded if sharded else write_zarr
        coords = {"frequency": {"slice": slice(0, 1)}}
        writer(store, names, coords, img_xds, processing_function_threads)

    def stored():
        group = zarr.open_group(store, mode="r")
        return [group[name.upper()][...] for name in names]

    def files():
        folders = os.walk(os.path.join(store, "SKY_MODEL"))
        return sorted(name for _, _, in_folder in folders for name in in_folder)

    encode = zarr_chunks._ChunkBlob.encode
    seen = []

    def encode_without_memory(blob, i):
        if blob._chunk[0, 0, 0, 0, 0] == images[1, 0, 0, 0, 0, 0] and i == 2:
            seen.append(stored()[1])
            raise MemoryError("Unable to allocate")
        return encode(blob, i)

    files_before = files()
    with monkeypatch.context() as patch:
        patch.setattr(zarr_chunks._ChunkBlob, "encode", encode_without_memory)
        with pytest.raises(MemoryError):
            write()
    assert files() == files_before
    residual, model = stored()
    np.testing.assert_array_equal(residual, images[0])
    assert np.isnan(model).all()
    # Nor is a part of it there while the task still writes.
    assert len(seen) == 1 and np.isnan(seen[0]).all()
    write()
    np.testing.assert_array_equal(stored(), images)


@pytest.mark.parametrize("processing_function_threads", [1, 2])
@pytest.mark.parametrize("sharded", [False, True])
@pytest.mark.parametrize("n_part", [1, 8])
def test_write_holds_a_few_parts(
    tmp_path, monkeypatch, processing_function_threads, sharded, n_part
):
    """The writers hold processing_function_threads parts at a time: the traced memory
    they add stays near that many (each one a compressed buffer at its uncompressed
    size), not one chunk per kept variable."""
    import tracemalloc

    from astroviper.utils.io.chunk_io import zarr_chunks

    monkeypatch.setattr(zarr_chunks, "PART_BYTES", 1 << 20)
    monkeypatch.setattr(zarr_chunks, "_BYTES_PER_OPEN", 1 << 20)
    n = {1: 256, 8: 725}[n_part]
    keep = ["sky_model", "sky_residual", "primary_beam", "point_spread_function"]
    store = str(tmp_path / "img.zarr")
    zarr.open_group(store, mode="w")
    create_empty_data_variables_on_disk(
        store,
        keep,
        shape_dict={"time": 1, "frequency": 2, "polarization": 2, "l": n, "m": n},
        parallel_coords={"frequency": {"data_chunks": [[0], [1]]}},
        compressor=zarr.codecs.BloscCodec(cname="lz4", clevel=5),
        double_precision=True,
        data_variable_definitions="imaging",
        image_sharding={"frequency": 2} if sharded else None,
    )
    dims = ["time", "frequency", "polarization", "l", "m"]
    rng = np.random.default_rng(0)
    xds = xr.Dataset(
        {key.upper(): (dims, rng.standard_normal((1, 1, 2, n, n))) for key in keep}
    )
    writer = write_zarr_sharded if sharded else write_zarr
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        writer(
            store,
            keep,
            {"frequency": {"slice": slice(1, 2)}},
            xds,
            processing_function_threads=processing_function_threads,
        )
        added = (tracemalloc.get_traced_memory()[1] - start) / (1 << 20)
    finally:
        tracemalloc.stop()
    # A shard file is opened for the parts of 1 MiB: one can wait for the next one.
    limit = processing_function_threads + (sharded and n_part > 1)
    assert added <= limit + 0.25, added
    back = zarr.open_array(store + "/SKY_RESIDUAL")[:, 1:2]
    np.testing.assert_array_equal(back, xds.SKY_RESIDUAL.values)


def test_bool_encoded_array_reads_as_bool(tmp_path):
    """An int8 array with the attribute dtype "bool" (xarray's encoding of a
    boolean variable) reads as booleans, as xarray decodes it."""
    flags = np.random.default_rng(1).random((3, 4, 5)) > 0.5
    path = str(tmp_path / "FLAG")
    array = zarr.create_array(
        path,
        shape=flags.shape,
        dtype="int8",
        chunks=(3, 4, 2),
        dimension_names=("time", "baseline_id", "frequency"),
        attributes={"dtype": "bool"},
    )
    array[:] = flags.astype("int8")
    values, _ = read_array_region(path, {"frequency": slice(1, 4)})
    assert values.dtype == np.bool_
    np.testing.assert_array_equal(values, flags[:, :, 1:4])


# --------------------------------------------------------------------------- #
# read_array_region: chunk_mask, counters and out
# --------------------------------------------------------------------------- #
IMAGE_DIMS = ("time", "frequency", "polarization", "l", "m")
IMAGE_SHAPE = (1, 8, 2, 20, 20)
SELECTIONS = {
    "stokes_i_batch": {"frequency": slice(1, 7), "polarization": slice(0, 1)},
    "box": {"frequency": slice(2, 4), "l": slice(3, 17)},
    "channel_list": {"frequency": np.array([6, 1, 3]), "m": slice(9, 20)},
}


def _written_image_store(tmp_path, polarization_chunk, sharded):
    """SKY_RESIDUAL of ``IMAGE_SHAPE`` written channel by channel by the
    chunk writers in 8 px chunks (ragged at the edge), with NaN pixels;
    channel 5 is never written. Sharded: fixed-slot shards of 4 channels."""
    store = _make_image_store(
        tmp_path,
        zarr.codecs.BloscCodec(cname="lz4", clevel=5),
        [[c] for c in range(IMAGE_SHAPE[1])],
        image_chunking={"polarization": polarization_chunk, "l": 8, "m": 8},
        image_sharding={"frequency": 4} if sharded else None,
        image_size=IMAGE_SHAPE[-1],
    )
    values = np.random.default_rng(31).standard_normal(IMAGE_SHAPE).astype("<f4")
    values[0, 2, 1, 3:9, 4] = np.nan
    write = write_zarr_sharded if sharded else write_zarr
    for k in (0, 1, 2, 3, 4, 6, 7):
        img = xr.Dataset({"SKY_RESIDUAL": (IMAGE_DIMS, values[:, k : k + 1])})
        write(store, ["sky_residual"], {"frequency": {"slice": slice(k, k + 1)}}, img)
    return os.path.join(store, "SKY_RESIDUAL")


def _stored_unit_bytes(array_path, polarization_chunk, sharded):
    """Stored bytes of every read unit of a ``_written_image_store``, from the
    shard indexes or the chunk file sizes; 0 where nothing is stored."""
    n_pol = 2 // polarization_chunk
    if not sharded:
        sizes = np.zeros((1, 8, n_pol, 3, 3), dtype=np.int64)
        for index in np.ndindex(sizes.shape):
            path = os.path.join(array_path, "c", *map(str, index))
            if os.path.exists(path):
                sizes[index] = os.path.getsize(path)
        return sizes
    n_inner = 4 * n_pol * 3 * 3
    shards = []
    for k in range(2):
        with open(
            os.path.join(array_path, "c", "0", str(k), "0", "0", "0"), "rb"
        ) as fh:
            fh.seek(-16 * n_inner, os.SEEK_END)
            index = np.frombuffer(fh.read(), dtype="<u8").reshape(1, 4, n_pol, 3, 3, 2)
        empty = index[..., 1] == np.iinfo(np.uint64).max
        shards.append(np.where(empty, 0, index[..., 1]).astype(np.int64))
    return np.concatenate(shards, axis=1)


def _selection_units(sel, unit_shape):
    """Indices of ``sel`` per dimension and the unit of each, counted from the
    first unit that the selection's bounding range overlaps."""
    indices = [
        np.arange(n)[sel.get(dim, slice(None))]
        for dim, n in zip(IMAGE_DIMS, IMAGE_SHAPE, strict=True)
    ]
    units = [i // c - i.min() // c for i, c in zip(indices, unit_shape, strict=True)]
    return indices, units


def _record_shard_reads(patch, array_path):
    """Record the files under ``array_path`` that ``os.open`` opens and the
    bytes ``os.pread`` returns from them."""
    real_open, real_pread = os.open, os.pread
    record = {"opens": [], "bytes": 0, "fds": set()}
    # The inner chunks of a shard are read concurrently.
    lock = threading.Lock()

    def recording_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if str(path).startswith(array_path):
            record["opens"].append(str(path))
            record["fds"].add(fd)
        return fd

    def recording_pread(fd, n, offset):
        data = real_pread(fd, n, offset)
        if fd in record["fds"]:
            with lock:
                record["bytes"] += len(data)
        return data

    patch.setattr(os, "open", recording_open)
    patch.setattr(os, "pread", recording_pread)
    return record


@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize("polarization_chunk", [1, 2])
@pytest.mark.parametrize("sharded", [True, False], ids=["sharded", "plain"])
def test_read_chunk_mask_skips_units_and_counts_exactly(
    tmp_path, monkeypatch, sharded, polarization_chunk, selection
):
    """Units the mask skips hold the fill value; the others are byte-identical
    to xarray. The counters equal the stored bytes, units and shards read, and
    accumulate; a read opens only the shards holding a unit it reads, each
    once, and reads nothing else from them than their index and those units.
    Nothing is read from a unit between the channels of a list."""
    array_path = _written_image_store(tmp_path, polarization_chunk, sharded)
    sel = SELECTIONS[selection]
    unit_shape = (1, 1, polarization_chunk, 8, 8)
    indices, units = _selection_units(sel, unit_shape)
    grid = tuple(int(u.max()) + 1 for u in units)
    first = tuple(int(i.min()) // c for i, c in zip(indices, unit_shape, strict=True))
    window = tuple(slice(f, f + g) for f, g in zip(first, grid, strict=True))
    unit_bytes = _stored_unit_bytes(array_path, polarization_chunk, sharded)[window]
    index_nbytes = 16 * 4 * (2 // polarization_chunk) * 9 if sharded else 0

    unmasked, dims = read_array_region(array_path, sel)
    expected = xr.open_zarr(os.path.dirname(array_path), chunks=None)["SKY_RESIDUAL"]
    expected = expected.isel(sel).values
    assert dims == list(IMAGE_DIMS)
    np.testing.assert_array_equal(unmasked.view(np.uint32), expected.view(np.uint32))

    is_selected = np.zeros(grid, dtype=bool)  # units with a selected value
    is_selected[np.ix_(*units)] = True
    random_mask = np.random.default_rng(32).random(grid) < 0.5
    channel = first[1] + np.arange(grid[1]).reshape(1, -1, 1, 1, 1)
    for chunk_mask in (random_mask, random_mask & (channel >= 4)):
        counters = {}
        with monkeypatch.context() as patch:
            record = _record_shard_reads(patch, array_path)
            got, _ = read_array_region(array_path, sel, chunk_mask, counters)

        read = chunk_mask[np.ix_(*units)]
        np.testing.assert_array_equal(
            got[read].view(np.uint32), unmasked[read].view(np.uint32)
        )
        assert np.isnan(got[~read]).all()

        shards = (
            sorted(
                {(first[1] + f) // 4 for f in np.nonzero(chunk_mask & is_selected)[1]}
            )
            if sharded
            else []
        )
        exact = {
            "bytes": int(unit_bytes[chunk_mask & is_selected].sum()),
            "index_bytes": index_nbytes * len(shards),
            "units_read": int((chunk_mask & is_selected).sum()),
            "units_skipped": int((~chunk_mask & is_selected).sum()),
            "shard_opens": len(shards),
        }
        assert counters == exact
        assert sorted(record["opens"]) == [
            os.path.join(array_path, "c", "0", str(k), "0", "0", "0") for k in shards
        ]
        if sharded:
            assert record["bytes"] == exact["bytes"] + exact["index_bytes"]

        read_array_region(array_path, sel, chunk_mask, counters)
        assert counters == {key: 2 * value for key, value in exact.items()}


@pytest.mark.parametrize("selection", SELECTIONS)
@pytest.mark.parametrize("sharded", [True, False], ids=["sharded", "plain"])
def test_read_into_out_fills_it_in_place(tmp_path, sharded, selection):
    """``out`` receives every value of the selection, skipped units included,
    whatever it held before, and is returned; a mask over the l, m units
    broadcasts against the whole unit grid."""
    array_path = _written_image_store(tmp_path, 1, sharded)
    sel = SELECTIONS[selection]
    _, units = _selection_units(sel, (1, 1, 1, 8, 8))
    tiles = np.eye(int(units[3].max()) + 1, int(units[4].max()) + 1, dtype=bool)
    for chunk_mask in (None, tiles):
        fresh, _ = read_array_region(array_path, sel, chunk_mask)
        out = np.full(fresh.shape, 7.0, dtype=np.float32)
        got, _ = read_array_region(array_path, sel, chunk_mask, out=out)
        assert got is out
        np.testing.assert_array_equal(out.view(np.uint32), fresh.view(np.uint32))


@pytest.mark.parametrize("sharded", [True, False], ids=["sharded", "plain"])
def test_read_into_out_allocates_no_buffer_of_its_size(tmp_path, sharded):
    """A slice selection is decoded straight into ``out``: the read's peak
    allocation, the inner chunks of a shard read at once included, stays far
    below the size of the selection."""
    import tracemalloc

    shape = (1, 4, 1, 1024, 1024)
    path = str(tmp_path / "SKY_RESIDUAL")
    arr = zarr.create_array(
        path,
        shape=shape,
        chunks=(1, 1, 1, 128, 128),
        shards=shape if sharded else None,
        dtype="float32",
        dimension_names=IMAGE_DIMS,
        compressors=zarr.codecs.BloscCodec(cname="lz4", clevel=5),
    )
    arr[:] = np.random.default_rng(33).standard_normal(shape).astype("<f4")
    out = np.empty(shape, dtype=np.float32)
    tracemalloc.start()
    try:
        read_array_region(path, {}, out=out)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < out.nbytes / 4
    np.testing.assert_array_equal(out.view(np.uint32), arr[:].view(np.uint32))


@pytest.mark.parametrize(
    "sharded, concurrency",
    [(False, None), (True, 1), (True, 2)],
    ids=["plain", "sharded_serial", "sharded_two_at_once"],
)
def test_read_holds_the_units_it_reads_at_once(
    tmp_path, monkeypatch, sharded, concurrency
):
    """A read holds the stored and decoded bytes of the units it reads at
    once, one chunk file at a time and ``_READ_CONCURRENCY`` inner chunks of a
    shard: each unit is freed once it is in ``out``."""
    import tracemalloc

    from astroviper.utils.io.chunk_io import zarr_chunks

    if concurrency is not None:
        monkeypatch.setattr(zarr_chunks, "_READ_CONCURRENCY", concurrency)
    shape = (1, 4, 1, 256, 256)
    unit_bytes = 256 * 256 * 4
    path = str(tmp_path / "SKY_RESIDUAL")
    arr = zarr.create_array(
        path,
        shape=shape,
        chunks=(1, 1, 1, 256, 256),
        shards=shape if sharded else None,
        dtype="float32",
        dimension_names=IMAGE_DIMS,
        compressors=zarr.codecs.BloscCodec(cname="lz4", clevel=5),
    )
    arr[:] = np.random.default_rng(34).standard_normal(shape).astype("<f4")
    out = np.empty(shape, dtype=np.float32)
    tracemalloc.start()
    try:
        read_array_region(path, {}, out=out)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < (2 * (concurrency or 1) + 0.5) * unit_bytes
    np.testing.assert_array_equal(out.view(np.uint32), arr[:].view(np.uint32))


@pytest.mark.parametrize("concurrency, at_once", [(None, 4), (1, 1)])
def test_read_concurrency_sets_the_inner_chunks_read_at_once(
    tmp_path, monkeypatch, concurrency, at_once
):
    """``concurrency=1`` reads the inner chunks of a shard one at a time; the
    values and counters are those of a concurrent read."""
    from astroviper.utils.io.chunk_io import zarr_chunks

    path, data = _sharded_store(tmp_path)
    read_inner_chunk = zarr_chunks._read_inner_chunk
    lock = threading.Lock()
    reading = {"now": 0, "most": 0}
    arrived = threading.Barrier(at_once, timeout=10)

    def counted(*args):
        with lock:
            reading["now"] += 1
            reading["most"] = max(reading["most"], reading["now"])
        if at_once > 1:
            arrived.wait()  # all four inner chunks are in flight together
        else:
            time.sleep(0.02)  # concurrent reads would overlap here
        try:
            return read_inner_chunk(*args)
        finally:
            with lock:
                reading["now"] -= 1

    monkeypatch.setattr(zarr_chunks, "_read_inner_chunk", counted)
    counters = {}
    got, _ = read_array_region(path, {}, counters=counters, concurrency=concurrency)
    assert reading["most"] == at_once
    np.testing.assert_array_equal(got, data)
    monkeypatch.setattr(zarr_chunks, "_read_inner_chunk", read_inner_chunk)
    concurrent = {}
    read_array_region(path, {}, counters=concurrent)
    assert counters == concurrent


def test_read_refuses_a_bad_chunk_mask_or_out(tmp_path):
    array_path = _written_image_store(tmp_path, 1, True)
    sel = {"frequency": slice(0, 2)}  # unit grid (1, 2, 2, 3, 3)
    with pytest.raises(TypeError, match="boolean"):
        read_array_region(array_path, sel, np.ones((3, 3), dtype=np.int8))
    with pytest.raises(ValueError):
        read_array_region(array_path, sel, np.ones((3, 2), dtype=bool))
    for out in (
        np.empty((1, 2, 2, 20, 19), dtype=np.float32),
        np.empty((1, 2, 2, 20, 20), dtype=np.float64),
    ):
        with pytest.raises(ValueError, match="out has shape"):
            read_array_region(array_path, sel, out=out)


def test_read_counters_count_a_retried_shard_once(tmp_path, monkeypatch):
    """A transient error in the middle of a shard rereads the whole shard on a
    fresh descriptor; the counters count it once. The index of a stock zarr
    shard ends in a CRC, which ``index_bytes`` includes."""
    path, data = _sharded_store(tmp_path)
    (shard_file,) = _chunk_files(path)
    undisturbed = {}
    read_array_region(path, {}, counters=undisturbed)
    assert undisturbed == {
        "bytes": os.path.getsize(shard_file) - (4 * 16 + 4),
        "index_bytes": 4 * 16 + 4,
        "units_read": 4,
        "units_skipped": 0,
        "shard_opens": 1,
    }

    from astroviper.utils.io.chunk_io import zarr_chunks

    monkeypatch.setattr(time, "sleep", lambda s: None)
    # One inner chunk at a time, so that the preads are in a known order.
    monkeypatch.setattr(zarr_chunks, "_READ_CONCURRENCY", 1)
    real_pread = os.pread
    calls = {"n": 0}

    def flaky_pread(fd, n, off):
        calls["n"] += 1
        if calls["n"] == 3:  # the second inner chunk, after the index
            raise OSError(errno.ESHUTDOWN, "Cannot send after transport shutdown")
        return real_pread(fd, n, off)

    monkeypatch.setattr(os, "pread", flaky_pread)
    counters = {}
    got, _ = read_array_region(path, {}, counters=counters)
    assert calls["n"] == 3 + 1 + 4
    assert counters == undisturbed
    assert _equal(got, data)


@pytest.mark.parametrize("load_correlated_data", [False, True])
def test_load_single_broad_image_channel_preserves_global_boundaries(
    tmp_path, load_correlated_data
):
    """A one-plane task can load many narrow observed channels."""
    full = 4107516045.6904545 + np.arange(8) * 533950857.6451702
    frequencies = 4380616641.112875 + np.arange(13) * 8001126.285138
    store = str(tmp_path / "broad.ps.zarr")
    _write_minimal_processing_set_child(store, "ms0", frequencies)
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        calculate_frequency_boundaries,
        select_frequency_boundaries,
    )

    def boundaries(local):
        return select_frequency_boundaries(calculate_frequency_boundaries(full), local)

    loaded = load_processing_set(
        store,
        {"ms0": {"frequency": slice(None)}},
        _minimal_data_group(),
        "base",
        full[1:2],
        map_frequencies=map_visibility_frequencies_to_image,
        frequency_boundaries=boundaries(full[1:2]),
        load_correlated_data=load_correlated_data,
    )["ms0"]
    np.testing.assert_array_equal(loaded.frequency, frequencies)
    assert ("VISIBILITY" in loaded) == load_correlated_data
    with pytest.raises(ValueError, match="outside this task"):
        load_processing_set(
            store,
            {"ms0": {"frequency": slice(None)}},
            _minimal_data_group(),
            "base",
            full[2:3],
            map_frequencies=map_visibility_frequencies_to_image,
            frequency_boundaries=boundaries(full[2:3]),
        )


@pytest.mark.parametrize("load_correlated_data", [False, True])
def test_single_image_channel_loader_uses_each_observations_original_width(
    tmp_path, load_correlated_data
):
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        calculate_frequency_boundaries,
    )

    store = str(tmp_path / "single.ps.zarr")
    axes = {
        "wide": np.array([1.0, 1.1, 1.2, 2.0]) * 1.0e9,
        "narrow": np.array([1.35, 1.45, 1.55, 1.65]) * 1.0e9,
    }
    for name, axis in axes.items():
        _write_minimal_processing_set_child(store, name, axis)
    boundaries = {
        name: calculate_frequency_boundaries([1.5e9], axis)
        for name, axis in axes.items()
    }
    loaded = load_processing_set(
        store,
        {name: {"frequency": slice(1, 3)} for name in axes},
        _minimal_data_group(),
        "base",
        [1.5e9],
        map_frequencies=map_visibility_frequencies_to_image,
        observation_frequency_boundaries=boundaries,
        load_correlated_data=load_correlated_data,
    )
    for name in axes:
        np.testing.assert_array_equal(loaded[name].frequency, axes[name][1:3])
        assert (
            loaded[name].frequency.attrs["image_frequency_boundaries"]
            == boundaries[name]
        )
    with pytest.raises(ValueError, match="outside this task"):
        load_processing_set(
            store,
            {"wide": {"frequency": slice(1, 3)}},
            _minimal_data_group(),
            "base",
            [1.5e9],
            map_frequencies=map_visibility_frequencies_to_image,
            observation_frequency_boundaries={"wide": boundaries["narrow"]},
        )
