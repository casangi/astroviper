"""Unit tests for the ``image_chunking`` / ``image_sharding`` validation the
``image_cube_single_field`` distributed application runs before creating the
image store (no imaging run needed -- the helper is exercised directly), plus
the ``n_mapping_parallelism`` validation and the channel memory its automatic
chunking is sized with."""

import pytest

from astroviper.utils.io.image_store import validate_image_chunking_and_sharding

SHAPE = {"time": 1, "frequency": 8, "polarization": 1, "l": 16, "m": 16}


def _parallel_coords(chunk_lengths):
    """Frequency parallel coords with the given per-task chunk lengths."""
    chunks, start = {}, 0
    for i, length in enumerate(chunk_lengths):
        chunks[i] = list(range(start, start + length))
        start += length
    return {"frequency": {"data_chunks": chunks}}


def test_valid_chunking_passes():
    validate_image_chunking_and_sharding(
        {"l": 4, "m": 4, "frequency": 1}, None, SHAPE, _parallel_coords([2, 2, 2, 2])
    )


def test_uv_dims_are_valid_keys():
    validate_image_chunking_and_sharding(
        {"u": 4, "v": 4}, {"u": 8}, SHAPE, _parallel_coords([2, 2, 2, 2])
    )


def test_none_and_empty_pass():
    validate_image_chunking_and_sharding(None, None, SHAPE, _parallel_coords([2, 2]))
    validate_image_chunking_and_sharding({}, {}, SHAPE, _parallel_coords([2, 2]))


@pytest.mark.parametrize("label", ["image_chunking", "image_sharding"])
def test_unknown_dimension_rejected(label):
    kwargs = {"image_chunking": None, "image_sharding": None, label: {"chan": 1}}
    with pytest.raises(
        ValueError, match=f"{label} key 'chan' is not an image dimension"
    ):
        validate_image_chunking_and_sharding(
            kwargs["image_chunking"],
            kwargs["image_sharding"],
            SHAPE,
            _parallel_coords([2, 2, 2, 2]),
        )


@pytest.mark.parametrize("bad", [0, -1, 2.5, True, "4"])
def test_non_positive_or_non_int_size_rejected(bad):
    with pytest.raises(ValueError, match="positive int"):
        validate_image_chunking_and_sharding(
            {"l": bad}, None, SHAPE, _parallel_coords([2, 2, 2, 2])
        )
    with pytest.raises(ValueError, match="positive int"):
        validate_image_chunking_and_sharding(
            None, {"l": bad}, SHAPE, _parallel_coords([2, 2, 2, 2])
        )


def test_frequency_chunk_must_divide_task_chunks():
    # Task chunks of 4 channels; a 3-channel on-disk chunk would straddle tasks.
    with pytest.raises(ValueError, match="must divide"):
        validate_image_chunking_and_sharding(
            {"frequency": 3}, None, SHAPE, _parallel_coords([4, 4])
        )


def test_chunk_larger_than_task_extent_is_rejected():
    # Previously clipped silently; now an explicit error.
    with pytest.raises(ValueError, match=r"image_chunking\['frequency'\]=5 exceeds"):
        validate_image_chunking_and_sharding(
            {"frequency": 5}, None, SHAPE, _parallel_coords([4, 4])
        )
    with pytest.raises(ValueError, match=r"image_chunking\['l'\]=17 exceeds"):
        validate_image_chunking_and_sharding(
            {"l": 17}, None, SHAPE, _parallel_coords([4, 4])
        )


def test_partial_last_task_chunk_is_allowed():
    # 8 channels in tasks of [3, 3, 2]: frequency=3 divides every task chunk
    # except the last (partial, at the array edge) -- allowed.
    validate_image_chunking_and_sharding(
        {"frequency": 3}, None, SHAPE, _parallel_coords([3, 3, 2])
    )


def test_shards_may_span_tasks_and_must_hold_whole_chunks():
    # 1-channel tasks, 200-channel shards: fine.
    validate_image_chunking_and_sharding(
        None, {"frequency": 200}, SHAPE, _parallel_coords([1] * 8)
    )
    # Shard of 3 channels over 2-channel chunks: not a multiple.
    with pytest.raises(
        ValueError, match=r"image_sharding\['frequency'\]=3 must be a multiple"
    ):
        validate_image_chunking_and_sharding(
            None, {"frequency": 3}, SHAPE, _parallel_coords([2, 2, 2, 2])
        )
    # Sharding l needs an l chunk that divides the shard (default chunk = 16).
    with pytest.raises(ValueError, match=r"image_sharding\['l'\]=8 must be a multiple"):
        validate_image_chunking_and_sharding(
            None, {"l": 8}, SHAPE, _parallel_coords([2, 2, 2, 2])
        )
    validate_image_chunking_and_sharding(
        {"l": 4}, {"l": 8, "frequency": 4}, SHAPE, _parallel_coords([2, 2, 2, 2])
    )


def test_list_data_chunks_are_accepted():
    # Test helpers pass data_chunks as a list rather than graphviper's dict.
    validate_image_chunking_and_sharding(
        {"frequency": 1},
        {"frequency": 4},
        SHAPE,
        {"frequency": {"data_chunks": [[0, 1], [2, 3]]}},
    )


class TestValidateNMappingParallelism:
    """Cube imaging's n_mapping_parallelism dict: frequency-only, positive int
    or None count."""

    @staticmethod
    def _validate(value):
        from astroviper.distributed_applications.imaging.image_cube_single_field import (
            validate_n_mapping_parallelism,
        )

        validate_n_mapping_parallelism(value)

    def test_frequency_count_passes(self):
        self._validate({"frequency": 500})

    def test_frequency_none_count_passes(self):
        self._validate({"frequency": None})

    @pytest.mark.parametrize(
        "bad_keys",
        [{"l": 4}, {"frequency": 2, "l": 4}, {}],
        ids=["wrong-axis", "extra-axis", "empty"],
    )
    def test_non_frequency_keys_rejected(self, bad_keys):
        with pytest.raises(ValueError, match="must contain only 'frequency'"):
            self._validate(bad_keys)

    @pytest.mark.parametrize("bad", [0, -3, 2.5, True, "5"])
    def test_bad_count_rejected(self, bad):
        with pytest.raises(ValueError, match="must be >= 1|must be an integer"):
            self._validate({"frequency": bad})


class TestChannelMemoryOfTheMappingParallelism:
    """The memory of one channel the automatic frequency chunking is sized
    with; ``exact_psf_subtraction`` adds the PSF of twice the image size and
    the transient of making it."""

    SIZES = {"time": 1, "frequency": 3, "polarization": 2, "l": 360, "m": 360}

    @classmethod
    def _bytes(cls, monkeypatch, single_precision_image, **kwargs):
        import types

        import astroviper.utils.data_partitioning as data_partitioning
        from astroviper.distributed_applications.imaging.image_cube_single_field import (
            calculate_mapping_parallelism_for_cube_imaging,
        )

        seen = []

        def chunking(memory_singleton_chunk, chunking_dims_sizes, thread_info, **kw):
            seen.append(memory_singleton_chunk)
            return {"frequency": 3}

        monkeypatch.setattr(data_partitioning, "calculate_data_chunking", chunking)
        n = calculate_mapping_parallelism_for_cube_imaging(
            types.SimpleNamespace(sizes=cls.SIZES),
            single_precision_image,
            None,
            {"n_threads": 1},
            **kwargs,
        )
        assert n == 3
        (memory,) = seen
        return memory * 1024**3

    @pytest.mark.parametrize(
        ("single_precision_image", "image", "subtraction"),
        # 1.2 x (3 complex + 3 float) per pixel; with the option 1.2 x (the
        # 4 n_l n_m float PSF + 6 complex planes of the 864 x 864 grid: the uv
        # grid of both polarizations and four FFT planes)
        [(True, 11_197_440, 47_974_809.6), (False, 22_394_880, 95_949_619.2)],
        ids=["single", "double"],
    )
    def test_the_subtraction_psf_is_counted(
        self, monkeypatch, single_precision_image, image, subtraction
    ):
        default = self._bytes(monkeypatch, single_precision_image)
        assert default == pytest.approx(image)
        assert self._bytes(
            monkeypatch, single_precision_image, exact_psf_subtraction=False
        ) == pytest.approx(image)
        exact = self._bytes(
            monkeypatch,
            single_precision_image,
            exact_psf_subtraction=True,
            fft_padding=1.2,
        )
        assert exact - default == pytest.approx(subtraction)
        if single_precision_image:
            # A4 (360 px, two polarizations, single precision): the traced
            # peak of the build was 0.0317 to 0.0402 GiB (measured)
            assert exact - default > 0.0402 * 1024**3

    @pytest.mark.parametrize("single_precision_image", [True, False])
    def test_the_padded_plane_of_a_gridder_that_makes_images_is_counted(
        self, monkeypatch, single_precision_image
    ):
        """One plane of 432 x 432 pixels, always double precision, for a gridder
        with a kernel; the direct Fourier transform has none."""
        extra = {
            gridder: self._bytes(
                monkeypatch, single_precision_image, fft_padding=1.2, gridder=gridder
            )
            - self._bytes(monkeypatch, single_precision_image)
            for gridder in ("anti_alias", "direct_fourier_transform", "w_projection")
        }
        assert extra == {
            "anti_alias": 0,
            "direct_fourier_transform": 0,
            "w_projection": pytest.approx(1.2 * 432 * 432 * 16),
        }


@pytest.mark.parametrize(
    "chunks,shards,error",
    [
        ({"frequency": 1, "l": 4}, {"frequency": 4}, None),
        ({"u": 4}, {"u": 8}, None),
        ({"frequency": 3}, None, "exceeds"),
        ({"frequency": 2}, None, "divide every"),
        ({"time": 2}, None, "exceeds"),
        ({"l": 17}, None, "exceeds"),
        ({"chan": 1}, None, "not an image dimension"),
        ({"l": 4}, {"l": 6}, "multiple"),
    ],
)
def test_configuration_layout_uses_actual_image_and_task_extents(chunks, shards, error):
    from astroviper.processing_functions.imaging.config_check.output import (
        check_output_layout,
    )

    # Explicit image dimensions remain authoritative even if the configuration
    # carries only the subset of coordinates needed at this entry point.
    config = {"image_params": {}, "image_chunking": chunks, "image_sharding": shards}
    parallel = (
        _parallel_coords([3, 3, 2])
        if error == "divide every"
        else _parallel_coords([2, 2, 2, 2])
    )
    if error is None:
        check_output_layout(config, parallel_coords=parallel, image_shape=SHAPE)
    else:
        with pytest.raises(ValueError, match=error):
            check_output_layout(config, parallel_coords=parallel, image_shape=SHAPE)
