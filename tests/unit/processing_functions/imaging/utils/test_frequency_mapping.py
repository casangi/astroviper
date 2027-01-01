"""Unit tests for ``map_visibility_frequencies_to_image`` and ``make_frequency_groups``.

Coverage:
  * Identity axes and sparse (partitioned) visibility axes map to the expected
    image planes.
  * Offsets up to half an image channel width map to the nearest channel;
    larger offsets raise.
  * Single-channel image / visibility axes and many-to-one mapping.
  * Invalid coordinates (non-1-D, empty, non-finite) raise.
  * The visibility, PSF and model paths share the same physical map.
  * The groups of channels of a continuum image.
"""

import unittest

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    as_gridding_kernel,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_prolate_spheroidal import (
    create_prolate_spheroidal_kernel_1D,
)
from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
    add_uv_sampling_grid_single_field,
)
from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
    add_visibility_grid_single_field,
    get_visibility_grid_single_field,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    calculate_frequency_boundaries,
    get_frequency_boundaries,
    get_frequency_map,
    make_frequency_groups,
    map_visibility_frequencies_to_image,
    select_frequency_boundaries,
)
from tests.unit.processing_functions.imaging.degrid_test_datasets import (
    OVERSAMPLING,
    SUPPORT,
    build_datasets,
)


class TestFrequencyMapping(unittest.TestCase):
    """Nearest-channel mapping with a half-channel-width tolerance."""

    def test_maps_identity_and_partitioned_frequency_axes(self):
        """Identity axes and sparse child axes map to the expected planes."""
        cases = (
            ([1.0e9, 1.1e9], [1.0e9, 1.1e9], [0, 1]),
            ([1.1e9, 1.3e9], [1.0e9, 1.1e9, 1.2e9, 1.3e9], [1, 3]),
            ([1.3e9, 1.1e9], [1.0e9, 1.1e9, 1.2e9, 1.3e9], [3, 1]),
        )
        for visibility, image, expected in cases:
            with self.subTest(visibility=visibility, image=image):
                result = map_visibility_frequencies_to_image(visibility, image)
                np.testing.assert_array_equal(result, expected)
                self.assertEqual(result.dtype, np.int64)

    def test_offsets_within_half_channel_width_map_to_nearest(self):
        """An image axis that is not a verbatim copy of the visibility axis
        (regridded / shifted, or a second MS with slightly different channel
        centres) still maps, as long as each visibility channel is within
        half an image channel width of an image channel centre."""
        image = np.linspace(1.0e9, 1.4e9, 5)  # width 1e8
        width = 1.0e8
        for fraction in (1.0e-12, 0.1, 0.25, 0.49):
            with self.subTest(fraction=fraction):
                result = map_visibility_frequencies_to_image(
                    image + fraction * width, image
                )
                np.testing.assert_array_equal(result, np.arange(5))
                result = map_visibility_frequencies_to_image(
                    image - fraction * width, image
                )
                np.testing.assert_array_equal(result, np.arange(5))

    def test_offsets_beyond_half_channel_width_raise(self):
        """A visibility channel more than half a channel width from every
        image channel centre (i.e. outside the band covered by the image
        channels) is rejected with a message naming the channel. Inside the
        band every frequency is within half a width of some channel, so an
        interior offset of 0.51 widths simply maps to the next channel."""
        image = np.linspace(1.0e9, 1.4e9, 5)  # width 1e8
        visibility = image.copy()
        visibility[2] += 0.51e8
        np.testing.assert_array_equal(
            map_visibility_frequencies_to_image(visibility, image), [0, 1, 3, 3, 4]
        )
        # Beyond the last / before the first channel by 0.6 widths.
        with self.assertRaisesRegex(ValueError, "visibility channel indices=\\[1\\]"):
            map_visibility_frequencies_to_image([1.0e9, 1.46e9], image)
        with self.assertRaisesRegex(ValueError, "visibility channel indices=\\[0\\]"):
            map_visibility_frequencies_to_image([0.94e9, 1.1e9], image)
        # Entirely outside the image band.
        with self.assertRaisesRegex(ValueError, "half an image channel width"):
            map_visibility_frequencies_to_image([2.0e9], image)

    def test_many_visibility_channels_map_onto_one_image_channel(self):
        """A coarser image axis receives several visibility channels per
        plane (channel averaging onto the image grid)."""
        image = [1.0e9, 1.2e9]  # width 2e8
        visibility = [0.95e9, 1.0e9, 1.05e9, 1.15e9, 1.2e9, 1.25e9]
        result = map_visibility_frequencies_to_image(visibility, image)
        np.testing.assert_array_equal(result, [0, 0, 0, 1, 1, 1])

    def test_single_channel_axes(self):
        """A single image channel uses the visibility spacing as its width;
        a single channel on both sides always maps onto plane 0."""
        # Single image channel, several visibility channels (width from vis).
        result = map_visibility_frequencies_to_image([1.0e9, 1.1e9], [1.05e9])
        np.testing.assert_array_equal(result, [0, 0])
        with self.assertRaisesRegex(ValueError, "half an image channel width"):
            map_visibility_frequencies_to_image([1.0e9, 1.1e9], [1.2e9])
        # Single channel on both sides: any frequency maps onto plane 0.
        result = map_visibility_frequencies_to_image([1.7e9], [1.0e9])
        np.testing.assert_array_equal(result, [0])

    def test_same_map_as_graphviper(self):
        """The map is graphviper's ``map_to_nearest_coordinate``, by which the
        graph selects the visibility channels of a task, also on an irregular
        image axis, where a visibility channel between two image channels
        always maps onto the nearer one."""
        from graphviper.graph_tools.coordinate_utils import (
            map_to_nearest_coordinate,
        )

        image = np.array([1.0e9, 1.01e9, 1.1e9, 1.4e9])
        visibility = np.array([0.996e9, 1.004e9, 1.05e9, 1.06e9, 1.3e9, 1.5e9])
        expected = [0, 0, 1, 2, 3, 3]
        np.testing.assert_array_equal(
            map_visibility_frequencies_to_image(visibility, image), expected
        )
        np.testing.assert_array_equal(
            map_to_nearest_coordinate(visibility, image), expected
        )

    def test_rejects_invalid_frequency_coordinates(self):
        """Non-1-D, empty, and non-finite coordinates fail."""
        cases = (
            ([[1.0e9]], [1.0e9], "one-dimensional"),
            ([], [1.0e9], "must not be empty"),
            ([1.0e9], [], "must not be empty"),
            ([np.nan], [1.0e9], "finite"),
            ([1.0e9], [np.inf], "finite"),
        )
        for visibility, image, message in cases:
            with self.subTest(visibility=visibility, image=image):
                with self.assertRaisesRegex(ValueError, message):
                    map_visibility_frequencies_to_image(visibility, image)


class TestCubePathsShareFrequencyMap(unittest.TestCase):
    """The visibility, PSF and model paths all use the physical-frequency map."""

    def test_cube_paths_map_partitioned_channels_to_full_image_axis(self):
        visibility_frequencies = [1.1e9, 1.3e9]
        image_frequencies = [1.0e9, 1.1e9, 1.2e9, 1.3e9]
        ms_xds, img_xds, _ = build_datasets(
            visibility_frequencies=visibility_frequencies,
            image_frequencies=image_frequencies,
            sky_value=0.0 + 0.0j,
        )
        # add_visibility_grid / add_uv_sampling_grid read the "residual" group.
        img_xds.attrs["data_groups"]["residual"] = {}
        cgk = as_gridding_kernel(
            create_prolate_spheroidal_kernel_1D(OVERSAMPLING, SUPPORT)
        )

        model_plane_values = np.array([1.0, 2.0, 3.0, 4.0])
        for channel, value in enumerate(model_plane_values):
            img_xds["SKY_MODEL"].values[:, channel] = value
        get_visibility_grid_single_field(
            ms_xds, cgk, img_xds, frequency_map=get_frequency_map(img_xds, ms_xds)
        )
        expected_model = np.broadcast_to(
            np.array([2.0, 4.0])[np.newaxis, np.newaxis, :],
            ms_xds["VISIBILITY_MODEL"].values[:, :, :, 0].shape,
        )
        np.testing.assert_allclose(
            ms_xds["VISIBILITY_MODEL"].values[:, :, :, 0],
            expected_model,
            atol=1e-5,
        )

        ms_xds["VISIBILITY"].values[...] = 1.0 + 0.0j
        add_visibility_grid_single_field(
            ms_xds,
            cgk,
            img_xds,
            frequency_map=get_frequency_map(img_xds, ms_xds),
            n_frequency_planes=img_xds.sizes["frequency"],
        )
        visibility_norm = img_xds["VISIBILITY_NORMALIZATION"].values[0, :, 0]
        np.testing.assert_array_equal(visibility_norm[[0, 2]], 0.0)
        self.assertTrue(np.all(visibility_norm[[1, 3]] > 0.0))

        add_uv_sampling_grid_single_field(
            ms_xds,
            cgk,
            img_xds,
            frequency_map=get_frequency_map(img_xds, ms_xds),
            n_frequency_planes=img_xds.sizes["frequency"],
        )
        sampling_norm = img_xds["UV_SAMPLING_NORMALIZATION"].values[0, :, 0]
        np.testing.assert_array_equal(sampling_norm[[0, 2]], 0.0)
        self.assertTrue(np.all(sampling_norm[[1, 3]] > 0.0))

    def test_cube_paths_accept_slightly_offset_image_axis(self):
        """An image axis offset by a tenth of a channel (as a regridded or
        second-MS axis would be) is accepted by all three paths and maps each
        visibility channel onto its nearest image channel."""
        visibility_frequencies = np.linspace(1.0e9, 1.1e9, 3)
        image_frequencies = visibility_frequencies + 0.1 * 0.05e9
        ms_xds, img_xds, _ = build_datasets(
            visibility_frequencies=visibility_frequencies,
            image_frequencies=image_frequencies,
            sky_value=0.0 + 0.0j,
        )
        img_xds.attrs["data_groups"]["residual"] = {}
        cgk = as_gridding_kernel(
            create_prolate_spheroidal_kernel_1D(OVERSAMPLING, SUPPORT)
        )

        for channel in range(3):
            img_xds["SKY_MODEL"].values[:, channel] = channel + 1.0
        get_visibility_grid_single_field(
            ms_xds, cgk, img_xds, frequency_map=get_frequency_map(img_xds, ms_xds)
        )
        for channel in range(3):
            np.testing.assert_allclose(
                ms_xds["VISIBILITY_MODEL"].values[:, :, channel],
                channel + 1.0,
                atol=1e-5,
            )

        ms_xds["VISIBILITY"].values[...] = 1.0 + 0.0j
        add_visibility_grid_single_field(
            ms_xds,
            cgk,
            img_xds,
            frequency_map=get_frequency_map(img_xds, ms_xds),
            n_frequency_planes=img_xds.sizes["frequency"],
        )
        self.assertTrue(
            np.all(img_xds["VISIBILITY_NORMALIZATION"].values[0, :, 0] > 0.0)
        )
        add_uv_sampling_grid_single_field(
            ms_xds,
            cgk,
            img_xds,
            frequency_map=get_frequency_map(img_xds, ms_xds),
            n_frequency_planes=img_xds.sizes["frequency"],
        )
        self.assertTrue(
            np.all(img_xds["UV_SAMPLING_NORMALIZATION"].values[0, :, 0] > 0.0)
        )


class TestPartitionedFrequencyMapping(unittest.TestCase):
    """The intervals of the full image axis keep its mapping in every task."""

    def test_single_channel_task_of_a_broad_image_axis(self):
        full = 4107516045.6904545 + np.arange(8) * 533950857.6451702
        observed = 4380616641.112875 + np.arange(13) * 8001126.285138
        with self.assertRaises(ValueError):
            map_visibility_frequencies_to_image(observed, full[1:2])
        np.testing.assert_array_equal(
            map_visibility_frequencies_to_image(
                observed,
                full[1:2],
                frequency_boundaries=calculate_frequency_boundaries(full),
            ),
            np.zeros(13, dtype=np.int64),
        )

    def test_a_channel_of_another_task_is_refused(self):
        boundaries = calculate_frequency_boundaries([0.0, 10.0, 20.0])
        for observed, task in ((20.0, 10.0), (26.0, 20.0)):
            with self.assertRaises(ValueError):
                map_visibility_frequencies_to_image(
                    [observed], [task], frequency_boundaries=boundaries
                )


def test_single_plane_gridding_and_prediction_preserve_original_boundaries():
    """The context reaches PSF, visibility and prediction kernels after slicing."""
    full = np.array([1.0e9, 1.2e9, 1.4e9])
    ms, image, _ = build_datasets(
        visibility_frequencies=[1.15e9, 1.16e9, 1.17e9],
        image_frequencies=full,
        sky_value=2.0 + 0j,
    )
    image.frequency.attrs["frequency_boundaries"] = calculate_frequency_boundaries(full)
    image = image.isel(frequency=slice(1, 2))
    image.attrs["data_groups"]["residual"] = {}
    cgk = as_gridding_kernel(create_prolate_spheroidal_kernel_1D(OVERSAMPLING, SUPPORT))
    get_visibility_grid_single_field(
        ms, cgk, image, frequency_map=get_frequency_map(image, ms)
    )
    np.testing.assert_allclose(ms.VISIBILITY_MODEL.values, 2.0, atol=1e-5)
    ms.VISIBILITY.values[:] = 1.0
    add_visibility_grid_single_field(
        ms,
        cgk,
        image,
        frequency_map=get_frequency_map(image, ms),
        n_frequency_planes=image.sizes["frequency"],
    )
    assert np.all(image.VISIBILITY_NORMALIZATION.values > 0)
    add_uv_sampling_grid_single_field(
        ms,
        cgk,
        image,
        frequency_map=get_frequency_map(image, ms),
        n_frequency_planes=image.sizes["frequency"],
    )
    assert np.all(image.UV_SAMPLING_NORMALIZATION.values > 0)


@pytest.mark.parametrize("context_kind", ["none", "boundaries", "observation"])
def test_get_frequency_map_maps_with_the_image_and_observation_context(context_kind):
    """get_frequency_map gives the map that the gridding functions made for a
    cube: nearest channel, with the intervals of get_frequency_boundaries, from the
    image or from the observation."""
    full = np.array([1.0e9, 1.2e9, 1.4e9])
    ms, image, _ = build_datasets(
        visibility_frequencies=[1.15e9, 1.16e9, 1.17e9], image_frequencies=full
    )
    expected = [1, 1, 1]
    if context_kind == "boundaries":
        image.frequency.attrs["frequency_boundaries"] = calculate_frequency_boundaries(
            full
        )
    elif context_kind == "observation":
        ms.frequency.attrs["image_frequency_boundaries"] = (
            calculate_frequency_boundaries([1.2e9], [1.1e9, 1.3e9])
        )
    if context_kind != "none":
        # Without its context the single plane would refuse these channels.
        image = image.isel(frequency=slice(1, 2))
        expected = [0, 0, 0]
    frequency_map = get_frequency_map(image, ms)
    assert frequency_map.dtype == np.int64
    np.testing.assert_array_equal(frequency_map, expected)
    np.testing.assert_array_equal(
        frequency_map,
        map_visibility_frequencies_to_image(
            ms.frequency.values,
            image.frequency.values,
            frequency_boundaries=get_frequency_boundaries(image, ms),
        ),
    )


@pytest.mark.parametrize(
    "function, grid_name, normalization_name",
    [
        (add_visibility_grid_single_field, "VISIBILITY", "VISIBILITY_NORMALIZATION"),
        (
            add_uv_sampling_grid_single_field,
            "UV_SAMPLING",
            "UV_SAMPLING_NORMALIZATION",
        ),
    ],
)
def test_an_all_zero_map_collapses_the_channels_onto_one_plane(
    function, grid_name, normalization_name
):
    """An all-zero map with one plane grids every channel onto that plane: the
    sum of the planes that the cube's map gives the channels, to rounding."""
    visibility_frequencies = np.array([1.0e9, 1.05e9, 1.1e9])
    cgk = as_gridding_kernel(create_prolate_spheroidal_kernel_1D(OVERSAMPLING, SUPPORT))
    images = {}
    for name, image_frequencies in (
        ("cube", visibility_frequencies),
        ("collapsed", [1.05e9]),
    ):
        ms, image, _ = build_datasets(
            visibility_frequencies=visibility_frequencies,
            image_frequencies=image_frequencies,
        )
        shape = ms["VISIBILITY"].shape
        ms["VISIBILITY"].values[...] = np.random.default_rng(3).standard_normal(shape)
        image.attrs["data_groups"]["residual"] = {}
        if name == "cube":
            planes = {"frequency_map": get_frequency_map(image, ms)}
            planes["n_frequency_planes"] = 3
        else:
            planes = {"frequency_map": np.zeros(3, np.int64), "n_frequency_planes": 1}
        function(ms, cgk, image, **planes)
        images[name] = image
    cube, collapsed = images["cube"], images["collapsed"]
    assert collapsed[grid_name].sizes["frequency"] == 1
    summed = cube[grid_name].values.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(
        collapsed[grid_name].values,
        summed,
        rtol=1e-12,
        atol=1e-12 * np.abs(summed).max(),
    )
    np.testing.assert_allclose(
        collapsed[normalization_name].values,
        cube[normalization_name].values.sum(axis=1, keepdims=True),
        rtol=1e-12,
    )


GRIDDER_FUNCTIONS = pytest.mark.parametrize(
    "function",
    [
        add_visibility_grid_single_field,
        add_uv_sampling_grid_single_field,
        get_visibility_grid_single_field,
    ],
)
GRIDDER_NAMES = pytest.mark.parametrize(
    "gridder", ["anti_alias", "direct_fourier_transform"]
)


def _three_channel_datasets(gridder):
    """A measurement set, an image of the same three channels with the model that
    ``gridder`` degrids, and the ``gcf_xds``."""
    ms, image, _ = build_datasets(n_l=20, n_m=20, n_baseline=4, n_chan=3)
    rng = np.random.default_rng(3)
    shape = ms["VISIBILITY"].shape
    ms["VISIBILITY"].values[...] = rng.standard_normal(shape)
    ms = ms.assign_coords(polarization=["XX", "YY"])
    image = image.assign_coords(time=[0.0], polarization=["XX", "YY"])
    if gridder == "anti_alias":
        shape = image["SKY_MODEL"].shape
        image["SKY_MODEL"].values[...] = rng.standard_normal(shape)
    else:
        image["SKY_MODEL"] = (
            ("time", "frequency", "polarization", "l", "m"),
            rng.standard_normal((1, 3, 2, 20, 20)),
        )
        image.attrs["data_groups"]["model"] = {"sky": "SKY_MODEL"}
    image.attrs["data_groups"]["residual"] = {}
    kernel = create_prolate_spheroidal_kernel_1D(OVERSAMPLING, SUPPORT)
    return ms, image, as_gridding_kernel(kernel)


def _call(function, gridder, ms, gcf_xds, image, frequency_map, n_frequency_planes=3):
    planes = (
        {}
        if function is get_visibility_grid_single_field
        else {"n_frequency_planes": n_frequency_planes}
    )
    function(ms, gcf_xds, image, gridder=gridder, frequency_map=frequency_map, **planes)


@pytest.mark.parametrize(
    "frequency_map, message",
    [
        ([0.5, 0, 0], "integer dtype"),
        ([0.0, 1.0, 2.0], "integer dtype"),
        ([np.nan, 1, 2], "integer dtype"),
        ([True, False, True], "integer dtype"),
        ([0, 1], "each of the 3 visibility channels"),
        ([[0, 1, 2]], "each of the 3 visibility channels"),
        ([0, 1, 3], "each of the 3 visibility channels"),
        ([-1, 1, 2], "each of the 3 visibility channels"),
        (np.array([0, 1, 2**63], np.uint64), "each of the 3 visibility channels"),
    ],
)
@GRIDDER_FUNCTIONS
@GRIDDER_NAMES
def test_an_invalid_map_is_refused_before_anything_is_added(
    gridder, function, frequency_map, message
):
    """A map without an integer plane of the grid for every channel leaves the
    image and the measurement set as they were."""
    ms, image, gcf_xds = _three_channel_datasets(gridder)
    ms_before, image_before = ms.copy(deep=True), image.copy(deep=True)
    with pytest.raises(ValueError, match=message):
        _call(function, gridder, ms, gcf_xds, image, frequency_map)
    xr.testing.assert_identical(ms, ms_before)
    xr.testing.assert_identical(image, image_before)


@GRIDDER_NAMES
def test_a_map_is_checked_against_the_planes_of_an_existing_grid(gridder):
    ms, image, gcf_xds = _three_channel_datasets(gridder)
    image = image.isel(frequency=slice(0, 1))
    function = add_visibility_grid_single_field
    _call(function, gridder, ms, gcf_xds, image, np.zeros(3, np.int64), 1)
    before = image.copy(deep=True)
    with pytest.raises(ValueError, match=r"plane of the grid \(0 to 0\)"):
        _call(function, gridder, ms, gcf_xds, image, [0, 1, 2], 1)
    with pytest.raises(ValueError, match="img_xds holds .* needs"):
        _call(function, gridder, ms, gcf_xds, image, [0, 1, 2], 3)
    xr.testing.assert_identical(image, before)


@GRIDDER_FUNCTIONS
@GRIDDER_NAMES
def test_every_integer_map_gives_the_results_of_an_int64_map(gridder, function):
    """int32, uint64, a list and a strided array: the same bits as int64."""

    def results(frequency_map):
        ms, image, gcf_xds = _three_channel_datasets(gridder)
        _call(function, gridder, ms, gcf_xds, image, frequency_map)
        if function is get_visibility_grid_single_field:
            return {"VISIBILITY_MODEL": ms["VISIBILITY_MODEL"].values}
        return {name: image[name].values for name in image if name != "SKY_MODEL"}

    expected = results(np.array([2, 0, 1], np.int64))
    assert all(values.any() for values in expected.values())
    for frequency_map in (
        np.array([2, 0, 1], np.int32),
        np.array([2, 0, 1], np.uint64),
        [2, 0, 1],
        np.array([2, 9, 0, 9, 1], np.int64)[::2],
    ):
        actual = results(frequency_map)
        assert actual.keys() == expected.keys()
        for name, values in expected.items():
            assert actual[name].tobytes() == values.tobytes(), name


if __name__ == "__main__":
    unittest.main()


def test_precomputed_boundaries_match_graph_at_adjacent_floats():
    """Closed float64 intervals preserve actual graph arithmetic, not rounded midpoints."""
    import json

    from graphviper.graph_tools.coordinate_utils import map_to_nearest_coordinate

    rng = np.random.default_rng(456)
    for axis in (
        np.array([0.0, 2.0, 8.0, 10.0, 30.0, 60.0, 65.0, 100.0]),
        np.array([100.0, 65.0, 60.0, 30.0, 10.0, 8.0, 2.0, 0.0]),
        np.array([30.0, 0.0, 100.0, 2.0, 65.0, 8.0, 60.0, 10.0]),
        4107516045.6904545 + np.arange(8) * 533950857.6451702,
        rng.uniform(1.0e9, 2.0e9, 40),
        np.array([-1.0e9, np.nextafter(1.0e9, np.inf)]),
    ):
        boundaries = json.loads(json.dumps(calculate_frequency_boundaries(axis)))
        endpoints = np.asarray(list(boundaries.values())).ravel()
        midpoints = (np.sort(axis)[:-1] + np.sort(axis)[1:]) / 2
        probes = np.concatenate(
            (
                axis,
                endpoints,
                midpoints,
                np.nextafter(endpoints, -np.inf),
                np.nextafter(endpoints, np.inf),
                np.nextafter(midpoints, -np.inf),
                np.nextafter(midpoints, np.inf),
                rng.uniform(axis.min() - np.ptp(axis), axis.max() + np.ptp(axis), 100),
            )
        )
        expected = map_to_nearest_coordinate(probes, axis)
        for indices in (
            np.arange(axis.size),
            np.arange(axis.size)[::2],
            np.array([0]),
            np.array([axis.size - 1]),
        ):
            local_axis = axis[indices]
            context = select_frequency_boundaries(boundaries, local_axis)
            assert len(context) == len(indices)
            for value, owner in zip(probes, expected, strict=True):
                if owner in indices:
                    actual = map_visibility_frequencies_to_image(
                        [value], local_axis, frequency_boundaries=context
                    )
                    assert indices[actual[0]] == owner
                else:
                    with np.testing.assert_raises_regex(
                        ValueError, "outside this task"
                    ):
                        map_visibility_frequencies_to_image(
                            [value], local_axis, frequency_boundaries=context
                        )


def test_boundary_preparation_rejects_invalid_axes_and_missing_channels():
    for axis in ([], [[1.0, 2.0]], [np.inf], [1.0, 1.0]):
        with np.testing.assert_raises(ValueError):
            calculate_frequency_boundaries(axis)
    with np.testing.assert_raises_regex(ValueError, "subset"):
        select_frequency_boundaries(calculate_frequency_boundaries([1.0, 2.0]), [3.0])


def test_precomputed_boundary_payload_scales_with_owned_channels():
    import pickle

    lengths = []
    for count in (100, 10000):
        axis = np.arange(count, dtype=float)
        boundaries = calculate_frequency_boundaries(axis)
        local = select_frequency_boundaries(boundaries, axis[50:51])
        assert len(local) == 1
        lengths.append(len(pickle.dumps(local)))
    assert lengths[0] == lengths[1]


@pytest.mark.parametrize(
    "observed",
    [
        [1.0e9, 1.1e9, 1.2e9, 2.0e9],
        [2.0e9, 1.2e9, 1.1e9, 1.0e9],
        [1.35e9, 1.45e9, 1.55e9, 1.65e9],
        [1.7e9],
        [1.5e9, 1.5e9],
    ],
)
def test_single_image_channel_uses_full_observation_boundaries(observed):
    import json

    from graphviper.graph_tools.coordinate_utils import map_to_nearest_coordinate

    observed = np.asarray(observed)
    image = [1.5e9]
    boundaries = json.loads(
        json.dumps(calculate_frequency_boundaries(image, observed), allow_nan=False)
    )
    selected = observed[map_to_nearest_coordinate(observed, image) == 0]
    if selected.size:
        np.testing.assert_array_equal(
            map_visibility_frequencies_to_image(
                selected, image, frequency_boundaries=boundaries
            ),
            np.zeros(selected.size, dtype=np.int64),
        )
    lo, hi = boundaries[str(image[0])]
    tolerance = 0.5 * np.diff(np.sort(observed)).max() if len(observed) > 1 else np.inf
    with np.errstate(over="ignore"):
        probes = (lo, hi, np.nextafter(lo, -np.inf), np.nextafter(hi, np.inf))
    for probe in probes:
        if not np.isfinite(probe):
            continue
        if abs(probe - image[0]) <= tolerance:
            np.testing.assert_array_equal(
                map_visibility_frequencies_to_image(
                    [probe], image, frequency_boundaries=boundaries
                ),
                [0],
            )
        else:
            with pytest.raises(ValueError, match="outside this task"):
                map_visibility_frequencies_to_image(
                    [probe], image, frequency_boundaries=boundaries
                )


def test_single_channel_observations_keep_distinct_intervals_after_slicing():
    import xarray as xr

    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        attach_observation_frequency_boundaries,
        calculate_observation_frequency_boundaries,
        get_frequency_boundaries,
    )

    full = {
        "wide": xr.Dataset(coords={"frequency": [1.0e9, 1.1e9, 1.2e9, 2.0e9]}),
        "narrow": xr.Dataset(coords={"frequency": [1.35e9, 1.45e9, 1.55e9, 1.65e9]}),
    }
    bounds = calculate_observation_frequency_boundaries([1.5e9], full)
    assert bounds["wide"] != bounds["narrow"]
    selected = {name: child.isel(frequency=slice(1, 3)) for name, child in full.items()}
    attach_observation_frequency_boundaries(selected, bounds)
    image = xr.Dataset(coords={"frequency": [1.5e9]})
    for child in selected.values():
        child = child.isel(frequency=slice(0, 1))
        np.testing.assert_array_equal(
            map_visibility_frequencies_to_image(
                child.frequency.values,
                image.frequency.values,
                frequency_boundaries=get_frequency_boundaries(image, child),
            ),
            [0],
        )
    with pytest.raises(ValueError, match="outside this task"):
        map_visibility_frequencies_to_image(
            [1.2e9], [1.5e9], frequency_boundaries=bounds["narrow"]
        )
    assert calculate_observation_frequency_boundaries([1.0e9, 2.0e9], full) == {}


def test_finished_image_metadata_cleanup_preserves_input_and_array_buffers():
    import copy

    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        without_frequency_mapping_metadata,
    )

    _, image, _ = build_datasets(
        visibility_frequencies=[1e9, 1.2e9],
        image_frequencies=[1e9, 1.2e9],
        sky_value=2.0 + 0j,
    )
    scientific_attrs = {
        "units": ["Hz"],
        "observer": "lsrk",
        "rest_frequency": {"data": 1.1e9, "units": ["Hz"]},
    }
    image.frequency.attrs = {
        **scientific_attrs,
        "frequency_boundaries": {"1000000000.0": [0.9e9, 1.1e9]},
        "image_frequency_boundaries": {},
        "observation_frequency_boundaries": {},
    }
    original_attrs = copy.deepcopy(image.frequency.attrs)
    cleaned = without_frequency_mapping_metadata(image)
    assert image.frequency.attrs == original_attrs
    assert cleaned.frequency.attrs == scientific_attrs
    np.testing.assert_array_equal(cleaned.frequency, image.frequency)
    for name in image.data_vars:
        assert cleaned[name].data is image[name].data
    assert without_frequency_mapping_metadata(cleaned) is cleaned


# 16 spectral windows with 64 channels each.
VLASS = 1.988e9 + 2e6 * np.arange(1024)
WINDOWS = VLASS.reshape(16, 64)
TWO_LINES = np.concatenate([line + 1e3 * np.arange(500) for line in (2e9, 4e9)])


def _group_of_channels(frequency, groups):
    """The group of each channel, as the imager finds it."""
    return get_frequency_map(
        xr.Dataset(coords={"frequency": groups}),
        xr.Dataset(coords={"frequency": frequency}),
    )


def test_the_groups_of_the_vlass_band_are_its_spectral_windows():
    """Also if windows are missing, and for two sets of channels that are 1 kHz apart."""
    groups = make_frequency_groups(VLASS[::-1], 2)
    np.testing.assert_allclose(groups, WINDOWS.mean(axis=1), rtol=1e-15)
    left = [0, 1, 2, 7, 11, 12, 15]
    groups = make_frequency_groups(WINDOWS[left], least_number=4)
    np.testing.assert_allclose(groups, WINDOWS[left].mean(axis=1), rtol=1e-15)
    both = np.concatenate([VLASS, VLASS + 1e3])
    groups = make_frequency_groups(both, least_number=12)
    np.testing.assert_array_equal(
        _group_of_channels(both, groups), np.tile(np.repeat(np.arange(16), 64), 2)
    )


@pytest.mark.parametrize(
    "frequency, least_number, largest_number",
    [
        (np.linspace(2e9, 4e9, 1000), 16, 16),
        *[(WINDOWS[3], number, number) for number in (2, 4, 8, 12, 16)],
        # Steps in the gaps have no channel: more steps, until 12 of them have one.
        (WINDOWS[[0, 1, 2, 7, 11, 12, 15]], 12, 14),
        (TWO_LINES, 12, 14),
        # The fifth channel is on the border of the two groups.
        (1e9 + 1e6 * np.arange(9), 2, 2),
        # The third channel is on the border of two of four steps. It belongs to the first
        # one, and the second one has no other: three groups need five steps.
        (1e9 + 1e7 * np.array([0, 1, 2, 9]), 3, 3),
    ],
)
def test_groups_of_channels(frequency, least_number, largest_number):
    """Each has channels, not wider than 6.5 percent, and the centres are in equal steps."""
    groups = make_frequency_groups(frequency, least_number=least_number)
    assert least_number <= groups.size <= largest_number
    channels = np.ravel(frequency)
    group = _group_of_channels(channels, groups)
    np.testing.assert_array_equal(np.unique(group), np.arange(groups.size))
    for i in range(groups.size):
        assert np.ptp(channels[group == i]) <= 0.065 * channels[group == i].min()
    steps = np.diff(groups) / np.diff(groups).min()
    np.testing.assert_allclose(steps, np.round(steps), rtol=0, atol=1e-3)


def test_a_group_for_each_channel():
    """If there are not more channels than groups. A channel of two Measurement Sets is one
    channel if the difference comes from rounding."""
    frequency = np.array([3.9e9, 2.1e9, 2.5e9, 3.3e9])
    for number in (4, 12):
        groups = make_frequency_groups(frequency, least_number=number)
        np.testing.assert_array_equal(groups, np.sort(frequency))
    # Far apart, each is alone.
    groups = make_frequency_groups(frequency, 1)
    np.testing.assert_array_equal(groups, np.sort(frequency))
    twice = np.concatenate([frequency, np.nextafter(frequency, 0.0)])
    groups = make_frequency_groups(twice, least_number=6)
    np.testing.assert_allclose(groups, np.sort(frequency), rtol=1e-15)
    np.testing.assert_array_equal(make_frequency_groups([3e9, 3e9], 1), [3e9])


@pytest.mark.parametrize(
    "arguments, message",
    [
        (([], 2), "must be positive and finite"),
        (([1e9, np.nan], 2), "must be positive and finite"),
        (([0.0, 1e9], 2), "must be positive and finite"),
        ((VLASS, 2, 0.0), "least_number and largest_width must be positive, got 2 and"),
        ((VLASS, 0), "least_number and largest_width must be positive"),
    ],
)
def test_bands_without_groups_are_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        make_frequency_groups(*arguments)
