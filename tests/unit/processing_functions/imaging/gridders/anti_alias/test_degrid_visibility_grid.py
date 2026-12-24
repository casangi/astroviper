"""Unit tests for ``degrid_visibility_grid_single_field`` (shared primitive).

Coverage:
  * Input contracts: frequency-map length and range, grid dimensionality,
    polarization-axis agreement with the measurement set.
  * A direct call with an identity frequency map reproduces
    ``get_visibility_grid_single_field`` with the map of ``get_frequency_map``.
  * Output allocation (complex128) and data-group registration.
"""

import unittest

import numpy as np

from astroviper.processing_functions.imaging.gridders.anti_alias.degrid_visibility_grid import (
    degrid_visibility_grid_single_field,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    as_gridding_kernel,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.gcf_prolate_spheroidal import (
    create_prolate_spheroidal_kernel_1D,
)
from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
    get_visibility_grid_single_field,
)
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from astroviper.processing_functions.imaging.utils.plane_mapping import (
    get_polarization_map,
    get_time_map,
)
from tests.unit.processing_functions.imaging.degrid_test_datasets import (
    OVERSAMPLING,
    SUPPORT,
    build_datasets,
)


def _degrid(ms_xds, gcf_xds, img_xds, grid, frequency_map, **settings):
    degrid_visibility_grid_single_field(
        ms_xds,
        gcf_xds,
        img_xds,
        grid,
        get_time_map(img_xds, ms_xds),
        frequency_map,
        get_polarization_map(img_xds, ms_xds),
        **settings,
    )


class TestDegridVisibilityGridSingleField(unittest.TestCase):
    def setUp(self):
        self.cgk = as_gridding_kernel(
            create_prolate_spheroidal_kernel_1D(OVERSAMPLING, SUPPORT)
        )

    # ------------------------------------------------------------------
    # Input contracts
    # ------------------------------------------------------------------
    def test_rejects_frequency_map_with_wrong_length(self):
        """The frequency map must contain one entry per visibility channel."""
        ms_xds, img_xds, _ = build_datasets(n_chan=2)

        with self.assertRaisesRegex(ValueError, "each of the 2 visibility channels"):
            _degrid(
                ms_xds,
                self.cgk,
                img_xds,
                img_xds["SKY_MODEL"].values,
                np.array([0], dtype=np.int64),
            )

    def test_rejects_non_five_dimensional_grid(self):
        """The shared primitive requires a five-dimensional UV grid."""
        ms_xds, img_xds, _ = build_datasets(n_chan=2)

        with self.assertRaisesRegex(ValueError, "grid must have dimensions"):
            _degrid(
                ms_xds,
                self.cgk,
                img_xds,
                img_xds["SKY_MODEL"].values[0],
                np.array([0, 1], dtype=np.int64),
            )

    def test_rejects_out_of_range_frequency_map(self):
        """Every mapped visibility channel must name an existing grid plane."""
        ms_xds, img_xds, _ = build_datasets(n_chan=2)

        for bad_map in ([0, 2], [-1, 1]):
            with self.subTest(frequency_map=bad_map):
                with self.assertRaisesRegex(ValueError, "each of the 2 visibility"):
                    _degrid(
                        ms_xds,
                        self.cgk,
                        img_xds,
                        img_xds["SKY_MODEL"].values,
                        np.array(bad_map, dtype=np.int64),
                    )

    def test_rejects_polarization_axis_mismatch(self):
        """The C++ kernel does not bounds-check the polarization map,
        so a grid with fewer polarization planes than the MS is rejected."""
        ms_xds, img_xds, _ = build_datasets(n_chan=2, n_pol=2)

        with self.assertRaisesRegex(
            ValueError, "each of the 2 visibility correlations"
        ):
            _degrid(
                ms_xds,
                self.cgk,
                img_xds,
                img_xds["SKY_MODEL"].values[:, :, :1],
                np.array([0, 1], dtype=np.int64),
            )
        # Nothing was written / registered before the check fired.
        self.assertNotIn("VISIBILITY_MODEL", ms_xds)

    # ------------------------------------------------------------------
    # Behaviour
    # ------------------------------------------------------------------
    def test_identity_map_matches_cube_wrapper(self):
        """A direct call with an identity frequency map reproduces the cube
        wrapper bit for bit."""
        ms_direct, img_xds, _ = build_datasets(n_chan=3, sky_value=0.0 + 0.0j)
        sky = img_xds["SKY_MODEL"].values
        for channel in range(3):
            sky[:, channel] = channel + 1.0
        ms_wrapper = ms_direct.copy(deep=True)

        get_visibility_grid_single_field(
            ms_wrapper,
            self.cgk,
            img_xds,
            frequency_map=get_frequency_map(img_xds, ms_wrapper),
        )
        _degrid(
            ms_direct,
            self.cgk,
            img_xds,
            sky,
            np.arange(3, dtype=np.int64),
        )

        np.testing.assert_array_equal(
            ms_direct["VISIBILITY_MODEL"].values, ms_wrapper["VISIBILITY_MODEL"].values
        )
        for channel in range(3):
            np.testing.assert_allclose(
                ms_direct["VISIBILITY_MODEL"].values[:, :, channel],
                channel + 1.0,
                atol=1e-12,
            )

    def test_allocates_complex128_output_and_registers_group(self):
        """The output is allocated as complex128 (even for a complex64 grid)
        and the output data group is registered with the given description."""
        ms_xds, img_xds, _ = build_datasets(n_chan=2)
        grid = img_xds["SKY_MODEL"].values.astype(np.complex64)

        _degrid(
            ms_xds,
            self.cgk,
            img_xds,
            grid,
            np.arange(2, dtype=np.int64),
            description="test description",
        )

        out = ms_xds["VISIBILITY_MODEL"]
        self.assertEqual(out.dtype, np.complex128)
        self.assertEqual(out.dims, ms_xds["VISIBILITY"].dims)
        groups = ms_xds.attrs["data_groups"]
        self.assertEqual(groups["model"]["correlated_data"], "VISIBILITY_MODEL")
        self.assertIn("test description", groups["model"]["description"])
        np.testing.assert_allclose(out.values, 2.0 + 0.0j, atol=1e-5)

    def test_cached_prediction_uses_weight_template_and_reuses_output(self):
        """Cached continuum prediction needs no observed visibility array."""
        ms, image, _ = build_datasets(n_chan=2)
        ms["WEIGHT_IMAGING"] = ms["VISIBILITY"].real.copy(deep=True)
        ms.attrs["data_groups"]["base"]["weight_imaging"] = "WEIGHT_IMAGING"
        ms = ms.drop_vars("VISIBILITY")
        grid = image["SKY_MODEL"].values.astype(np.complex64)
        mapping = np.arange(2, dtype=np.int64)
        _degrid(ms, self.cgk, image, grid, mapping)
        output = ms["VISIBILITY_MODEL"].values
        self.assertEqual(output.dtype, np.complex128)
        self.assertEqual(ms["VISIBILITY_MODEL"].dims, ms["WEIGHT_IMAGING"].dims)
        np.testing.assert_allclose(output, 2.0, atol=1e-5)
        grid *= 2
        _degrid(ms, self.cgk, image, grid, mapping)
        self.assertIs(ms["VISIBILITY_MODEL"].values, output)
        np.testing.assert_allclose(output, 4.0, atol=1e-5)

    def test_noncontiguous_grid_matches_contiguous_grid(self):
        """The shared primitive protects both cube and continuum callers."""
        ms, image, _ = build_datasets(n_chan=2)
        grid = image["SKY_MODEL"].values.copy()
        grid[:, 1] *= 3
        other = ms.copy(deep=True)
        strided = np.asfortranarray(grid)
        self.assertFalse(strided.flags.c_contiguous)
        mapping = np.arange(2, dtype=np.int64)
        _degrid(ms, self.cgk, image, grid, mapping)
        _degrid(other, self.cgk, image, strided, mapping)
        np.testing.assert_array_equal(ms["VISIBILITY_MODEL"], other["VISIBILITY_MODEL"])

    def test_missing_allocation_template_reports_error(self):
        ms, image, _ = build_datasets(n_chan=2)
        ms = ms.assign_coords(polarization=np.arange(ms.sizes["polarization"]))
        ms = ms.drop_vars(["VISIBILITY", "WEIGHT_IMAGING"])
        with self.assertRaisesRegex(KeyError, "imaging-weight template"):
            _degrid(
                ms,
                self.cgk,
                image,
                image["SKY_MODEL"].values,
                np.arange(2, dtype=np.int64),
            )


if __name__ == "__main__":
    unittest.main()
