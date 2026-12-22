"""The anti-alias gridder refuses a measurement set whose number of
polarizations differs from that of the grid it accumulates into.

The C++ kernels do not bounds-check the polarization map: without the check, a
later measurement set with more polarizations is gridded past the end of the
grid and of its normalization, and one with fewer into the grid's first planes.
"""

import numpy as np
import pytest
import xarray as xr
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.imaging.gridders.anti_alias import (
    anti_alias_grid_cpp,
)
from astroviper.processing_functions.imaging.gridders.anti_alias.gridder_anti_alias import (
    GridderAntiAlias,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    make_gridding_kernel,
)
from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
    add_uv_sampling_grid_single_field,
)
from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
    add_visibility_grid_single_field,
)

FREQUENCIES = np.array([1.00e9, 1.05e9])
CORRELATIONS = {2: ["XX", "YY"], 4: ["XX", "XY", "YX", "YY"]}
DIMS = ("time", "baseline_id", "frequency", "polarization")
GUARD = 8192
SENTINEL = 1234.5
FUNCTIONS = [add_visibility_grid_single_field, add_uv_sampling_grid_single_field]
#: The frequency map of the cube, whose image channels are the visibility channels.
CUBE = {
    "frequency_map": np.arange(FREQUENCIES.size),
    "n_frequency_planes": FREQUENCIES.size,
}


def _ms(n_pol):
    rng = np.random.default_rng(n_pol)
    shape = (2, 10, FREQUENCIES.size, n_pol)
    uvw = rng.uniform(-300.0, 300.0, (2, 10, 3))
    uvw[..., 2] *= 0.05
    ms_xds = xr.Dataset(
        {
            "VISIBILITY": (DIMS, rng.standard_normal(shape) + 0j),
            "UVW": (("time", "baseline_id", "uvw_label"), uvw),
            "WEIGHT_IMAGING": (DIMS, np.ones(shape)),
        },
        coords={"frequency": FREQUENCIES, "polarization": CORRELATIONS[n_pol]},
    )
    ms_xds.attrs["data_groups"] = {
        "base": {
            "correlated_data": "VISIBILITY",
            "uvw": "UVW",
            "weight_imaging": "WEIGHT_IMAGING",
        }
    }
    return ms_xds


def _image(n_pol):
    img_xds = make_empty_sky_image(
        phase_center=[0.0, 0.0],
        image_size=[24, 24],
        cell_size=[-2.0e-5, 2.0e-5],
        frequency_coords=FREQUENCIES,
        pol_coords=CORRELATIONS[n_pol],
        time_coords=[0],
        do_sky_coords=False,
    )
    img_xds.attrs["data_groups"] = {"residual": {}}
    return img_xds


def _guard(img_xds):
    """Move each array of ``img_xds`` into a buffer that ends in a sentinel tail,
    so that a write past an array lands in its tail; return the tails."""
    tails = {}
    for name in img_xds.data_vars:
        values = img_xds[name].values
        buffer = np.full(values.size + GUARD, SENTINEL, dtype=values.dtype)
        buffer[: values.size] = values.ravel()
        img_xds.variables[name].data = buffer[: values.size].reshape(values.shape)
        assert np.shares_memory(img_xds[name].values, buffer)
        tails[name] = buffer[values.size :]
    return tails


@pytest.mark.parametrize("function", FUNCTIONS)
@pytest.mark.parametrize(("n_pol", "later_n_pol"), [(2, 4), (4, 2)])
def test_a_later_measurement_set_with_other_polarizations_is_refused(
    function, n_pol, later_n_pol
):
    """The later call raises before gridding: the grid, its normalization and
    the memory after them are unchanged."""
    gcf_xds = make_gridding_kernel(None, 1.2)
    img_xds = _image(n_pol)
    function(_ms(n_pol), gcf_xds, img_xds, **CUBE)
    tails = _guard(img_xds)
    before = {name: img_xds[name].values.copy() for name in tails}

    with pytest.raises(ValueError, match="image polarization axis must match"):
        function(_ms(later_n_pol), gcf_xds, img_xds, **CUBE)

    for name, tail in tails.items():
        np.testing.assert_array_equal(img_xds[name].values, before[name])
        assert np.all(tail == SENTINEL), name


@pytest.mark.parametrize("function", FUNCTIONS)
def test_a_first_measurement_set_with_other_polarizations_than_the_image_is_refused(
    function,
):
    with pytest.raises(ValueError, match="polarization"):
        function(_ms(4), make_gridding_kernel(None, 1.2), _image(2), **CUBE)


@pytest.mark.parametrize(
    ("method", "kernel_name"),
    [("grid", "anti_alias_grid"), ("grid_uv_sampling", "anti_alias_grid_uv_sampling")],
)
def test_grid_methods_refuse_a_grid_of_other_polarizations_before_the_kernel(
    method, kernel_name, monkeypatch
):
    def kernel(*args, **kwargs):
        raise AssertionError("the kernel was called")

    monkeypatch.setattr(anti_alias_grid_cpp, kernel_name, kernel)
    ms_xds = _ms(4)
    with pytest.raises(ValueError, match="each of the 4 visibility correlations"):
        getattr(GridderAntiAlias, method)(
            ms_xds,
            _image(2),
            make_gridding_kernel(None, 1.2),
            weights=ms_xds["WEIGHT_IMAGING"].values,
            time_map=np.zeros(2, dtype=int),
            frequency_map=np.zeros(FREQUENCIES.size, dtype=int),
            polarization_map=np.arange(4),
            grid=np.zeros((1, 1, 2, 30, 30), dtype=np.complex128),
            normalization=np.zeros((1, 1, 2)),
            ms_data_group_in_name="base",
            fft_padding=1.2,
            processing_function_threads=1,
        )
