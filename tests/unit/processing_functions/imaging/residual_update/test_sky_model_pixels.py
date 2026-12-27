"""The pixels of a sky model that have flux, on planes made by hand."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.residual_update.sky_model_pixels import (
    NO_FLUX,
    find_model_pixels,
    find_pixels_with_flux,
    has_these_pixels,
    with_pixels,
    without_pixels,
)
from astroviper.processing_functions.imaging.residual_update.take_model_step import (
    remember_model_step,
)

DIMS = ("time", "frequency", "polarization", "l", "m")
# The parts of the pixels that have flux: one takes less memory as a list, one does not.
PARTS = (0.0, 0.01, 0.4, 0.6, 1.0)


def _models(dtype):
    """One plane for each part, in blocks of 70 rows for the threads."""
    rng = np.random.default_rng(7)
    models = rng.normal(size=(1, 1, len(PARTS), 300, 1000)).astype(dtype)
    for polarization, part in enumerate(PARTS):
        models[0, 0, polarization][rng.random((300, 1000)) >= part] = 0.0
    return models


@pytest.mark.parametrize("dtype", ["f4", "f8"])
@pytest.mark.parametrize("threads", [1, 3])
def test_a_sky_model_comes_back_from_its_pixels(dtype, threads):
    """Another order of the axes, and the attributes and coordinates stay, too."""
    models = _models(dtype)
    image = xr.DataArray(
        models, dims=DIMS, coords={"l": np.arange(300.0)}, name="SKY_MODEL"
    )
    image = image.assign_attrs(units="Jy/pixel").transpose(..., "polarization")
    pixels = find_model_pixels(image, threads)
    empty = without_pixels(image)
    assert empty.values.strides == 5 * (0,)
    found = with_pixels(empty, pixels)
    assert found.identical(image) and found.name == image.name
    assert found.values.flags.writeable

    for (_, _, polarization), of_plane in pixels.items():
        plane = models[0, 0, polarization]
        is_whole = PARTS[polarization] > 0.5 + 0.1 * (dtype == "f8")
        assert (of_plane.pixels is None) == is_whole
        n_bytes = sum(a.nbytes for a in of_plane if a is not None)
        assert n_bytes <= plane.nbytes and not np.may_share_memory(of_plane[1], plane)
        assert np.array_equal(of_plane.between(1500, 7000), plane.flat[1500:7000])
        assert has_these_pixels(plane, of_plane, threads)
        # One more pixel, one less and one with another value.
        with_flux, without = np.flatnonzero(plane), np.flatnonzero(plane == 0.0)
        for pixel, value in (
            (without[:1], 1.0),
            (with_flux[-1:], 0.0),
            (with_flux[:1], 9),
        ):
            other = plane.copy()
            other.flat[pixel] = value
            assert has_these_pixels(other, of_plane, threads) == (len(pixel) == 0)
            of_other = find_pixels_with_flux(other, threads)
            assert of_plane.is_same(of_other) == (len(pixel) == 0)


def test_the_planes_before_a_model_update():
    """Without a sky model they have no flux. The residual image is a copy, or itself."""
    residual = np.random.default_rng(2).normal(size=(1, 1, 2, 5, 4))
    img_xds = xr.Dataset({"SKY_RESIDUAL": (DIMS, residual)})
    img_xds.attrs["data_groups"] = {"residual": {"sky": "SKY_RESIDUAL"}}
    for copy_residual in (True, False):
        kept = remember_model_step(img_xds, {}, copy_residual)
        assert kept["model"] == {(0, 0, 0): NO_FLUX, (0, 0, 1): NO_FLUX}
        assert np.array_equal(kept["residual"], residual)
        assert np.may_share_memory(kept["residual"], residual) != copy_residual
