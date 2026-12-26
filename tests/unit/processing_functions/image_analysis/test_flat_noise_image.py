import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.image_analysis import flat_noise_image


def test_flat_noise_dataarray_keeps_coordinates_and_mask():
    sky = xr.DataArray(
        [[4.0, np.nan], [6.0, -2.0]],
        dims=("l", "m"),
        coords={"l": [-1, 0], "m": [1, 2]},
        attrs={"sky_convention": "flat_sky", "units": "Jy/beam"},
    )
    beam = xr.DataArray([[0.25, 0.0], [0.5, 1.0]], dims=sky.dims, coords=sky.coords)
    result = flat_noise_image(sky, beam.transpose())
    np.testing.assert_equal(result.values, [[1, np.nan], [3, -2]])
    xr.testing.assert_identical(flat_noise_image(result), result)
    assert (
        result.attrs["sky_convention"]
        == result.attrs["primary_beam_convention"]
        == "flat_noise"
    )
    assert result.attrs["units"] == "Jy/beam"
    assert result.coords.equals(sky.coords)
    assert sky[0, 0] == 4 and sky.attrs["sky_convention"] == "flat_sky"


def test_untagged_pixels_and_invalid_metadata():
    sky = np.array([4.0])
    assert flat_noise_image(sky) is sky
    with pytest.raises(ValueError, match="requires a primary beam"):
        flat_noise_image(sky, sky_attrs={"sky_convention": "flat_sky"})
    with pytest.raises(ValueError, match="unknown"):
        flat_noise_image(sky, sky_attrs={"sky_convention": "unknown"})
