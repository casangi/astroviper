"""Unit tests for the single-field point-spread-function processing function.

Exercises
:func:`astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function.make_point_spread_function_single_field`
on the local TW Hya processing set used by the stakeholder imaging test (the
download fixture for this data is not yet published, so these tests are skipped
when the local copy is absent).  The PSF normalization (peak ``1.0`` at the image
centre) is the same convention the stakeholder test validates against CASA. The
tests of the planes that are copies make their data.
"""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
    imaging_setup_single_field,
)
from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.calculate_imaging_weights import (
    calculate_imaging_weights,
)
from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
    make_point_spread_function_single_field,
)
from tests.unit.processing_functions.imaging import exact_small_field as field

# The processing set lives next to the stakeholder imaging test.
PS_STORE = (
    Path(__file__).resolve().parents[4]
    / "stakeholder"
    / "twhya_selfcal_lsrk_5chans.ps.zarr"
)


IMAGE_SIZE = [250, 250]
CELL_SIZE = np.array([-0.1, 0.1]) * np.pi / (180 * 3600)


@pytest.fixture(scope="module")
def psf_result():
    """Build the PSF for the local processing set (shared across tests).

    Mirrors the once-per-chunk setup: compute the imaging weights, then make the
    point spread function.
    """
    if not PS_STORE.exists():
        pytest.skip(f"local processing set not available: {PS_STORE}")
    from xradio.image import make_empty_sky_image
    from xradio.measurement_set import open_processing_set
    from xradio.measurement_set.load_processing_set import load_processing_set

    ps_meta = open_processing_set(str(PS_STORE))
    combined = ps_meta.xr_ps.get_combined_field_and_source_xds()
    phase_direction = combined.FIELD_PHASE_CENTER_DIRECTION.sel(
        field_name=combined.attrs["center_field_name"]
    ).values
    frequency_coords = ps_meta.xr_ps.get_freq_axis().values

    ps_xdt = load_processing_set(
        str(PS_STORE), data_group_name="base", load_sub_datasets=False
    )

    # Empty image in the correlation basis, with an empty residual data group.
    img_xds = make_empty_sky_image(
        phase_center=phase_direction,
        image_size=IMAGE_SIZE,
        cell_size=CELL_SIZE,
        frequency_coords=frequency_coords,
        pol_coords=["XX", "YY"],
        time_coords=[0],
        do_sky_coords=False,
    )
    img_xds.attrs["type"] = "image_dataset"
    img_xds.xr_img.add_data_group(
        new_data_group_name="residual",
        new_data_group={"description": "test", "date": "2026"},
    )

    # Imaging weights (WEIGHT_IMAGING) are required by the UV-sampling gridder.
    calculate_imaging_weights(
        ps_xdt,
        img_xds,
        imaging_weights_params={
            "weighting": "briggs",
            "robust": 0.5,
            "casa_weighting_implementation": True,
        },
        return_weight_density_grid=False,
        ms_data_group_in_name="base",
        ms_data_group_out_name="base",
        ms_data_group_out_modified={"weight_imaging": "WEIGHT_IMAGING"},
    )

    image_params = {
        "image_size": IMAGE_SIZE,
        "cell_size": CELL_SIZE,
        "fft_padding": 1.2,
        "cpp_gridder": True,
    }
    return_df = make_point_spread_function_single_field(
        ps_xdt,
        img_xds,
        image_params,
        ms_data_group_in_name="base",
        image_data_group_in_name="residual",
        image_data_group_out_name="residual",
        processing_function_threads=1,
        fft_backend="scipy",
        complex_dtype=np.complex128,
    )
    n_freq = len(frequency_coords)
    return img_xds, return_df, n_freq


def test_point_spread_function_shape_and_finite(psf_result):
    img_xds, _, n_freq = psf_result
    assert "POINT_SPREAD_FUNCTION" in img_xds.data_vars
    psf = img_xds["POINT_SPREAD_FUNCTION"]
    assert psf.dims == ("time", "frequency", "polarization", "l", "m")
    assert psf.shape == (1, n_freq, 2, IMAGE_SIZE[0], IMAGE_SIZE[1])
    assert np.all(np.isfinite(psf.values))


def test_point_spread_function_registered_in_data_group(psf_result):
    img_xds, _, _ = psf_result
    residual_group = img_xds.attrs["data_groups"]["residual"]
    assert residual_group["point_spread_function"] == "POINT_SPREAD_FUNCTION"


def test_point_spread_function_peak_normalized_at_centre(psf_result):
    """The PSF peaks at the image centre with value 1.0 (CASA convention)."""
    img_xds, _, n_freq = psf_result
    psf = img_xds["POINT_SPREAD_FUNCTION"].values
    cy, cx = IMAGE_SIZE[0] // 2, IMAGE_SIZE[1] // 2
    for f in range(n_freq):
        plane = psf[0, f, 0]
        assert plane[cy, cx] == pytest.approx(1.0, abs=1e-5)
        peak = np.unravel_index(np.argmax(plane), plane.shape)
        assert peak == (cy, cx)


def test_point_spread_function_timing_columns(psf_result):
    _, return_df, _ = psf_result
    for column in ("T_gcf", "T_vis_mask", "T_uv_sampling_grid", "T_fft_norm"):
        assert column in return_df.columns
        assert float(return_df[column].iloc[0]) >= 0.0


@pytest.mark.parametrize("weights_are_equal", [True, False])
@pytest.mark.parametrize(
    "gridder", ["anti_alias", "w_projection", "direct_fourier_transform"]
)
def test_equal_planes_are_one_in_memory(gridder, weights_are_equal):
    """One thread gives the same bits to planes made one by one. The images have the same
    arrays and data groups, also if the weights of one correlation differ. Planes with the
    same bits share their memory, however they were made."""
    (ps_xdt, img_xds, image_params, weighting, _), _ = field.image_arguments(
        [field.observe(n_time=4)]
    )
    calculate_imaging_weights(
        ps_xdt,
        img_xds,
        weighting,
        ms_data_group_in_name="base",
        ms_data_group_out_name="base",
    )
    if not weights_are_equal:
        ps_xdt["ms_0"].WEIGHT_IMAGING.values[::2, ..., 1] *= 0.5
    img_xds.xr_img.add_data_group("residual", {"description": ""})
    images = [img_xds.copy(deep=True) for _ in range(2)]
    for image, copy_equal_planes in zip(images, (False, True), strict=True):
        make_point_spread_function_single_field(
            ps_xdt,
            image,
            image_params,
            image_data_variables_keep=["uv_sampling"],
            gridder=gridder,
            copy_equal_planes=copy_equal_planes,
        )
        del image.attrs["data_groups"]["residual"]["date"]
    xr.testing.assert_identical(*images)
    for image in images:
        psf = image.POINT_SPREAD_FUNCTION.values[0, 0]
        assert psf.shape[0] == 4
        assert np.array_equal(psf[1], psf[0]) == weights_are_equal
        assert np.shares_memory(psf[1], psf[0]) == weights_are_equal


def test_the_setup_with_beam_models_makes_one_plane():
    """Made one by one with several threads, the planes can have different rounding errors.
    Copies never have."""
    psf = {}
    for of_the_beams in ("beam_models", "primary_beam_params"):
        arguments, options = field.image_arguments([field.observe(n_time=4)])
        options["primary_beam_params"] = {"telescope": "vla"}
        imaging_setup_single_field(
            *arguments[:-1],
            processing_set_data_group_name="base",
            single_precision_image=False,
            processing_function_threads=4,
            gridder="w_projection",
            **{of_the_beams: options[of_the_beams]},
        )
        psf[of_the_beams] = arguments[1].POINT_SPREAD_FUNCTION.values[0, 0]
    copies, one_by_one = psf["beam_models"], psf["primary_beam_params"]
    assert (copies == copies[0]).all()
    np.testing.assert_allclose(copies, one_by_one, rtol=0, atol=1e-8)
