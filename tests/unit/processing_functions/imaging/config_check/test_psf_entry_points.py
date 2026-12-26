"""PSF entry points retain validation and dispatch DFT without building a kernel."""

import importlib
from unittest.mock import Mock

import pytest
import xarray as xr

from astroviper.processing_functions.imaging import config_check


def test_psf_rejects_invalid_configuration_before_reading_data():
    module = importlib.import_module(
        "astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function"
    )
    with pytest.raises(ValueError, match="frequency_coords"):
        module.make_point_spread_function_continuum_single_field(
            None, None, {"frequency_coords": [0.0]}
        )


@pytest.mark.parametrize("checked", [False, True])
def test_mfs_dft_dispatch_preserves_configuration_and_skips_kernel(
    monkeypatch, checked
):
    module = importlib.import_module(
        "astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function"
    )
    kernel = importlib.import_module(
        "astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term"
    )
    check = Mock(wraps=config_check.check_residual_update)
    monkeypatch.setattr(config_check, "check_residual_update", check)
    build = Mock(side_effect=AssertionError("DFT needs no kernel table"))
    monkeypatch.setattr(kernel, "make_gridding_kernel", build)
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.utils.drop_auto_correlations", Mock()
    )
    transform = Mock()
    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.residual_update."
        "make_visibility_grid.add_taylor_grid_single_field",
        transform,
    )
    ps_xdt = {"ms": object()}
    img_xds = xr.Dataset(attrs={"data_groups": {"residual": {}}})
    params = {"n_taylor_terms": 2, "reference_frequency": 1e9}
    module.make_point_spread_function_continuum_single_field(
        ps_xdt,
        img_xds,
        params,
        input_checked=checked,
        gridder="direct_fourier_transform",
    )
    assert img_xds is img_xds
    assert check.call_count == (0 if checked else 1)
    transform.assert_called_once()
    assert transform.call_args.args == (ps_xdt, None, img_xds)
    assert transform.call_args.kwargs["n_planes"] == 3
    assert transform.call_args.kwargs["reference_frequency"] == 1e9
    assert transform.call_args.kwargs["fft_padding"] is None
    assert transform.call_args.kwargs["gridder"] == "direct_fourier_transform"
    build.assert_not_called()
    assert params == {"n_taylor_terms": 2, "reference_frequency": 1e9}
