"""Each stage of the continuum imager with beam models as its caller runs it: a processing
function has checked the call, or it says ``input_checked=False``."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.imaging_setup.fit_point_spread_function_continuum import (
    point_spread_function_gaussian_fit_continuum,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    turn_taylor_residual,
)
from tests.unit.processing_functions.imaging import exact_small_continuum as continuum
from tests.unit.processing_functions.imaging import exact_small_field as field

IMAGER = continuum.IMAGER
PARAMS = continuum.image_params(2, continuum.IMAGE_FREQUENCY)


@pytest.fixture(scope="module")
def cycle():
    """The images after a residual update, and what :func:`.exact_small_continuum.prepare`
    returns beside them."""
    ms_xdt = continuum.observe(
        continuum.DATA_FREQUENCY, continuum.SOURCES[:1], n_time=3
    )
    img_xds, prepared = continuum.prepare([ms_xdt], PARAMS)
    point_spread_function_gaussian_fit_continuum(img_xds)
    continuum.add_residual(img_xds, prepared)
    return img_xds, prepared, ms_xdt


def stage(name, cycle):
    """A method of the imager with right arguments, and what it changes."""
    img_xds, prepared, ms_xdt = cycle
    img_xds = img_xds.copy(deep=True)
    products = prepared["config"]["setup_products"]
    ps_xdt, of_channel = continuum.channels_of([ms_xdt.copy(deep=True)], PARAMS, 0)
    options = {"processing_set_data_group_name": "base", "gridder": "w_projection"}
    if name == "imaging_setup":
        beam_models = [
            field.beam_dataset(model, "circular", np.inf) for model in field.BEAM_MODELS
        ]
        return (
            (ps_xdt, of_channel, PARAMS, {"weighting": "natural"}),
            {**options, "beam_models": beam_models},
            of_channel,
        )
    if name == "residual_update":
        ps_xdt, antenna_responses = prepared["channels"][0]
        products = {**products, "antenna_responses": antenna_responses}
        return (
            (ps_xdt, of_channel, None, PARAMS, False),
            {**options, "setup_products": products},
            of_channel,
        )
    if name == "imaging_conclude":
        IMAGER.install_model(img_xds, continuum.sky(img_xds, continuum.SOURCES[:1]))
        return (img_xds,), {"setup_products": products}, img_xds
    turn_taylor_residual(img_xds, products["taylor_normalization_xds"], True)
    if name == "auto_mask":
        return (img_xds,), {"auto_mask_params": {}}, img_xds
    limits = {
        "max_iter_per_cycle_updated": np.full((1, 1, 4), 10),
        "threshold_per_cycle": np.full((1, 1, 4), 0.1),
    }
    return (
        (img_xds, "mtmfs", {**continuum.CYCLE_CONTROLS, **limits}),
        {"setup_products": products},
        img_xds,
    )


@pytest.mark.parametrize(
    "name, wrong, message",
    [
        ("imaging_setup", {"gridder": "nearest"}, "gridder must be one of"),
        ("imaging_setup", {"psf_region_size": 4.0}, "psf_region_size must be above 0"),
        ("residual_update", {"fft_backend": "fftw"}, "fftw"),
        ("auto_mask", {"auto_mask_params": {"noise_threshold": -1.0}}, "noise_thr"),
        ("model_update", {"kernels": "fastest"}, "fastest"),
        ("imaging_conclude", {"restoration_output": "true"}, "restoration_output"),
    ],
)
def test_a_stage_checks_a_call_that_nobody_has_checked(name, wrong, message, cycle):
    arguments, options, img_xds = stage(name, cycle)
    before = img_xds.copy(deep=True)
    with pytest.raises(ValueError, match=message):
        getattr(IMAGER, name)(*arguments, **options | wrong)
    assert img_xds.identical(before)
    getattr(IMAGER, name)(*arguments, **options)
    assert not img_xds.identical(before)


@pytest.mark.parametrize("gridder, n_power", [("w_projection", 1), ("anti_alias", 0)])
def test_the_setup_has_the_power_of_n_of_its_gridder(gridder, n_power, cycle):
    """A source of flux ``S`` has the value ``n**n_power S`` in the images of a gridder. The
    images of the other tests are too small to show a wrong power."""
    arguments, options, _ = stage("imaging_setup", cycle)
    _, products = IMAGER.imaging_setup(*arguments, **options | {"gridder": gridder})
    terms = products["taylor_setup_sums_xds"].attrs["taylor_terms"]
    assert terms["n_power"] == n_power


def test_the_setup_for_regions(cycle):
    """It keeps the weights of the regions, and of the point spread functions of the image
    only that of order 0, which the clean beam and the automatic mask need."""
    sums, weights = [], []
    for psf_region_size in (None, 2.0 * field.ARCMIN):
        arguments, options, _ = stage("imaging_setup", cycle)
        _, products = IMAGER.imaging_setup(
            *arguments, **options, psf_region_size=psf_region_size
        )
        sums.append(products["taylor_setup_sums_xds"].POINT_SPREAD_FUNCTION_SUM)
        weights.append(products["region_weights"])
    assert weights[0] is None
    assert list(weights[1]) == ["ms_0"]
    assert sums[0].sizes["psf_taylor_order"] == 3
    assert sums[1].psf_taylor_order.values.tolist() == [0]
    np.testing.assert_array_equal(sums[1], sums[0].isel(psf_taylor_order=[0]))
