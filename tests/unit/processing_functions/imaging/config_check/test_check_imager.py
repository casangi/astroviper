"""check_imager accepts the registered imagers of the imaging kind only."""

import pytest

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_MOSAIC,
    CUBE_SINGLE_FIELD,
    ImagingMode,
)
from astroviper.processing_functions.imaging.config_check.common import (
    configured_imager,
    continuum_imaging_mode,
    makes_channel_images,
)
from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
    check_imager,
)
from astroviper.processing_functions.imaging.imager_continuum_mvc_single_field import (
    ImagerContinuumMvcSingleField,
)
from astroviper.processing_functions.imaging.imager_registry import IMAGERS


class _ImagerContinuumMosaic(ImagerContinuumMvcSingleField):
    name = "continuum_mvc_mosaic"
    field_layout = "mosaic"


@pytest.mark.parametrize(
    "imager, imaging_kind, message",
    [
        (
            "continuum_single_field",
            "cube",
            "imager must be one of ('cube_single_field', 'cube_mosaic').",
        ),
        (
            "cube_single_field",
            "continuum",
            "imager must be one of ('continuum_single_field', "
            "'continuum_mvc_single_field', 'continuum_mvc_wide_field').",
        ),
    ],
)
def test_an_imager_of_another_kind_is_refused(imager, imaging_kind, message):
    with pytest.raises(ValueError) as error:
        check_imager(imager, imaging_kind=imaging_kind)
    assert str(error.value) == message


def test_a_mode_is_supported_when_an_imager_of_it_is_registered(monkeypatch):
    mosaic = ImagingMode("continuum", "mosaic")
    with pytest.raises(NotImplementedError, match="continuum mosaic imaging"):
        mosaic.require_supported()
    monkeypatch.setitem(IMAGERS, "continuum_mvc_mosaic", _ImagerContinuumMosaic)
    mosaic.require_supported()
    check_imager("continuum_mvc_mosaic", imaging_kind="continuum")
    config = {"continuum_mode": "mvc"}
    assert configured_imager(config, mode=mosaic) is _ImagerContinuumMosaic


def test_the_mode_of_a_continuum_imager():
    assert continuum_imaging_mode("continuum_mvc_wide_field") == CONTINUUM_SINGLE_FIELD
    with pytest.raises(ValueError, match="imager must be one of"):
        continuum_imaging_mode("cube_mosaic")


@pytest.mark.parametrize(
    "config, mode, name",
    [
        ({}, CUBE_SINGLE_FIELD, "cube_single_field"),
        ({}, CUBE_MOSAIC, "cube_mosaic"),
        (
            {"continuum_mode": "mfs"},
            CONTINUUM_SINGLE_FIELD,
            "continuum_single_field",
        ),
        (
            {"continuum_mode": "mvc"},
            CONTINUUM_SINGLE_FIELD,
            "continuum_mvc_single_field",
        ),
        (
            {"imager": "continuum_mvc_single_field"},
            CONTINUUM_SINGLE_FIELD,
            "continuum_mvc_single_field",
        ),
    ],
)
def test_the_imager_of_a_configuration(config, mode, name):
    assert configured_imager(config, mode=mode) is IMAGERS[name]


def test_a_configuration_without_an_imager_gets_no_check_of_a_mode():
    """The functions that MFS and MVC share are called without either."""
    assert configured_imager({}, mode=CONTINUUM_SINGLE_FIELD) is None
    assert not makes_channel_images({}, mode=CONTINUUM_SINGLE_FIELD)
    assert makes_channel_images({"continuum_mode": "mvc"}, mode=CONTINUUM_SINGLE_FIELD)
    assert makes_channel_images({}, mode=CUBE_SINGLE_FIELD)


def test_a_continuum_mode_of_no_imager_is_refused():
    with pytest.raises(ValueError, match="continuum_mode must be one of"):
        configured_imager({"continuum_mode": "cube"}, mode=CONTINUUM_SINGLE_FIELD)
