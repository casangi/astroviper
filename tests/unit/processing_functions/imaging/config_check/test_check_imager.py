"""check_imager accepts the registered imagers of the imaging mode only."""

import pytest

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_SINGLE_FIELD,
    ImagingMode,
)
from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
    check_imager,
)


def test_the_cube_imager_is_accepted_for_a_cube():
    assert check_imager("cube_single_field", mode=CUBE_SINGLE_FIELD) is None


@pytest.mark.parametrize(
    "imager, mode, message",
    [
        (
            "continuum_single_field",
            CUBE_SINGLE_FIELD,
            "imager must be one of ('cube_single_field',).",
        ),
        (
            "cube_single_field",
            CONTINUUM_SINGLE_FIELD,
            "imager must be one of ('continuum_single_field', "
            "'continuum_mvc_single_field').",
        ),
    ],
)
def test_an_imager_of_another_mode_is_refused(imager, mode, message):
    with pytest.raises(ValueError) as error:
        check_imager(imager, mode=mode)
    assert str(error.value) == message


def test_a_mosaic_is_refused():
    with pytest.raises(NotImplementedError, match="cube mosaic imaging"):
        check_imager("cube_single_field", mode=ImagingMode("cube", "mosaic"))
