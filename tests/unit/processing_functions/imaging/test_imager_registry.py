"""The registry of the imagers maps each imager's name to its class."""

import pytest

from astroviper.processing_functions.imaging.imager_base import Imager
from astroviper.processing_functions.imaging.imager_cube_single_field import (
    ImagerCubeSingleField,
)
from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.utils.interface import Interface

METHODS = (
    "imaging_setup",
    "residual_update",
    "combine",
    "model_update",
    "imaging_conclude",
)

# (imaging_kind, field_layout, continuum_mode) of each imager.
CONSTANTS = {
    "cube_single_field": ("cube", "single_field", None),
}


def test_registry_maps_the_names_to_the_imagers():
    assert list(IMAGERS.items()) == [("cube_single_field", ImagerCubeSingleField)]


@pytest.mark.parametrize("name", list(CONSTANTS))
def test_every_registered_imager_is_an_interface_class_of_its_name(name):
    imager = IMAGERS[name]
    assert issubclass(imager, Imager)
    assert type(imager) is Interface
    assert imager.name == name
    assert (
        imager.imaging_kind,
        imager.field_layout,
        imager.continuum_mode,
    ) == CONSTANTS[name]
    for method in METHODS:
        assert isinstance(imager.__dict__[method], staticmethod)
