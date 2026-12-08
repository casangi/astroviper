"""The registry of the imagers maps each imager's name to its class."""

import importlib
import json
import pathlib

import numpy as np
import pytest

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_SINGLE_FIELD,
)
from astroviper.processing_functions.imaging.imager_base import Imager
from astroviper.processing_functions.imaging.imager_continuum_mvc_single_field import (
    ImagerContinuumMvcSingleField,
)
from astroviper.processing_functions.imaging.imager_continuum_single_field import (
    ImagerContinuumSingleField,
)
from astroviper.processing_functions.imaging.imager_cube_single_field import (
    ImagerCubeSingleField,
)
from astroviper.processing_functions.imaging.imager_registry import IMAGERS, imager_name
from astroviper.utils.interface import Interface

METHODS = (
    "imaging_setup",
    "residual_update",
    "prepare_combine",
    "combine",
    "model_update",
    "imaging_conclude",
)

# (imaging_kind, field_layout, continuum_mode) of each imager.
CONSTANTS = {
    "cube_single_field": ("cube", "single_field", None),
    "continuum_single_field": ("continuum", "single_field", "mfs"),
    "continuum_mvc_single_field": ("continuum", "single_field", "mvc"),
}

# The methods of Imager that each imager defines.
DEFINED = {
    "cube_single_field": (
        "imaging_setup",
        "residual_update",
        "combine",
        "model_update",
        "imaging_conclude",
    ),
    "continuum_single_field": (
        "imaging_setup",
        "residual_update",
        "prepare_combine",
        "imaging_conclude",
    ),
    "continuum_mvc_single_field": (
        "imaging_setup",
        "residual_update",
        "prepare_combine",
        "imaging_conclude",
    ),
}


def test_registry_maps_the_names_to_the_imagers():
    assert list(IMAGERS.items()) == [
        ("cube_single_field", ImagerCubeSingleField),
        ("continuum_single_field", ImagerContinuumSingleField),
        ("continuum_mvc_single_field", ImagerContinuumMvcSingleField),
    ]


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
    assert tuple(m for m in METHODS if m in imager.__dict__) == DEFINED[name]
    for method in DEFINED[name]:
        assert isinstance(imager.__dict__[method], staticmethod)


@pytest.mark.parametrize(
    "mode, continuum_mode, name",
    [
        (CUBE_SINGLE_FIELD, None, "cube_single_field"),
        (CONTINUUM_SINGLE_FIELD, "mfs", "continuum_single_field"),
        (CONTINUUM_SINGLE_FIELD, "mvc", "continuum_mvc_single_field"),
        (CONTINUUM_SINGLE_FIELD, np.str_("mvc"), "continuum_mvc_single_field"),
    ],
    ids=["cube", "mfs", "mvc", "numpy_str"],
)
def test_imager_name_finds_the_imager_of_the_mode(mode, continuum_mode, name):
    assert imager_name(mode, continuum_mode) == name


def test_imager_name_refuses_a_continuum_mode_of_no_imager():
    with pytest.raises(ValueError) as error:
        imager_name(CONTINUUM_SINGLE_FIELD, "mosaic")
    assert str(error.value) == (
        "continuum_mode must be one of ('mfs', 'mvc'); received 'mosaic'."
    )


def test_the_continuum_schema_allows_the_continuum_modes_of_the_imagers():
    module = importlib.import_module(
        "astroviper.distributed_applications.imaging.image_continuum_single_field"
    )
    schema = json.loads(
        pathlib.Path(module.__file__)
        .with_name("image_continuum_single_field.param.json")
        .read_text()
    )
    assert schema["image_continuum_single_field"]["continuum_mode"]["allowed"] == [
        imager.continuum_mode
        for imager in IMAGERS.values()
        if imager.imaging_kind == "continuum"
    ]
