"""The registry of the imagers maps each imager's name to its class."""

import importlib
import json
import pathlib

import numpy as np
import pytest

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_MOSAIC,
    CUBE_SINGLE_FIELD,
)
from astroviper.processing_functions.imaging.imager_base import Imager
from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.processing_functions.imaging.imager_continuum_mvc_single_field import (
    ImagerContinuumMvcSingleField,
)
from astroviper.processing_functions.imaging.imager_continuum_single_field import (
    ImagerContinuumSingleField,
)
from astroviper.processing_functions.imaging.imager_cube_base import ImagerCube
from astroviper.processing_functions.imaging.imager_cube_mosaic import (
    ImagerCubeMosaic,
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
    "additive_variables",
    "combine",
    "static_products",
    "fit_primary_beam_taylor",
    "auto_mask",
    "residual_imaging_dict",
    "model_update",
    "accumulate_model",
    "prepare_model_uv",
    "install_model",
    "imaging_conclude",
)

# (imaging_kind, field_layout, continuum_mode, images_channels) of each imager.
CONSTANTS = {
    "cube_single_field": ("cube", "single_field", None, True),
    "cube_mosaic": ("cube", "mosaic", None, True),
    "continuum_single_field": ("continuum", "single_field", "mfs", False),
    "continuum_mvc_single_field": ("continuum", "single_field", "mvc", True),
}

# (map_task_model, static_variables,
# model_state_variables, approximate_hessian, caches) of each continuum imager.
CONTINUUM_CONSTANTS = {
    "continuum_single_field": (
        "model_uv_xds",
        ("PRIMARY_BEAM_REFERENCE",),
        ("SKY_MODEL",),
        False,
        (("mfs_visibility_grid", "visibility_memory_mode"),),
    ),
    "continuum_mvc_single_field": (
        "model_xds",
        (),
        ("SKY_MODEL", "PRIMARY_BEAM"),
        True,
        (
            ("wideband_primary_beam", "wideband_primary_beam_memory_mode"),
            ("mvc_visibility_grid", "visibility_memory_mode"),
        ),
    ),
}

# The methods that each imager defines.
DEFINED = {
    "cube_single_field": (
        "imaging_setup",
        "residual_update",
        "auto_mask",
        "residual_imaging_dict",
        "model_update",
        "imaging_conclude",
    ),
    "cube_mosaic": ("imaging_setup", "residual_update", "model_update"),
    "continuum_single_field": (
        "imaging_setup",
        "residual_update",
        "prepare_combine",
        "additive_variables",
        "combine",
        "static_products",
        "fit_primary_beam_taylor",
        "prepare_model_uv",
        "imaging_conclude",
    ),
    "continuum_mvc_single_field": (
        "imaging_setup",
        "residual_update",
        "prepare_combine",
        "additive_variables",
        "combine",
        "static_products",
        "fit_primary_beam_taylor",
        "prepare_model_uv",
        "imaging_conclude",
    ),
}

# The methods that the continuum imagers inherit from ImagerContinuum.
CONTINUUM_DEFINED = (
    "auto_mask",
    "residual_imaging_dict",
    "model_update",
    "accumulate_model",
    "install_model",
)


def test_registry_maps_the_names_to_the_imagers():
    assert list(IMAGERS.items()) == [
        ("cube_single_field", ImagerCubeSingleField),
        ("cube_mosaic", ImagerCubeMosaic),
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
        imager.images_channels,
    ) == CONSTANTS[name]
    assert tuple(m for m in METHODS if m in imager.__dict__) == DEFINED[name]
    for method in DEFINED[name]:
        assert isinstance(imager.__dict__[method], staticmethod)


@pytest.mark.parametrize("name", list(CONTINUUM_CONSTANTS))
def test_the_constants_and_the_shared_methods_of_the_continuum_imagers(name):
    imager = IMAGERS[name]
    assert (
        imager.map_task_model,
        imager.static_variables,
        imager.model_state_variables,
        imager.approximate_hessian,
        imager.caches,
    ) == CONTINUUM_CONSTANTS[name]
    assert tuple(m for m in METHODS if m not in DEFINED[name]) == CONTINUUM_DEFINED
    for method in CONTINUUM_DEFINED:
        assert getattr(imager, method) is getattr(ImagerContinuum, method)


@pytest.mark.parametrize(
    "base, names",
    [
        (ImagerCube, ["cube_single_field", "cube_mosaic"]),
        (ImagerContinuum, ["continuum_single_field", "continuum_mvc_single_field"]),
    ],
)
def test_each_family_of_imagers_shares_an_unregistered_base(base, names):
    assert type(base) is Interface
    assert base.__bases__ == (Imager,)
    assert base not in IMAGERS.values()
    assert [
        name for name, imager in IMAGERS.items() if issubclass(imager, base)
    ] == names


@pytest.mark.parametrize(
    "mode, continuum_mode, name",
    [
        (CUBE_SINGLE_FIELD, None, "cube_single_field"),
        (CUBE_MOSAIC, None, "cube_mosaic"),
        (CONTINUUM_SINGLE_FIELD, "mfs", "continuum_single_field"),
        (CONTINUUM_SINGLE_FIELD, "mvc", "continuum_mvc_single_field"),
        (CONTINUUM_SINGLE_FIELD, np.str_("mvc"), "continuum_mvc_single_field"),
        (CONTINUUM_SINGLE_FIELD, np.str_("mfs"), "continuum_single_field"),
    ],
    ids=["cube", "cube_mosaic", "mfs", "mvc", "numpy_str", "numpy_str_mfs"],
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
        pathlib.Path(
            module._PARAM_CONFIG_DIR, "image_continuum_single_field.param.json"
        ).read_text()
    )
    assert schema["image_continuum_single_field"]["continuum_mode"]["allowed"] == [
        imager.continuum_mode
        for imager in IMAGERS.values()
        if imager.imaging_kind == "continuum"
    ]
