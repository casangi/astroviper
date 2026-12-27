"""The registry of the imagers maps each imager's name to its class."""

import importlib
import json
import pathlib

import numpy as np
import pytest

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_MOSAIC,
    CONTINUUM_SINGLE_FIELD,
    CUBE_MOSAIC,
    CUBE_SINGLE_FIELD,
)
from astroviper.processing_functions.imaging.imager_base import Imager
from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.processing_functions.imaging.imager_continuum_mvc_mosaic import (
    ImagerContinuumMvcMosaic,
)
from astroviper.processing_functions.imaging.imager_continuum_mvc_single_field import (
    ImagerContinuumMvcSingleField,
)
from astroviper.processing_functions.imaging.imager_continuum_mvc_wide_field import (
    ImagerContinuumMvcWideField,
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

# (imaging_kind, field_layout, continuum_mode, uses_beam_models, images_channels) of each
# imager.
CONSTANTS = {
    "cube_single_field": ("cube", "single_field", None, None, True),
    "cube_mosaic": ("cube", "mosaic", None, None, True),
    "continuum_single_field": ("continuum", "single_field", "mfs", False, False),
    "continuum_mvc_single_field": ("continuum", "single_field", "mvc", False, True),
    "continuum_mvc_wide_field": ("continuum", "single_field", "mvc", True, True),
    "continuum_mvc_mosaic": ("continuum", "mosaic", "mvc", True, True),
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
    **dict.fromkeys(
        ("continuum_mvc_wide_field", "continuum_mvc_mosaic"),
        ("sky_xds", (), ("SKY_MODEL", "PRIMARY_BEAM"), False, ()),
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
    # The others are those of the imager of one field with beam models.
    "continuum_mvc_mosaic": (
        "imaging_setup",
        "residual_update",
        "combine",
        "model_update",
        "imaging_conclude",
    ),
}

# The one with beam models has its own form of some methods of ImagerContinuum.
DEFINED["continuum_mvc_wide_field"] = tuple(
    method
    for method in METHODS
    if method
    in (
        *DEFINED["continuum_mvc_single_field"],
        "auto_mask",
        "residual_imaging_dict",
        "model_update",
        "install_model",
    )
)

# The methods that the continuum imagers without beam models inherit from ImagerContinuum.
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
        ("continuum_mvc_wide_field", ImagerContinuumMvcWideField),
        ("continuum_mvc_mosaic", ImagerContinuumMvcMosaic),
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
        imager.uses_beam_models,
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
    inherited = tuple(m for m in METHODS if m not in DEFINED[name])
    if name == "continuum_mvc_mosaic":
        base = ImagerContinuumMvcWideField
    else:
        base = ImagerContinuum
        assert set(inherited) <= set(CONTINUUM_DEFINED)
    assert imager.uses_beam_models or inherited == CONTINUUM_DEFINED
    for method in inherited:
        assert getattr(imager, method) is getattr(base, method)


@pytest.mark.parametrize(
    "base, names",
    [
        (ImagerCube, ["cube_single_field", "cube_mosaic"]),
        (
            ImagerContinuum,
            [
                "continuum_single_field",
                "continuum_mvc_single_field",
                "continuum_mvc_wide_field",
                "continuum_mvc_mosaic",
            ],
        ),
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
    "mode, continuum_mode, beam_models, name",
    [
        (CUBE_SINGLE_FIELD, None, False, "cube_single_field"),
        (CUBE_SINGLE_FIELD, None, True, "cube_single_field"),
        (CUBE_MOSAIC, None, True, "cube_mosaic"),
        (CONTINUUM_SINGLE_FIELD, "mfs", False, "continuum_single_field"),
        (CONTINUUM_SINGLE_FIELD, "mvc", False, "continuum_mvc_single_field"),
        (CONTINUUM_SINGLE_FIELD, "mvc", True, "continuum_mvc_wide_field"),
        (CONTINUUM_MOSAIC, "mvc", True, "continuum_mvc_mosaic"),
        (CONTINUUM_SINGLE_FIELD, np.str_("mvc"), False, "continuum_mvc_single_field"),
        (CONTINUUM_SINGLE_FIELD, np.str_("mfs"), False, "continuum_single_field"),
    ],
    ids=[
        "cube",
        "cube_beams",
        "cube_mosaic",
        "mfs",
        "mvc",
        "mvc_beams",
        "mvc_mosaic",
        "numpy_str",
        "numpy_str_mfs",
    ],
)
def test_imager_name_finds_the_imager_of_the_mode(
    mode, continuum_mode, beam_models, name
):
    assert imager_name(mode, continuum_mode, beam_models) == name


@pytest.mark.parametrize(
    "continuum_mode, beam_models, message",
    [
        ("mosaic", False, "one of ('mfs', 'mvc'); received 'mosaic'."),
        ("mfs", True, "one of ('mvc',) with beam_models; received 'mfs'."),
    ],
)
def test_imager_name_refuses_a_continuum_mode_of_no_imager(
    continuum_mode, beam_models, message
):
    with pytest.raises(ValueError) as error:
        imager_name(CONTINUUM_SINGLE_FIELD, continuum_mode, beam_models)
    assert str(error.value) == f"continuum_mode must be {message}"


def test_the_continuum_schema_allows_the_continuum_modes_of_the_imagers():
    module = importlib.import_module(
        "astroviper.distributed_applications.imaging.image_continuum_single_field"
    )
    schema = json.loads(
        pathlib.Path(
            module._PARAM_CONFIG_DIR, "image_continuum_single_field.param.json"
        ).read_text()
    )
    modes = [
        imager.continuum_mode
        for imager in IMAGERS.values()
        if imager.imaging_kind == "continuum"
    ]
    # Three imagers have the mode "mvc", two of them with beam models.
    allowed = schema["image_continuum_single_field"]["continuum_mode"]["allowed"]
    assert allowed == list(dict.fromkeys(modes))
