"""The base classes of the imagers declare no imager and implement only what
the continuum imagers share."""

import inspect

import pytest

from astroviper.processing_functions.imaging.imager_base import Imager
from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.processing_functions.imaging.imager_cube_base import ImagerCube


@pytest.mark.parametrize(
    "base, imaging_kind",
    [(Imager, None), (ImagerCube, "cube"), (ImagerContinuum, "continuum")],
)
def test_the_base_classes_declare_no_imager(base, imaging_kind):
    assert base.name is None
    assert base.imaging_kind == imaging_kind
    assert base.field_layout is None
    assert base.continuum_mode is None


def test_the_constants_of_the_continuum_family():
    assert ImagerContinuum.map_task_model is None
    assert ImagerContinuum.drops_frequency_variables is None
    assert ImagerContinuum.static_variables == ()
    assert ImagerContinuum.model_state_variables == ()
    assert ImagerContinuum.approximate_hessian is None
    assert ImagerContinuum.caches == ()


@pytest.mark.parametrize(
    "base, method",
    [
        (ImagerCube, "imaging_setup"),
        (ImagerCube, "residual_update"),
        (ImagerCube, "combine"),
        (ImagerCube, "auto_mask"),
        (ImagerCube, "residual_imaging_dict"),
        (ImagerCube, "model_update"),
        (ImagerCube, "imaging_conclude"),
        (ImagerContinuum, "imaging_setup"),
        (ImagerContinuum, "residual_update"),
        (ImagerContinuum, "prepare_combine"),
        (ImagerContinuum, "additive_variables"),
        (ImagerContinuum, "combine"),
        (ImagerContinuum, "static_products"),
        (ImagerContinuum, "fit_primary_beam_taylor"),
        (ImagerContinuum, "prepare_model_uv"),
        (ImagerContinuum, "imaging_conclude"),
    ],
)
def test_declared_methods_are_static_and_not_implemented(base, method):
    assert isinstance(base.__dict__[method], staticmethod)
    function = getattr(base, method)
    required = {
        name: None
        for name, parameter in inspect.signature(function).parameters.items()
        if parameter.default is parameter.empty
    }
    with pytest.raises(NotImplementedError):
        function(**required)
