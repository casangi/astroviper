"""The interface class Imager declares no imager and implements nothing."""

import inspect

import pytest

from astroviper.processing_functions.imaging.imager_base import Imager


def test_imager_declares_no_imager():
    assert Imager.name is None
    assert Imager.imaging_kind is None
    assert Imager.field_layout is None
    assert Imager.continuum_mode is None
    assert Imager.image_formation is None
    assert Imager.static_variables == ()
    assert Imager.model_state_variables == ()
    assert Imager.approximate_hessian is None


@pytest.mark.parametrize(
    "method",
    [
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
    ],
)
def test_imager_methods_are_static_and_not_implemented(method):
    assert isinstance(Imager.__dict__[method], staticmethod)
    function = getattr(Imager, method)
    n_positional = sum(
        parameter.kind is parameter.POSITIONAL_OR_KEYWORD
        for parameter in inspect.signature(function).parameters.values()
    )
    with pytest.raises(NotImplementedError):
        function(*[None] * n_positional)
