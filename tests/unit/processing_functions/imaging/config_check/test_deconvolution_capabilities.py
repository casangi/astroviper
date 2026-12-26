"""Deconvolution boundaries delegate capability checks without rewriting names."""

import importlib
from unittest.mock import Mock

import pytest

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_SINGLE_FIELD,
    check_model_update,
)
from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
    check_deconvolver_capability,
)
from astroviper.processing_functions.imaging.model_update.deconvolvers.deconvolver_registry import (
    DECONVOLVERS,
)


@pytest.mark.parametrize("deconvolver", ["ASP", "HOGBOM"])
def test_cube_rejects_noncanonical_deconvolver_names(deconvolver):
    with pytest.raises(ValueError, match="Deconvolution algorithm"):
        check_model_update({"deconvolver": deconvolver}, mode=CUBE_SINGLE_FIELD)


@pytest.mark.parametrize(
    "name, deconvolver",
    [
        ("record_iteration_history", "ASP"),
        ("exact_psf_subtraction", "HOGBOM"),
        ("exact_psf_subtraction", "asp"),
    ],
)
def test_a_capability_is_refused_for_other_deconvolvers(name, deconvolver):
    with pytest.raises(ValueError, match="supported only"):
        check_deconvolver_capability(deconvolver, name, True)


@pytest.mark.parametrize("name", list(DECONVOLVERS))
def test_a_deconvolver_refuses_the_controls_of_the_others(name):
    own = set(DECONVOLVERS[name].own_controls)
    for other in DECONVOLVERS.values():
        for control in set(other.own_controls) - own:
            mode = (
                CUBE_SINGLE_FIELD
                if "cube" in DECONVOLVERS[name].imaging_kinds
                else CONTINUUM_SINGLE_FIELD
            )
            with pytest.raises(ValueError, match=f"does not use .*{control}"):
                check_model_update(
                    {"deconvolver": name, "cycle_control_params": {control: 0}},
                    mode=mode,
                )


@pytest.mark.parametrize("continuum_mode", ["mvc", "mfs"])
def test_two_levels_are_refused_where_a_model_update_has_one(continuum_mode):
    config = {
        "deconvolver": "hogbom",
        "continuum_mode": continuum_mode,
        "cycle_control_params": {"refinement_fraction": 0.1},
    }
    check_model_update(config, mode=CUBE_SINGLE_FIELD)
    with pytest.raises(ValueError, match="refinement_fraction=0.1 is not used by"):
        check_model_update(config, mode=CONTINUUM_SINGLE_FIELD)
    config["cycle_control_params"]["refinement_fraction"] = None
    check_model_update(config, mode=CONTINUUM_SINGLE_FIELD)


@pytest.mark.parametrize("deconvolver", ["ASP"])
def test_deconvolve_rejects_invalid_algorithm_before_accessing_image(deconvolver):
    module = importlib.import_module(
        "astroviper.processing_functions.imaging.model_update.deconvolve"
    )
    with pytest.raises(ValueError, match="Deconvolution algorithm"):
        module.deconvolve(None, deconvolver=deconvolver)


@pytest.mark.parametrize("checked", [False, True])
def test_deconvolve_skips_only_configuration_validation(monkeypatch, checked):
    module = importlib.import_module(
        "astroviper.processing_functions.imaging.model_update.deconvolve"
    )
    from astroviper.processing_functions.imaging import config_check

    check = Mock(wraps=config_check.check_model_update)
    monkeypatch.setattr(config_check, "check_model_update", check)
    # Stop at the first runtime data operation, before creating or changing a model.
    runtime = Mock(side_effect=RuntimeError("runtime reached"))
    monkeypatch.setattr(module, "create_data_groups_in_and_out", runtime)
    with pytest.raises(RuntimeError, match="runtime reached"):
        module.deconvolve(None, deconvolver="asp", input_checked=checked)
    assert check.call_count == (0 if checked else 1)
    runtime.assert_called_once()
