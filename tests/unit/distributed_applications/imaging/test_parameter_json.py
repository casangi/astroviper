"""The imaging distributed applications read their schemas from ``parameter_json/``.

toolviper's ``validate(config_dir=...)`` reads
``<config_dir>/<module name>.param.json``. Without that file it does not fail:
it logs a warning and searches the whole package, so a decorator pointed at the
wrong folder would still validate.
"""

import importlib
import inspect
import json
from pathlib import Path

import pytest

import astroviper.distributed_applications.imaging as imaging
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.visibility_prediction.data_effects import (
    DATA_EFFECTS,
)

IMAGING = Path(imaging.__file__).resolve().parent
PARAMETER_JSON = IMAGING / "parameter_json"
#: {module: the functions its schema describes (toolviper's keys)}.
SCHEMAS = {
    "find_continuum_ultra": ["find_continuum_ultra", "make_report"],
    "image_continuum_mosaic": ["image_continuum_mosaic"],
    "image_continuum_single_field": ["image_continuum_single_field", "make_report"],
    "image_cube_mosaic": ["image_cube_mosaic", "make_report"],
    "image_cube_single_field": [
        "compare_runs",
        "image_cube_single_field",
        "make_report",
    ],
    "image_cube_single_field_delphi": ["image_cube_single_field_delphi"],
    "point_spread_function_cube_single_field": [
        "point_spread_function_cube_single_field"
    ],
}


@pytest.fixture
def no_package_search(monkeypatch):
    """toolviper's search of the package for a schema, its fallback for a
    ``config_dir`` without the schema, fails the test."""
    import toolviper.utils.parameter

    monkeypatch.setattr(
        toolviper.utils.parameter,
        "config_search",
        lambda *args, **kwargs: pytest.fail("the schema is not in config_dir"),
    )


@pytest.mark.parametrize("module_name", SCHEMAS)
def test_the_validators_read_the_schemas_in_parameter_json(
    module_name, no_package_search
):
    from toolviper.utils.parameter import ParameterError

    module = importlib.import_module(f"{imaging.__name__}.{module_name}")
    assert Path(module._PARAM_CONFIG_DIR).resolve() == PARAMETER_JSON
    schema = json.loads((PARAMETER_JSON / f"{module_name}.param.json").read_text())
    assert sorted(schema) == SCHEMAS[module_name]
    # The application's decorator reads it there: None for every required
    # argument is refused.
    application = getattr(module, module_name)
    required = [
        name
        for name, parameter in inspect.signature(application).parameters.items()
        if parameter.default is inspect.Parameter.empty
    ]
    with pytest.raises(ParameterError):
        application(**dict.fromkeys(required))


def test_only_parameter_json_holds_imaging_schemas():
    assert sorted(path.name for path in PARAMETER_JSON.iterdir()) == sorted(
        f"{module_name}.param.json" for module_name in SCHEMAS
    )
    assert list(IMAGING.glob("*.param.json")) == []


def test_a_mosaic_has_the_parameters_of_one_field():
    """It differs in the gridders, and it needs the beams of the antennas."""
    of_mosaic, of_one = (
        inspect.signature(application).parameters
        for application in (imaging.image_cube_mosaic, imaging.image_cube_single_field)
    )
    assert {
        name for name in of_mosaic if of_mosaic[name].default != of_one[name].default
    } == {"gridder", "beam_models"}
    mosaic, one_field = (
        json.loads((PARAMETER_JSON / f"{name}.param.json").read_text())
        for name in ("image_cube_mosaic", "image_cube_single_field")
    )
    parameters = mosaic["image_cube_mosaic"]
    of_one_field = one_field["image_cube_single_field"]
    assert list(parameters) == list(of_one_field)
    assert {
        name for name, rule in parameters.items() if rule != of_one_field[name]
    } == {"gridder", "beam_models"}
    assert parameters["data_effects"]["allowed"] == list(DATA_EFFECTS)
    assert parameters["beam_models"]["required"]
    assert not parameters["beam_models"].get("nullable")
    gridders = {name for name, gridder in GRIDDERS.items() if gridder.applies_beam}
    assert set(parameters["gridder"]["allowed"]) == gridders
    assert mosaic["make_report"] == one_field["make_report"]


def test_a_continuum_mosaic_has_parameters_of_one_field():
    """Those that have a choice with the beams of the antennas. It differs in the gridders and
    the deconvolver, and it needs the beams."""
    names = ("image_continuum_mosaic", "image_continuum_single_field")
    of_mosaic, of_one = (
        inspect.signature(getattr(imaging, name)).parameters for name in names
    )
    assert list(of_mosaic) == [name for name in of_one if name in of_mosaic]
    assert {
        name for name in of_mosaic if of_mosaic[name].default != of_one[name].default
    } == {"gridder", "deconvolver", "beam_models"}
    parameters, of_one_field = (
        json.loads((PARAMETER_JSON / f"{name}.param.json").read_text())[name]
        for name in names
    )
    assert list(parameters) == [name for name in of_one_field if name in of_mosaic]
    assert {
        name for name, rule in parameters.items() if rule != of_one_field[name]
    } == {"gridder", "beam_models"}
    assert parameters["beam_models"] == {"required": True, "type": ["list"]}
    gridders = {name for name, gridder in GRIDDERS.items() if gridder.applies_beam}
    assert set(parameters["gridder"]["allowed"]) == gridders


@pytest.mark.parametrize(
    "module_name", [name for name, keys in SCHEMAS.items() if "make_report" in keys]
)
@pytest.mark.parametrize(
    "return_dict, options",
    [
        ({"deconvolution": {}}, {}),
        ({"report_arguments": {}}, {"report": "docx"}),
        ({"report_arguments": {}}, {"report": None}),
        ({"report_arguments": {}}, {"figure_formats": ["png", "svg"]}),
    ],
    ids=["no report_arguments", "unknown format", "no format", "unknown figure format"],
)
def test_make_report_refuses_what_it_cannot_make(
    module_name, return_dict, options, no_package_search
):
    from toolviper.utils.parameter import ParameterError

    module = importlib.import_module(f"{imaging.__name__}.{module_name}")
    with pytest.raises(ParameterError):  # the "make_report" block of the schema
        module.make_report(return_dict, **options)


@pytest.mark.parametrize(
    "return_dicts, names, options",
    [
        ([{"report_arguments": {}}, {"deconvolution": {}}], ["A", "B"], {}),
        ({"report_arguments": {}}, ["A", "B"], {}),
        ([{"report_arguments": {}}] * 2, ["A", 2], {}),
        ([{"report_arguments": {}}] * 2, ["A", "B"], {"report": None}),
    ],
    ids=["no report_arguments", "one dict", "a name that is no text", "no format"],
)
def test_compare_runs_refuses_what_it_cannot_make(
    return_dicts, names, options, no_package_search
):
    from toolviper.utils.parameter import ParameterError

    module = importlib.import_module(f"{imaging.__name__}.image_cube_single_field")
    with pytest.raises(ParameterError):  # the "compare_runs" block of the schema
        module.compare_runs(return_dicts, names, **options)
