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

IMAGING = Path(imaging.__file__).resolve().parent
PARAMETER_JSON = IMAGING / "parameter_json"
#: {module: the functions its schema describes (toolviper's keys)}.
SCHEMAS = {
    "find_continuum_ultra": ["find_continuum_ultra", "make_report"],
    "image_continuum_single_field": ["image_continuum_single_field"],
    "image_cube_single_field": ["image_cube_single_field", "make_report"],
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


@pytest.mark.parametrize(
    "module_name", ["find_continuum_ultra", "image_cube_single_field"]
)
@pytest.mark.parametrize(
    "return_dict, report",
    [
        ({"deconvolution": {}}, "html"),
        ({"report_arguments": {}}, "docx"),
        ({"report_arguments": {}}, None),
    ],
    ids=["no report_arguments", "an unknown format", "no format"],
)
def test_make_report_refuses_what_it_cannot_make(
    module_name, return_dict, report, no_package_search
):
    from toolviper.utils.parameter import ParameterError

    module = importlib.import_module(f"{imaging.__name__}.{module_name}")
    with pytest.raises(ParameterError):  # the "make_report" block of the schema
        module.make_report(return_dict, report=report)
