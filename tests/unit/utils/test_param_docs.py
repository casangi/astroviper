"""The descriptions of parameters that functions share."""

import inspect
import re

import pytest

from astroviper.distributed_applications import imaging as applications
from astroviper.node_tasks import imaging as node_tasks
from astroviper.utils.param_docs import _load_registry, _parameter_texts


def test_the_texts_of_a_function_in_a_file(tmp_path):
    """The texts go into another docstring, so an escape sequence stays as it is written."""
    path = tmp_path / "make_something.py"
    path.write_text(
        r'''
def helper(size):
    """Another function.

    Parameters
    ----------
    size : int
        Not this one.
    """


def make_something(size, name: str = "a"):
    """Make something.

    Parameters
    ----------
    size : int
        Its size, in ``pixel``\\ s.
    name : str, optional
        One of

        - ``"a"``, and
        - ``"b"`` : both.

    Notes
    -----
    It is made.

    Returns
    -------
    None
    """
'''
    )
    assert _parameter_texts(path) == {
        "size": r"Its size, in ``pixel``\\ s.",
        "name": 'One of\n\n- ``"a"``, and\n- ``"b"`` : both.',
    }


@pytest.mark.parametrize(
    "layer, kind",
    [(applications, "cube"), (node_tasks, "cube"), (applications, "continuum")],
)
def test_a_mosaic_takes_the_texts_of_one_field(layer, kind):
    """All those that it has no text of its own for."""
    of_mosaic = getattr(layer, f"image_{kind}_mosaic")
    mosaic, one_field = (
        dict(
            re.findall(
                r"^(\w+) *:.*\n((?:(?: .*)?\n)+)",
                inspect.getdoc(function).split("Parameters\n----------\n")[1],
                flags=re.MULTILINE,
            )
        )
        for function in (of_mosaic, getattr(layer, f"image_{kind}_single_field"))
    )
    parameters = inspect.signature(of_mosaic).parameters
    assert set(parameters) <= set(mosaic)
    registry = _load_registry()
    of_one_field = [
        name for name in parameters if f"image_{kind}_mosaic.{name}" not in registry
    ]
    assert of_one_field
    for name in of_one_field:
        assert mosaic[name].strip() == one_field[name].strip(), name
