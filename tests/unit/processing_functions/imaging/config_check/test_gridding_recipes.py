"""The shared checker and kernel builder agree on defaults and explicit overrides."""

from copy import deepcopy

import numpy as np
import pytest

from astroviper.processing_functions.imaging.config_check.gridding import (
    check_gridding_kernel,
    check_gridding_kernel_parameters,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
    CASA_GRIDDING_KERNEL_PARAMS,
    DEFAULT_GRIDDING_KERNEL_PARAMS,
    resolve_gridding_kernel_params,
)


@pytest.mark.parametrize(
    "recipe, expected",
    [
        (None, DEFAULT_GRIDDING_KERNEL_PARAMS),
        ({}, DEFAULT_GRIDDING_KERNEL_PARAMS),
        ({"type": "prolate_spheroidal_casa"}, CASA_GRIDDING_KERNEL_PARAMS),
        (
            {"type": "prolate_spheroidal_casa", "oversampling": np.int64(200)},
            {**CASA_GRIDDING_KERNEL_PARAMS, "oversampling": 200},
        ),
        (
            {"type": "prolate_spheroidal_casa", "interpolation": "linear"},
            {**CASA_GRIDDING_KERNEL_PARAMS, "interpolation": "linear"},
        ),
        (
            {"type": "exponential_semicircle"},
            {**DEFAULT_GRIDDING_KERNEL_PARAMS, "type": "exponential_semicircle"},
        ),
    ],
)
def test_recipe_defaults_and_overrides_preserve_caller_input(recipe, expected):
    before = deepcopy(recipe)
    check_gridding_kernel_parameters(recipe)
    resolved = resolve_gridding_kernel_params(recipe)
    assert resolved == expected
    assert recipe == before
    assert resolved is not recipe
    assert resolved is not expected
    if "support" in resolved:
        assert type(resolved["support"]) is int
        assert type(resolved["oversampling"]) is int


@pytest.mark.parametrize(
    "recipe",
    [
        {"type": "prolate_spheroidal_casa", "support": 9},
        {"type": "prolate_spheroidal_casa", "oversampling": 0},
        {"type": "prolate_spheroidal_casa", "interpolation": "cubic"},
        {"type": "dft", "support": 7},
        {"type": "dft", "oversampling": 100},
        {"type": "dft", "interpolation": "nearest"},
        {"type": "dft", "unknown": True},
        {"support": False},
        {"oversampling": False},
        {"type": "dft"},
    ],
)
def test_explicit_invalid_values_are_rejected_by_both_boundaries(recipe):
    for check in (check_gridding_kernel_parameters, resolve_gridding_kernel_params):
        with pytest.raises((TypeError, ValueError)):
            check(recipe)


@pytest.mark.parametrize("recipe", [False, [], ""])
def test_false_like_non_mappings_do_not_select_defaults(recipe):
    with pytest.raises(TypeError):
        check_gridding_kernel_parameters(recipe)
    with pytest.raises(ValueError):
        resolve_gridding_kernel_params(recipe)


@pytest.mark.parametrize(
    "gridder, recipe, expected",
    [
        ("aw_projection", None, {"mueller_selection": None, "n_w_layers": None}),
        (
            "aw_projection",
            {
                "support": 9,
                "mueller_selection": (15, 10, 5, 0),
                "n_w_layers": np.int64(3),
            },
            {"support": 9, "mueller_selection": [0, 5, 10, 15], "n_w_layers": 3},
        ),
        (
            "a_projection",
            {"mueller_selection": range(16)},
            {"mueller_selection": list(range(16))},
        ),
    ],
)
def test_the_table_of_the_beams_has_its_own_parameters(gridder, recipe, expected):
    before = deepcopy(recipe)
    check_gridding_kernel(gridder, recipe, fft_padding=1.2)
    resolved = GRIDDERS[gridder].resolve_gridding_kernel_params(recipe)
    assert resolved == {**DEFAULT_GRIDDING_KERNEL_PARAMS, **expected}
    assert recipe == before
    # A report can write them.
    assert {type(value) for value in resolved.values()} <= {
        str,
        int,
        list,
        type(None),
    }


@pytest.mark.parametrize(
    "gridder, recipe, message",
    [
        ("aw_projection", {"mueller_selection": [0, 1]}, r"which has no \[2\]"),
        ("aw_projection", {"mueller_selection": "all"}, "mueller_selection"),
        ("aw_projection", {"n_w_layers": 0}, "n_w_layers"),
        ("aw_projection", {"n_w_layers": 2.0}, "n_w_layers"),
        ("aw_projection", {"support": 8}, "support must be odd"),
        ("a_projection", {"n_w_layers": 2}, r"Unknown .*\['n_w_layers'\]"),
        ("w_projection", {"mueller_selection": range(16)}, "Unknown .*mueller_sel"),
    ],
)
def test_wrong_parameters_of_the_table_are_refused(gridder, recipe, message):
    with pytest.raises(ValueError, match=message):
        check_gridding_kernel(gridder, recipe, fft_padding=1.2)
    with pytest.raises(ValueError, match=message):
        GRIDDERS[gridder].resolve_gridding_kernel_params(recipe)
