"""Continuum relative-error weighting uses the selected per-channel weights."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_SINGLE_FIELD,
    check_residual_update,
)
from astroviper.processing_functions.imaging.relative_error_weighting import (
    visibility_power_sums,
)


@pytest.mark.parametrize(
    "mode,weights",
    [
        (CUBE_SINGLE_FIELD, {"spectral_weighting": True}),
        (
            CONTINUUM_SINGLE_FIELD,
            {"weighting": "briggs_abs", "spectral_weighting": True},
        ),
        (CONTINUUM_SINGLE_FIELD, {"spectral_groups": {"a": "low"}}),
    ],
)
def test_invalid_spectral_settings(mode, weights):
    with pytest.raises(ValueError, match="spectral_|imaging-weight"):
        check_residual_update({"imaging_weights_params": weights}, mode=mode)


def test_global_power_uses_raw_weights_and_paired_flags():
    vis = np.array([[3j, 2], [2, 9], [1, 4]])
    raw = np.array([[2, 3], [1, 2], [1, 5]])
    flags = np.array([[False, False], [True, False], [False, False]])
    imaging = np.array([[1.0, 1.0], [50.0, 50.0], [0.25, 0.25]])
    assert visibility_power_sums(vis, raw, flags, imaging) == (4, 11, 111, 2.5)


@pytest.mark.parametrize(
    "value", ["relative_error", "relative_error_channel", 1, 0, None]
)
def test_spectral_weighting_requires_boolean(value):
    with pytest.raises(TypeError, match="spectral_weighting"):
        check_residual_update(
            {"imaging_weights_params": {"spectral_weighting": value}},
            mode=CONTINUUM_SINGLE_FIELD,
        )


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("method", ["natural", "briggs", "uniform"])
def test_channel_relative_error_supports_both_continuum_scopes(method, enabled):
    weights = {"weighting": method, "spectral_weighting": enabled}
    if method == "briggs":
        weights["robust"] = 0
    check_residual_update(
        {"imaging_weights_params": weights}, mode=CONTINUUM_SINGLE_FIELD
    )
    check_residual_update(
        {"imaging_weights_params": {**weights, "weighting_scope": "global"}},
        mode=CONTINUUM_SINGLE_FIELD,
    )
    with pytest.raises(ValueError, match="spectral_groups"):
        check_residual_update(
            {"imaging_weights_params": {**weights, "spectral_groups": {"a": "low"}}},
            mode=CONTINUUM_SINGLE_FIELD,
        )
    with pytest.raises(ValueError, match="imaging-weight"):
        check_residual_update(
            {"imaging_weights_params": weights}, mode=CUBE_SINGLE_FIELD
        )
