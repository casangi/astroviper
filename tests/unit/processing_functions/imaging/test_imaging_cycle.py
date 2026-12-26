"""``imaging_cycle`` runs the stages through the methods of its imager.

A recording imager registered for the test calls the cube imager's methods on
the 48 x 48 imaging cycle loop of ``test_max_cycles_auto``: one setup, then
every residual update followed by the record of the stop test, a model update
after each but the last, and the conclusion last. The cycle takes the imaging
mode from the imager: that of a mosaic is refused without ``beam_models``. An
imager of another imaging kind, or a name that is not registered, is refused
before any imaging. The limit of the planes that a model update cleans at once
goes from the functions of the cubes through the cycle to every model update.
"""

import importlib
import inspect

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging import utils
from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.processing_functions.imaging.imager_cube_base import ImagerCube
from astroviper.processing_functions.imaging.imager_cube_single_field import (
    ImagerCubeSingleField,
)
from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.imaging_cycle import (
    _planes_without_model,
    imaging_cycle,
)
from tests.unit.processing_functions.imaging import exact_small_field
from tests.unit.processing_functions.imaging.test_exact_psf_subtraction import (
    CONTROLS,
    _empty_image,
)
from tests.unit.processing_functions.imaging.test_max_cycles_auto import (
    IMAGE_PARAMS,
    _processing_set,
)

CALLS = []
PLANES_AT_ONCE = []


class _RecordingImager(ImagerCube):
    name = "recording"
    field_layout = "single_field"

    @staticmethod
    def imaging_setup(*args, **kwargs):
        CALLS.append("imaging_setup")
        return ImagerCubeSingleField.imaging_setup(*args, **kwargs)

    @staticmethod
    def residual_update(*args, **kwargs):
        CALLS.append("residual_update")
        return ImagerCubeSingleField.residual_update(*args, **kwargs)

    @staticmethod
    def residual_imaging_dict(*args, **kwargs):
        CALLS.append("residual_imaging_dict")
        return ImagerCubeSingleField.residual_imaging_dict(*args, **kwargs)

    @staticmethod
    def model_update(*args, **kwargs):
        CALLS.append("model_update")
        PLANES_AT_ONCE.append(kwargs["n_planes_at_once"])
        return ImagerCubeSingleField.model_update(*args, **kwargs)

    @staticmethod
    def imaging_conclude(*args, **kwargs):
        CALLS.append("imaging_conclude")
        return ImagerCubeSingleField.imaging_conclude(*args, **kwargs)


class _ContinuumImager(ImagerContinuum):
    name = "continuum_test"
    field_layout = "single_field"
    continuum_mode = "mfs"


def test_the_stages_run_through_the_imager_in_order(monkeypatch):
    monkeypatch.setitem(IMAGERS, "recording", _RecordingImager)
    CALLS.clear()
    PLANES_AT_ONCE.clear()
    timing_df, _ = imaging_cycle(
        "recording",
        _processing_set(),
        _empty_image(IMAGE_PARAMS["image_size"][0]),
        IMAGE_PARAMS,
        {"weighting": "natural"},
        dict(CONTROLS),
        processing_set_data_group_name="base",
        fft_backend="scipy",
        primary_beam_params={"telescope": "alma"},
        restore=True,
        n_planes_at_once=3,
    )
    n_cycles = int(timing_df["n_cycles"].iloc[0])
    assert n_cycles > 0
    assert CALLS == (
        ["imaging_setup"]
        + ["residual_update", "residual_imaging_dict", "model_update"] * n_cycles
        + ["residual_update", "residual_imaging_dict", "imaging_conclude"]
    )
    assert PLANES_AT_ONCE == [3] * n_cycles


@pytest.mark.parametrize("name", ["image_cube_single_field", "image_cube_mosaic"])
def test_the_functions_of_the_cubes_hand_on_the_limit_of_the_planes(monkeypatch, name):
    package = imaging_cycle.__module__.rpartition(".")[0]
    function = getattr(importlib.import_module(f"{package}.{name}"), name)
    monkeypatch.setattr(
        importlib.import_module(imaging_cycle.__module__),
        "imaging_cycle",
        lambda *args, **kwargs: kwargs["n_planes_at_once"],
    )
    required = [
        p.name
        for p in inspect.signature(function).parameters.values()
        if p.default is p.empty
    ]
    arguments = dict.fromkeys(required) | {"n_planes_at_once": 3}
    assert function(**arguments, input_checked=True) == 3


def test_the_automatic_number_of_cycles_gets_the_noise_of_the_flat_noise_image(
    monkeypatch,
):
    """With beam models the weights alone do not tell the noise of the image."""
    given = []

    def resolve(*args, normalization_xds, **kwargs):
        given.append(normalization_xds)

    monkeypatch.setattr(utils, "resolve_auto_max_cycles", resolve)
    exact_small_field.image(
        [exact_small_field.observe(n_time=2)], cycle_controls={"max_iter": 0}
    )
    (normalization_xds,) = given
    assert np.isfinite(normalization_xds.SENSITIVITY).all()


@pytest.mark.parametrize("imager", ["continuum_test", "cube"])
def test_an_imager_of_another_mode_or_unknown_is_refused(monkeypatch, imager):
    monkeypatch.setitem(IMAGERS, "continuum_test", _ContinuumImager)
    with pytest.raises(ValueError) as error:
        imaging_cycle(imager, None, None, IMAGE_PARAMS, None, None)
    assert str(error.value) == (
        "imager must be one of ('cube_single_field', 'cube_mosaic')."
    )


def test_the_checks_are_those_of_the_mode_of_the_imager():
    with pytest.raises(ValueError, match="beam_models must be given for a mosaic"):
        imaging_cycle("cube_mosaic", None, None, IMAGE_PARAMS, {}, dict(CONTROLS))


def test_a_plane_has_a_model_in_its_pixels_or_in_its_list():
    """Of the four planes the first one has flux on a pixel, the second one in the list, the
    third one is not in the list, and the fourth one has a listed source without flux."""
    model = np.zeros((1, 1, 4, 5, 6))
    model[0, 0, 0, 2, 3] = -0.1
    flux = np.full((1, 1, 4, 3), np.nan)
    flux[0, 0, [1, 3], 0] = 0.2, 0.0
    planes = ("time", "frequency", "polarization")
    img_xds = xr.Dataset(
        {
            "SKY_RESIDUAL": ((*planes, "l", "m"), np.ones(model.shape)),
            "SKY_MODEL": ((*planes, "l", "m"), model),
            "POINT_SOURCE_FLUX": ((*planes, "point_source"), flux),
        },
        attrs={
            "data_groups": {
                "residual": {"sky": "SKY_RESIDUAL"},
                "model": {"sky": "SKY_MODEL", "point_source_flux": "POINT_SOURCE_FLUX"},
            }
        },
    )
    assert _planes_without_model(img_xds, False).tolist() == [[[True] * 4]]
    assert _planes_without_model(img_xds, True).tolist() == [
        [[False, False, True, True]]
    ]
    del img_xds.attrs["data_groups"]["model"]["point_source_flux"]
    assert _planes_without_model(img_xds, True).tolist() == [
        [[False, True, True, True]]
    ]
