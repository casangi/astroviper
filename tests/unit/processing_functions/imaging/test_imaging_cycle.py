"""``imaging_cycle`` runs the stages through the methods of its imager.

A recording imager registered for the test calls the cube imager's methods on
the 48 x 48 imaging cycle loop of ``test_max_cycles_auto``: one setup, then
every residual update followed by the record of the stop test, a model update
after each but the last, and the conclusion last. The cycle takes the imaging mode from the imager, so that the recording imager
declares another field layout. An imager of another imaging kind, or a name
that is not registered, is refused before any imaging.
"""

import pytest

from astroviper.processing_functions.imaging.imager_continuum_base import (
    ImagerContinuum,
)
from astroviper.processing_functions.imaging.imager_cube_base import ImagerCube
from astroviper.processing_functions.imaging.imager_cube_single_field import (
    ImagerCubeSingleField,
)
from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.imaging_cycle import imaging_cycle
from tests.unit.processing_functions.imaging.test_exact_psf_subtraction import (
    CONTROLS,
    _empty_image,
)
from tests.unit.processing_functions.imaging.test_max_cycles_auto import (
    IMAGE_PARAMS,
    _processing_set,
)

CALLS = []


class _RecordingImager(ImagerCube):
    name = "recording"
    field_layout = "mosaic"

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
        return ImagerCubeSingleField.model_update(*args, **kwargs)

    @staticmethod
    def imaging_conclude(*args, **kwargs):
        CALLS.append("imaging_conclude")
        return ImagerCubeSingleField.imaging_conclude(*args, **kwargs)


class _ContinuumImager(ImagerContinuum):
    name = "continuum_test"
    field_layout = "single_field"
    continuum_mode = "mfs"


@pytest.mark.parametrize("restore", [False, True])
def test_finalization_and_restore_have_separate_cycle_timings(monkeypatch, restore):
    import importlib

    from astroviper.processing_functions.imaging.imaging_conclude import finalize_image

    restoration = importlib.import_module(
        "astroviper.processing_functions.imaging.imaging_conclude.restore"
    )
    finalize_products = finalize_image.finalize_image_products
    restore_arrays = restoration.restore_image_arrays
    now = 0.0

    def finalize(*args, **kwargs):
        nonlocal now
        now += 2.0
        return finalize_products(*args, **kwargs)

    def convolve(*args, **kwargs):
        nonlocal now
        now += 5.0
        return restore_arrays(*args, **kwargs)

    monkeypatch.setattr(finalize_image, "perf_counter", lambda: now)
    monkeypatch.setattr(finalize_image, "finalize_image_products", finalize)
    monkeypatch.setattr(restoration, "restore_image_arrays", convolve)
    timing, _ = imaging_cycle(
        "cube_single_field",
        _processing_set(),
        _empty_image(IMAGE_PARAMS["image_size"][0]),
        IMAGE_PARAMS,
        {"weighting": "natural"},
        dict(CONTROLS),
        processing_set_data_group_name="base",
        primary_beam_params={"telescope": "alma"},
        restore=restore,
        restoration_output="primary_beam_corrected",
    )
    assert timing.T_correct_sky_by_primary_beam.item() == 2.0
    assert timing.T_restore.item() == (5.0 if restore else 0.0)


def test_the_stages_run_through_the_imager_in_order(monkeypatch):
    monkeypatch.setitem(IMAGERS, "recording", _RecordingImager)
    CALLS.clear()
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
    )
    n_cycles = int(timing_df["n_cycles"].iloc[0])
    assert n_cycles > 0
    assert CALLS == (
        ["imaging_setup"]
        + ["residual_update", "residual_imaging_dict", "model_update"] * n_cycles
        + ["residual_update", "residual_imaging_dict", "imaging_conclude"]
    )


@pytest.mark.parametrize("imager", ["continuum_test", "cube"])
def test_an_imager_of_another_mode_or_unknown_is_refused(monkeypatch, imager):
    monkeypatch.setitem(IMAGERS, "continuum_test", _ContinuumImager)
    with pytest.raises(ValueError) as error:
        imaging_cycle(imager, None, None, IMAGE_PARAMS, None, None)
    assert str(error.value) == "imager must be one of ('cube_single_field',)."


def test_unattainable_target_stops_cube_imaging_after_psf_fit(monkeypatch):
    monkeypatch.setitem(IMAGERS, "recording", _RecordingImager)
    CALLS.clear()
    image = _empty_image(IMAGE_PARAMS["image_size"][0])
    with pytest.raises(ValueError, match="cannot be achieved"):
        imaging_cycle(
            "recording",
            _processing_set(),
            image,
            IMAGE_PARAMS,
            {"weighting": "natural"},
            dict(CONTROLS),
            processing_set_data_group_name="base",
            restore=True,
            primary_beam_params={"telescope": "alma"},
            restoring_beam=[1e-9, 1e-9, 0.0],
        )
    assert CALLS == ["imaging_setup"]
    assert "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION" in image
    assert "restored" not in image.attrs["data_groups"]
