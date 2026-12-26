"""The warnings of a cube with beam models, from the record of its image planes. The record
is tested with images
(``tests/unit/processing_functions/imaging/test_image_cube_single_field.py``)."""

import numpy as np

from astroviper.processing_functions.imaging.utils.cycle_control import (
    IMAGING_MAX_CYCLES,
    IMAGING_THRESHOLD,
    IMAGING_ZERO_MASK,
    StopCode,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import Key
from astroviper.processing_functions.imaging.utils.wide_field_record import (
    wide_field_warnings,
)

FREQUENCY = 3.0e9 + 1e7 * np.arange(24)


def test_one_warning_of_each_kind_for_all_planes():
    record = {
        Key(0, pol, chan): {
            "stokes": "IQ"[pol],
            "peakres_nomask": [1e-3],
            "chi_squared": [1.0],
            "sensitivity": 1e-3,
            "clean_mask_pixels_left_out": 0,
        }
        for chan in range(12)
        for pol in range(2)
    }
    assert wide_field_warnings(record, 0.05, FREQUENCY) == []

    for key, fields in record.items():
        if key.chan in (3, 7, 8, 9):
            fields |= {"sensitivity": np.inf, "clean_mask_pixels_left_out": 99}
        if key.chan in (1, 11):
            fields["clean_mask_pixels_left_out"] = key.chan
    for chan, residual in ((2, 0.3), (5, -0.6)):
        record[Key(0, 1, chan)] |= {
            "uncleaned_residual": residual,
            "uncleaned_is_first_residual": True,
            "uncleaned_ra": 1.0,
            "uncleaned_dec": 0.2,
            "uncleaned_primary_beam": 0.0312,
        }
    empty, left_out, uncleaned = wide_field_warnings(record, 0.05, FREQUENCY)
    assert empty.startswith(
        "4 of 12 image channels have no valid sample and no image: 3 (3.03 GHz), "
        "7 to 9 (3.07 to 3.09 GHz). With"
    )
    assert left_out.startswith(
        "11 pixels of clean_mask are not cleaned in image channel 11, "
    )
    assert uncleaned.startswith("In 2 of 24 image planes ")
    assert "primary_beam_limit=0.05 there" in uncleaned
    assert (
        "The strongest one had -0.6 Jy/beam in the residual image before the first model "
        "update, in Stokes Q of image channel 5, near ra_dec=[1.00000000, 0.20000000] "
        "rad, where PRIMARY_BEAM is 0.031."
    ) in uncleaned


def test_a_long_list_of_channels_is_cut():
    record = {
        Key(0, 0, chan): {
            "peakres_nomask": [1e-3],
            "chi_squared": [1.0],
            "sensitivity": np.inf if chan % 2 else 1.0,
        }
        for chan in range(24)
    }
    (empty,) = wide_field_warnings(record, 0.05, FREQUENCY)
    assert ": 1 (3.01 GHz), 3 (3.03 GHz)" in empty
    assert ", 19 (3.19 GHz), and 2 more ranges. With" in empty


def test_the_channels_whose_fit_or_residual_got_worse():
    """Of channel 3, which got its sky model back, and of channel 7, whose residual and chi
    squared grew. Of none in which only the residual did, as in channel 6, or only a plane
    without emission."""
    peaks = {
        (3, 0): [1.0, 0.1, 0.05, 0.05],
        (3, 1): [0.1, 0.02, 0.01, 0.01],
        (6, 0): [1.0, 0.1, -0.02, -0.05],
        (6, 1): [0.1, 0.1, 0.01, 0.01],
        (7, 0): [1.0, 0.1, -0.02, -0.05],
        (7, 1): [0.1, 0.1, 0.01, 0.01],
        (8, 0): [1.0, 0.1, 0.05, 0.04],
        (8, 1): [1e-9, 1e-9, 1e-8, 1e-8],
    }
    record = {
        Key(0, pol, chan): {
            "sensitivity": 1e-3,
            "start_peakres_nomask": values[:-1],
            "peakres_nomask": [*values[1:-1], values[-1], values[-1]],
            "chi_squared": [9.0, 5.0, 3.0, 2.0 if chan == 6 else 4.0],
        }
        for (chan, pol), values in peaks.items()
    }
    for pol in range(2):
        record[Key(0, pol, 3)]["n_model_updates_kept"] = 12
    of_model, of_residual = wide_field_warnings(record, 0.05, FREQUENCY)
    assert "channel 3 after 12 model updates" in of_model
    assert "channel 7 with 0.05 Jy/beam, after 2 model updates it was 0.02" in (
        of_residual
    )
    for text in (of_model, of_residual):
        assert text.startswith("1 of 4 ")
    only_8 = {key: fields for key, fields in record.items() if key.chan == 8}
    assert wide_field_warnings(only_8, 0.05, FREQUENCY) == []


def test_windows_that_diverged_matter_only_above_the_threshold():
    """The number of them in each model update, and the stop code of the plane."""
    of_planes = {
        (0, 0): ([0, 0, 0], IMAGING_MAX_CYCLES),
        (0, 1): ([2, 1, 1], IMAGING_THRESHOLD),
        (4, 0): ([0, 1, 0], IMAGING_MAX_CYCLES),
        (7, 0): ([2, 0, 3], IMAGING_MAX_CYCLES),
        (7, 1): ([0, 4, 0], IMAGING_MAX_CYCLES),
        (9, 0): ([5, 5, 5], IMAGING_ZERO_MASK),
    }
    record = {
        Key(0, pol, chan): {
            "sensitivity": 1e-3,
            "peakres_nomask": [1e-3],
            "chi_squared": [1.0],
            "n_diverged_windows": n_diverged,
            "stop_code": StopCode(code, 0),
        }
        for (chan, pol), (n_diverged, code) in of_planes.items()
    }
    (message,) = wide_field_warnings(record, 0.05, FREQUENCY)
    assert (
        "above their threshold: 1 window in channel 4; 9 windows in channel 7, all"
        in (message)
    )
