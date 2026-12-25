"""The warnings of a cube with beam models, from the record of its image planes. The record
is tested with images
(``tests/unit/processing_functions/imaging/test_image_cube_single_field.py``)."""

import numpy as np

from astroviper.processing_functions.imaging.utils.imaging_dict import Key
from astroviper.processing_functions.imaging.utils.wide_field_record import (
    wide_field_warnings,
)


def test_one_warning_of_each_kind_for_all_planes():
    record = {
        Key(0, pol, chan): {
            "stokes": "IQ"[pol],
            "sensitivity": 1e-3,
            "clean_mask_pixels_left_out": 0,
        }
        for chan in range(12)
        for pol in range(2)
    }
    assert wide_field_warnings(record, 0.05) == []

    for key, fields in record.items():
        if key.chan in (3, 7, 8, 9):
            fields |= {"sensitivity": np.inf, "clean_mask_pixels_left_out": 99}
        if key.chan in (1, 11):
            fields["clean_mask_pixels_left_out"] = key.chan
    for chan, residual in ((2, 0.3), (5, -0.6)):
        record[Key(0, 1, chan)] |= {
            "uncleaned_residual": residual,
            "uncleaned_ra": 1.0,
            "uncleaned_dec": 0.2,
            "uncleaned_primary_beam": 0.0312,
        }
    empty, left_out, uncleaned = wide_field_warnings(record, 0.05)
    assert empty.startswith(
        "4 of 12 image channels have no valid sample and no image: 3, 7 to 9. With"
    )
    assert left_out.startswith(
        "11 pixels of clean_mask are not cleaned in image channel 11, "
    )
    assert uncleaned.startswith("In 2 of 24 image planes ")
    assert "primary_beam_limit=0.05 there" in uncleaned
    assert (
        "-0.6 Jy/beam in Stokes Q of image channel 5, near ra_dec=[1.00000000, "
        "0.20000000] rad, where PRIMARY_BEAM is 0.031."
    ) in uncleaned


def test_a_long_list_of_channels_is_cut():
    record = {
        Key(0, 0, chan): {"sensitivity": np.inf if chan % 2 else 1.0}
        for chan in range(24)
    }
    (empty,) = wide_field_warnings(record, 0.05)
    assert ": 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, and 2 more ranges. With" in empty
