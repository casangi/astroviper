"""What :func:`make_wide_field_products` needs of the data and of the image.

The values of its products are tested with the images that they lead to
(``tests/unit/processing_functions/imaging/test_image_cube_single_field.py``).
"""

import numpy as np
import pytest
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
    make_wide_field_products,
    resolve_imaging_beam_params,
)
from tests.unit.processing_functions.imaging import exact_small_field as field


def test_the_beam_goes_on_beyond_its_valid_radius_by_default():
    assert resolve_imaging_beam_params(None)["beyond_valid_radius"] == "extrapolate"
    given = {"beyond_valid_radius": "zero"}
    assert resolve_imaging_beam_params(given)["beyond_valid_radius"] == "zero"
    with pytest.raises(ValueError, match="beyond_the_valid_radius"):
        resolve_imaging_beam_params({"beyond_the_valid_radius": "zero"})


def _without_geometry(ms_xdt, img_xds):
    del ms_xdt["observation_geometry_xds"]


def _in_another_frame(ms_xdt, img_xds):
    ms_xdt["observation_geometry_xds"].attrs["frame"] = "fk5"


def _without_reference_direction(ms_xdt, img_xds):
    del img_xds.attrs["coordinate_system_info"]


@pytest.mark.parametrize(
    "change, error, message",
    [
        (_without_geometry, KeyError, "'ms_0'.*add_observation_geometry"),
        (_in_another_frame, ValueError, "'ms_0' must be in the frame.*'icrs', got 'fk5'"),
        (_without_reference_direction, ValueError, "image with a reference direction"),
    ],
)  # fmt: skip
def test_unusable_inputs_are_refused_before_the_image_changes(change, error, message):
    ms_xdt = field.observe(n_time=1, sources=field.SOURCES[:1])
    img_xds = make_empty_sky_image(
        phase_center=np.array(field.CENTER),
        image_size=[4, 6],
        cell_size=np.array([-field.CELL, field.CELL]),
        frequency_coords=np.array([field.FREQUENCY]),
        pol_coords=ms_xdt.polarization.values,
        time_coords=[0],
        direction_reference="icrs",
    )
    change(ms_xdt, img_xds)
    before = img_xds.copy(deep=True)
    with pytest.raises(error, match=message):
        make_wide_field_products(
            {"ms_0": ms_xdt},
            img_xds,
            [field.beam_dataset(model, "circular") for model in field.BEAM_MODELS],
            None,
            "base",
        )
    assert img_xds.identical(before)
