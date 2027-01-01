"""The sums over the image channels refuse an image that is not of theirs. Their values are
tested with the whole residual update."""

import pytest

from astroviper.processing_functions.imaging.residual_update.taylor_sky_sums import (
    add_taylor_sky_sums,
    make_taylor_sums,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging.normalization.test_taylor_normalization import (
    BAND,
    REFERENCE_FREQUENCY,
    _normalization,
    _sums,
)


@pytest.mark.parametrize(
    "frequency, planes, message",
    [
        (1.01 * BAND[1], (0, 1, 2, 3), "must have frequencies of the image channels"),
        (BAND[1], (0, 3), r"the Stokes parameters .* got \['I', 'V'\]"),
    ],
)
def test_an_image_that_does_not_belong_to_the_sums_is_refused(
    frequency, planes, message
):
    normalization = _normalization(_sums(planes=planes), REFERENCE_FREQUENCY, 2)
    img_xds = field.empty_image(field.CORRELATIONS["circular"], frequency=(frequency,))
    sums_xds = make_taylor_sums(img_xds, normalization)
    with pytest.raises(ValueError, match=message):
        add_taylor_sky_sums(sums_xds, img_xds, normalization)
    assert not any(values.any() for values in sums_xds.data_vars.values())
