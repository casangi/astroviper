"""The automatic mask of a continuum image that is made from all orthonormal Taylor terms."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.image_analysis.make_auto_mask import (
    make_auto_mask,
)
from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
    make_auto_mask_taylor_terms,
)
from tests.unit.processing_functions.image_analysis.test_make_auto_mask import (
    BEAM,
    PIXEL,
    N,
    gaussian,
    noise_plane,
)
from tests.unit.processing_functions.image_analysis.test_make_auto_mask import (
    image as cube,
)

I, Q, U, V = range(4)


def image(sources=(), n_terms=3, sidelobe=0.05, noise=1.0):
    """An image of noise with ``sources`` ``(taylor_term, polarization, place, peak)``."""
    terms = np.array(
        [[noise_plane(4 * t + p, noise) for p in range(4)] for t in range(n_terms)]
    )
    for term, polarization, place, peak in sources:
        terms[term, polarization] += gaussian(place, peak)
    group = {
        "sky": "SKY_RESIDUAL_ORTHONORMAL",
        "beam_fit_params_point_spread_function": "BEAM",
        "max_sidelobe_point_spread_function": "SIDELOBE",
        "primary_beam": "PRIMARY_BEAM",
    }
    return xr.Dataset(
        {
            group["sky"]: (
                ("time", "taylor_term", "polarization", "l", "m"),
                terms[None].astype(np.float32),
            ),
            "BEAM": (
                ("time", "psf_taylor_order", "polarization", "beam_param"),
                np.tile(BEAM, (1, 1, 4, 1)),
            ),
            "SIDELOBE": (
                ("time", "psf_taylor_order", "polarization"),
                np.full((1, 1, 4), sidelobe),
            ),
            "PRIMARY_BEAM": (
                ("time", "frequency", "polarization", "l", "m"),
                np.ones((1, 1, 4, N, N), dtype=np.float32),
            ),
        },
        coords={
            "polarization": ["I", "Q", "U", "V"],
            "l": np.arange(N) * PIXEL,
            "m": np.arange(N) * PIXEL,
        },
        attrs={"data_groups": {"residual": group}},
    )


def planes_of(img_xds):
    """The mask of each polarization plane, which is that of each Taylor term."""
    mask = img_xds.MASK.values
    assert mask.dtype == bool
    assert (mask == mask[:, :1]).all()
    return mask[0, 0]


def test_a_source_that_has_a_mean_of_zero_over_the_band():
    """The higher terms make the mask of Q, U and V. In I Taylor term zero does."""
    img_xds = image([(1, I, (20, 20), 50), (1, Q, (30, 40), 50), (2, U, (60, 70), -50)])
    state = make_auto_mask_taylor_terms(img_xds, {})
    mask = planes_of(img_xds)
    assert not mask[[I, V]].any()
    for plane, place in ((Q, (30, 40)), (U, (60, 70))):
        assert mask[plane][place]
        assert mask[plane].sum() < 500
    assert img_xds.attrs["data_groups"]["residual"]["mask"] == "MASK"
    assert state["mask"].shape == (1, 3, 4, N, N)
    np.testing.assert_array_equal(state["mask"].any(axis=1)[0], mask)
    np.testing.assert_array_equal(state["mask"][0, :, Q].any((-2, -1)), [0, 1, 0])


@pytest.mark.parametrize("term, peak", [(0, 100), (1, -100)])
def test_one_sidelobe_level_for_all_terms(term, peak):
    """A source of 100 or -100 has a sidelobe of 20 in the other term. This is the peak there,
    but it is below 3 times 0.1 of the source."""
    source, sidelobe = (30, 40), (70, 50)
    img_xds = image(
        [(term, Q, source, peak), (1 - term, Q, sidelobe, 20)], sidelobe=0.1
    )
    make_auto_mask_taylor_terms(img_xds, {"sidelobe_threshold": 3.0})
    assert planes_of(img_xds)[Q][source]
    assert not planes_of(img_xds)[Q][sidelobe]


def test_a_source_spread_over_the_terms():
    """The level refers to the largest term and not to the size of all: a source whose three
    terms are equal is below 3 times 0.2 of its own size."""
    place, params = (30, 40), {"sidelobe_threshold": 3.0}
    img_xds = image([(t, Q, place, 200) for t in range(3)], sidelobe=0.2)
    make_auto_mask_taylor_terms(img_xds, params)
    assert planes_of(img_xds)[Q][place]

    cube_xds = cube(img_xds.SKY_RESIDUAL_ORTHONORMAL.values, sidelobe=0.2)
    make_auto_mask(cube_xds, params, peak=np.full((1, 3, 4), 200 * np.sqrt(3)))
    assert not cube_xds.MASK.any()


def test_the_defaults_with_beam_models():
    """The strongest source always gets a mask, also where a sidelobe is 0.3. Q, U and V
    treat a negative source as a positive one, Stokes I takes none."""
    img_xds = image([(0, I, (20, 20), 200), (1, U, (60, 70), -200)], sidelobe=0.3)
    make_auto_mask_taylor_terms(img_xds, {"sidelobe_threshold": 3.0})
    assert not planes_of(img_xds).any()
    make_auto_mask_taylor_terms(img_xds, {})
    mask = planes_of(img_xds)
    assert mask[I][20, 20] and mask[U][60, 70]
    img_xds["SKY_RESIDUAL_ORTHONORMAL"] *= -1
    make_auto_mask_taylor_terms(img_xds, {})
    assert not planes_of(img_xds)[I][20, 20]
    np.testing.assert_array_equal(planes_of(img_xds)[[Q, U, V]], mask[[Q, U, V]])


@pytest.mark.parametrize("without_model", [False, True])
def test_a_plane_that_waits(without_model):
    """The sidelobes of I are in the first residual of V. They are gone in the next one, where
    a faint source is left."""
    sidelobe, source = (20, 70), (60, 30)
    state = make_auto_mask_taylor_terms(image([(1, V, sidelobe, 40)]), {})
    assert state["mask"][0, 1, V][sidelobe]
    given = state["mask"].copy()
    planes_without_model = np.zeros((1, 1, 4), dtype=bool)
    planes_without_model[..., V] = without_model
    img_xds = image([(0, V, source, 12)])
    make_auto_mask_taylor_terms(
        img_xds, {}, state, planes_without_model=planes_without_model
    )
    mask = planes_of(img_xds)[V]
    assert mask[source]
    assert mask[sidelobe] == (not without_model)
    np.testing.assert_array_equal(state["mask"], given)


def test_when_a_plane_stops():
    """With an empty mask in all terms, but not while it waits without a model."""
    img_xds = image([(2, Q, (30, 40), 50)])
    without_model = np.array([[[False, False, False, True]]])
    state = make_auto_mask_taylor_terms(img_xds, {}, planes_without_model=without_model)
    np.testing.assert_array_equal(state["planes_stopped"], [[[1, 0, 1, 0]]])
    # A plane that has stopped keeps its mask.
    img_xds = image([(0, U, (30, 40), 50), (0, V, (30, 40), 50)])
    given = state["planes_stopped"].copy()
    after = make_auto_mask_taylor_terms(img_xds, {}, state)
    np.testing.assert_array_equal(planes_of(img_xds).any((-2, -1)), [0, 1, 0, 1])
    np.testing.assert_array_equal(state["planes_stopped"], given)
    np.testing.assert_array_equal(after["planes_stopped"], [[[1, 0, 1, 0]]])


def test_pixels_without_the_highest_term():
    """Far from the pointing a term is left out and 0. That is not the noise of the term."""
    img_xds = image()
    img_xds.SKY_RESIDUAL_ORTHONORMAL.values[:, 2, :, :60] = 0
    make_auto_mask_taylor_terms(img_xds, {})
    assert not planes_of(img_xds).any()


def test_the_primary_beam_limits_the_mask_and_the_peak():
    """The limit is a value of the primary beam, whose best place is not in the image."""
    img_xds = image([(1, Q, (10, 40), 1000), (1, Q, (70, 40), 50)], sidelobe=0.1)
    img_xds.PRIMARY_BEAM.values[:] = 0.7
    img_xds.PRIMARY_BEAM.values[..., :30, :] = 0.04
    make_auto_mask_taylor_terms(img_xds, {}, primary_beam_limit=0.05)
    mask = planes_of(img_xds)[Q]
    assert mask[70, 40]
    assert not mask[:30].any()


def test_a_negative_bowl_does_not_hide_a_positive_source_in_i():
    """With the wide-field defaults only a positive I peak sets the sidelobe level."""
    source, bowl = (30, 40), (70, 50)
    img_xds = image([(0, 0, source, 30), (0, 0, bowl, -1000)], sidelobe=0.1)
    make_auto_mask_taylor_terms(img_xds, {})
    assert planes_of(img_xds)[0][source]
    assert not planes_of(img_xds)[0][bowl]
