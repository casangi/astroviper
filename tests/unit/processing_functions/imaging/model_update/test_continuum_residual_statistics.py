"""The statistics of a residual image whose Taylor terms are taken together."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.model_update.continuum_residual_statistics import (
    build_continuum_residual_imaging_dict,
)
from astroviper.processing_functions.imaging.utils.imaging_dict import Key


@pytest.mark.parametrize("with_regions", [False, True])
def test_the_size_of_all_terms(with_regions):
    """The peaks are those of the root of the sum of the squares, inside the mask and in the
    whole plane. The largest value of each term can be at another place. The sidelobe is that
    of the regions, if the image has some."""
    rng = np.random.default_rng(1)
    residual = rng.uniform(-0.1, 0.1, (1, 3, 2, 8, 9)).astype(np.float32)
    residual[0, :, 0, 2, 3] = [3.0, -4.0, 12.0]
    residual[0, 0, 0, 5, 6] = -5.0
    residual[0, :, 0, 7, 7] = 100.0  # outside of the mask
    mask = np.ones((1, 2, 8, 9), dtype=bool)
    mask[..., 7, 7] = False
    group = {
        "sky": "RESIDUAL",
        "mask": "MASK",
        "max_sidelobe_point_spread_function": "SIDELOBE",
        "chi_squared": "CHI_SQUARED",
        "n_valid": "N_VALID",
    }
    channels = ("time", "image_channel")
    img_xds = xr.Dataset(
        {
            "RESIDUAL": (("time", "taylor_term", "polarization", "l", "m"), residual),
            "MASK": (("time", "polarization", "l", "m"), mask),
            "SIDELOBE": (("time", "polarization"), [[0.1, 0.2]]),
            "CHI_SQUARED": (channels, [[5.0, 7.0, 6.0]]),
            "N_VALID": (channels, [[30.0, 0.0, 40.0]]),
        },
        attrs={"data_groups": {"residual": group}},
    )
    if with_regions:
        group["max_sidelobe_all_regions"] = "SIDELOBE_OF_REGIONS"
        img_xds["SIDELOBE_OF_REGIONS"] = 2.0 * img_xds.SIDELOBE
    before = img_xds.copy(deep=True)
    statistics = build_continuum_residual_imaging_dict(
        img_xds, "residual", {"gain": 0.1}, all_terms=True
    )
    size = np.sqrt((residual[0].astype(np.float64) ** 2).sum(axis=0))
    fields = statistics[Key(0, 0, 0)]
    assert fields["peakres"] == [pytest.approx(13.0)]
    assert fields["peakres_nomask"] == [pytest.approx(100.0 * np.sqrt(3.0))]
    np.testing.assert_allclose(fields["peakres_taylor_terms"][0], [5.0, 4.0, 12.0])
    assert fields["rms_in_mask"] == [
        pytest.approx(np.sqrt(np.mean(size[0][mask[0, 0]] ** 2)), rel=1e-6)
    ]
    fields = statistics[Key(0, 1, 0)]
    assert fields["peakres"] == [
        pytest.approx(size[1].max(where=mask[0, 1], initial=0))
    ]
    assert fields["max_psf_sidelobe"] == (0.4 if with_regions else 0.2)
    for fields in statistics.values():
        assert [list(values) for values in fields["chi_squared"]] == [[5.0, 7.0, 6.0]]
        assert [list(values) for values in fields["n_valid"]] == [[30.0, 0.0, 40.0]]
    xr.testing.assert_identical(img_xds, before)


@pytest.mark.parametrize("all_terms", [False, True])
def test_noise_in_the_same_primary_beam_at_two_image_sizes(all_terms):
    """Adding pixels beyond the beam must leave the noise of term zero alone."""
    noise = np.random.default_rng(4).normal(size=(7, 9))
    expected = np.sqrt(np.mean(noise[1:, :] ** 2))
    for margin in (1, 12):
        shape = (1, 1, 1, 7 + 2 * margin, 9 + 2 * margin)
        inside = np.s_[..., margin:-margin, margin:-margin]
        sky = np.full(shape, 30.0)
        sky[inside] = noise
        beam = np.full(shape, 0.49)
        beam[inside] = 0.5
        mask = np.zeros(shape, dtype=bool)
        mask[..., margin, margin:-margin] = True
        group = {
            "sky": "RESIDUAL",
            "mask": "MASK",
            "max_sidelobe_point_spread_function": "SIDELOBE",
            "primary_beam": "BEAM",
            "chi_squared": "CHI_SQUARED",
            "n_valid": "N_VALID",
        }
        image = xr.Dataset(
            {
                "RESIDUAL": (("time", "taylor_term", "polarization", "l", "m"), sky),
                "MASK": (("time", "polarization", "l", "m"), mask[:, 0]),
                "SIDELOBE": (("time", "polarization"), [[0.1]]),
                "CHI_SQUARED": (("time", "image_channel"), [[1.0]]),
                "N_VALID": (("time", "image_channel"), [[63.0]]),
                "BEAM": (
                    ("time", "frequency", "polarization", "l", "m"),
                    beam,
                    {"method": "weight_matrix"},
                ),
            },
            attrs={"data_groups": {"residual": group}},
        )
        record = build_continuum_residual_imaging_dict(
            image, "residual", {"primary_beam_limit": 0.5}, all_terms=all_terms
        )
        assert record[Key(0, 0, 0)]["rms_outside_mask"] == [pytest.approx(expected)]
