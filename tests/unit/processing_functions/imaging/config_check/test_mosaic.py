"""Checks of an image of several pointings: what is refused, and what the record tells.

The beam of the gridder for a dish of 25 m ends at the first minimum of its Airy disk: 50.3
arcmin from the pointing at 1 GHz, and 16.8 arcmin at 3 GHz.
"""

import json

import numpy as np
import pytest
import toolviper.utils.logger as logger
import xarray as xr
from scipy.constants import speed_of_light

from astroviper.processing_functions.coordinates.observation_geometry import (
    drop_times_outside_image,
)
from astroviper.processing_functions.imaging.config_check import (
    CUBE_MOSAIC,
    CUBE_SINGLE_FIELD,
    check_config,
    check_model_update,
)
from astroviper.processing_functions.imaging.config_check.mosaic import (
    describe_phase_centers,
    find_times_that_reach_image,
)
from astroviper.processing_functions.imaging.config_check.wide_field import (
    check_wide_field_data,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
    imaging_setup_single_field,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging import mosaic_test_data as data
from tests.unit.processing_functions.imaging.gridders.gridder_pointing_images import (
    GridderPointingImages,
)

ARCMIN = np.pi / 180 / 60
AIRY = {"func": "airy", "dish_diameter": 25.0, "max_rad_1GHz": None}
CONFIG = {
    "beam_models": [AIRY],
    "gridder": "pointing_images",
    "image_params": {"polarization_coords": ["I", "Q", "U", "V"]},
    "imaging_weights_params": {"weighting": "natural"},
    "deconvolver": "hogbom",
    "cycle_control_params": {"max_iter": 10, "primary_beam_limit": 0.006},
}
TANGENT_POINT = (1.0, 0.2)
CELL = ARCMIN / 3


class GridderWithoutW(GridderPointingImages):
    """A gridder with a beam and without the ``w`` term."""

    name = "without_w"
    applies_w_term = False


@pytest.fixture(autouse=True)
def gridders_with_a_beam(monkeypatch):
    for gridder in (GridderPointingImages, GridderWithoutW):
        monkeypatch.setitem(GRIDDERS, gridder.name, gridder)


# ----------------------------------------------------------------------------
# parameters
# ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "changed, error, message",
    [
        ({"beam_models": None}, ValueError, "beam_models must be given for a mosaic"),
        *(
            ({"gridder": name}, ValueError, rf"one of \(.*'pointing_images'.*got gridder='{name}'")
            for name in ("anti_alias", "w_projection", "direct_fourier_transform")
        ),
        ({"field_name": "field_3"}, ValueError, "field_name must be None for a mosaic, got 'field_3'"),
        ({"primary_beam_params": {"telescope": "vla"}}, ValueError, "must be None with"),
        *(
            (
                {"imaging_weights_params": {"weighting": name, "robust": 0.5, "weighting_scope": "global"}},
                NotImplementedError,
                "'global' is not implemented for a mosaic",
            )
            for name in ("uniform", "briggs", "briggs_abs")
        ),
        ({"cycle_control_params": {"exact_psf_subtraction": True}}, ValueError, "exact_psf_subtraction"),
        # Without a beam in the gridder 0.005 is enough.
        ({"cycle_control_params": {"primary_beam_limit": 0.005}}, ValueError, "at least 0.006 .*sky_components"),
        ({"find_continuum_first_round": True}, NotImplementedError, "find_continuum_first_round"),
        *(
            ({"cycle_control_params": {"psf_region_size": size}}, error, "psf_region_size must")
            for size, error in ((0.0, ValueError), (3.2, ValueError), (np.nan, ValueError), ("7arcmin", TypeError))
        ),
        (
            {"image_params": {"cell_size": [-1e-4, 2e-4]}, "cycle_control_params": {"psf_region_size": 1.9e-4}},
            ValueError,
            "psf_region_size must be at least one pixel",
        ),
        # The regions are the default.
        ({"cycle_control_params": {"clean_box": (1, 5, 2, 9)}}, ValueError, "clean_box.*psf_region_size=None"),
        ({"cycle_control_params": {"record_iteration_history": True}}, ValueError, "record_iteration_history.*psf_region_size=None"),
        ({"find_continuum_first_round_params": {}}, NotImplementedError, "find_continuum_first_round"),
    ],
)  # fmt: skip
def test_what_a_mosaic_does_not_have_is_refused(changed, error, message):
    check_config(CONFIG, mode=CUBE_MOSAIC)
    with pytest.raises(error, match=message):
        check_config({**CONFIG, **changed}, mode=CUBE_MOSAIC)


def test_a_psf_with_the_overlap_of_the_beams_needs_a_gridder_that_applies_them():
    with pytest.raises(ValueError, match="psf_beam_overlap=True .*got 'w_projection'"):
        imaging_setup_single_field(
            {}, None, {}, {}, gridder="w_projection", psf_beam_overlap=True
        )


def test_what_works_with_and_without_the_psfs_of_the_regions():
    whole_image = {"clean_box": (-1, -1, -1, -1), "record_iteration_history": False}
    needs_one_psf = {"clean_box": (1, 5, 2, 9), "record_iteration_history": True}
    for controls in (
        {"psf_region_size": 1e-3, **whole_image},
        {"psf_region_size": None, **needs_one_psf},
    ):
        check_config({**CONFIG, "cycle_control_params": controls}, mode=CUBE_MOSAIC)

    # A model update alone has the PSFs, not their size, and can have any mode.
    for mode, more in (
        (CUBE_MOSAIC, {}),
        (CUBE_SINGLE_FIELD, {"exact_psf_subtraction": True}),
    ):
        controls = needs_one_psf | more
        check_model_update(
            {"deconvolver": "hogbom", "deconvolve_params": controls}, mode=mode
        )
        for name, value in controls.items():
            config = {"deconvolve_params": {name: value, "region_psf_xds": object()}}
            with pytest.raises(ValueError, match=f"{name}.*psf_region_size=None"):
                check_model_update({"deconvolver": "hogbom", **config}, mode=mode)

    for beam_models in (None, [AIRY]):
        one_field = {
            "cycle_control_params": {"psf_region_size": 1e-3},
            "beam_models": beam_models,
        }
        with pytest.raises(ValueError, match="psf_region_size = 0.001 rad is only for"):
            check_model_update(one_field, mode=CUBE_SINGLE_FIELD)


@pytest.mark.parametrize(
    "controls, n_warning",
    [
        ({"psf_sidelobe_factor": 0.8}, 1),
        ({"psf_sidelobe_factor": 0.8, "min_psf_fraction": 0.5}, 0),
        ({"psf_sidelobe_factor": 1.0}, 0),
        # Each region has the PSF of its sources.
        ({"psf_sidelobe_factor": 0.8, "psf_region_size": 1e-3}, 0),
    ],
)
def test_a_deep_model_update_with_one_psf_is_named(controls, n_warning, monkeypatch):
    """The largest side lobe is not known before the run."""
    messages = []
    monkeypatch.setattr(logger, "warning", lambda message: messages.append(message))
    controls = {
        **CONFIG["cycle_control_params"],
        "psf_region_size": None,
        "min_psf_fraction": 0.05,
        **controls,
    }
    check_config({**CONFIG, "cycle_control_params": controls}, mode=CUBE_MOSAIC)
    assert len(messages) == n_warning
    assert all("Take at least 1.5" in message for message in messages)


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def check(
    phase_center_arcmin,
    change=None,
    frequency=(3.0e9,),
    cell=CELL,
    primary_beam_limit=0.05,
    largest_w=None,
    **config,
):
    """The record of a mosaic with three integrations of each phase centre, whose place in
    the image is given, and its Measurement Set. Every antenna points at the phase centre
    before ``change`` changes the Measurement Set."""
    ms_xdt = data.make_mosaic(
        "circular",
        TANGENT_POINT,
        np.array(phase_center_arcmin) * ARCMIN,
        frequency=frequency,
        pointing_error=0.0,
    ).ms_xdt
    if change is not None:
        change(ms_xdt["observation_geometry_xds"])
    record = check_wide_field_data(
        {"ms_0": ms_xdt},
        data.make_image(TANGENT_POINT, 48, 64, cell, frequency),
        {
            "beam_models": [AIRY, AIRY],
            "gridder": "pointing_images",
            "deconvolver": "asp",
            "image_params": field.image_params(),
            "cycle_control_params": {
                "max_iter": 1000,
                "primary_beam_limit": primary_beam_limit,
                "polarization_threshold_fraction": 0.5,
            },
            **config,
        },
        largest_w=largest_w,
        mode=CUBE_MOSAIC,
    )
    return record, ms_xdt


def test_the_record_tells_the_tangent_point_and_the_pointings(monkeypatch):
    messages = []
    monkeypatch.setattr(logger, "info", lambda message, **_: messages.append(message))

    def change(geometry):
        # The last phase centre is behind the observer, where (l, m) are the same.
        behind = geometry.PHASE_CENTER_RA_DEC.values[3::4] * [1, -1] + [np.pi, 0]
        geometry.PHASE_CENTER_RA_DEC[3::4] = behind
        geometry.POINTING_RA_DEC[3::4] = behind[:, None]
        # One antenna alone looks at the image.
        geometry.POINTING_RA_DEC[2, 2] = np.array(TANGENT_POINT)

    # The edges of the image are at 8 arcmin along l and at 10.7 arcmin along m. At 3 GHz
    # the beam of the second phase centre does not reach it.
    places = [(0, 0), (0, 40), (60, 0), (0, 0)]
    record, _ = check(places, change, frequency=(1e9, 3e9))
    assert record["tangent_point_ra_dec"] == pytest.approx(TANGENT_POINT, abs=1e-15)
    assert record["tangent_point_frame"] == "icrs"
    assert record["n_phase_center"] == 3
    assert record["n_time_outside_image"] == 5
    assert json.loads(json.dumps(record)) == record
    (message,) = messages
    assert "5 of the 12 integrations" in message


def test_each_channel_has_its_own_integrations():
    """The edges of the image are at 8 arcmin along l and at 10.7 arcmin along m, and the
    beams end 50.3 and 16.8 arcmin from the pointings. A Measurement Set of its own has the
    data of the third channel."""
    places = np.array([(0, 0), (-24, 0), (25.5, 0), (20, 22), (0, 60), (0, 62)])
    ps_xdt = {}
    for name, frequency in {"low": (1e9, 3e9), "high": (3.1e9,)}.items():
        ps_xdt[name] = data.make_mosaic(
            "circular",
            TANGENT_POINT,
            places * ARCMIN,
            frequency=frequency,
            pointing_error=0.0,
        ).ms_xdt
    # Only the last antenna of the array looks at the image, and it has no baseline.
    low = ps_xdt["low"]
    low.dataset = low.dataset.isel(
        baseline_id=low.baseline_antenna2_name.values != "ea03"
    )
    low["observation_geometry_xds"].POINTING_RA_DEC[:, 3] = np.array(TANGENT_POINT)
    img_xds = data.make_image(TANGENT_POINT, 48, 64, CELL, (1e9, 3e9, 3.1e9))
    expected = {
        "low": [[1, 1, 0], [1, 1, 0], [1, 0, 0], [1, 1, 0], [1, 0, 0], [0, 0, 0]],
        "high": [[0, 0, i] for i in (1, 1, 0, 0, 0, 0)],
    }
    found = find_times_that_reach_image(ps_xdt, img_xds, [AIRY, AIRY], None)
    for name, reaches in found.items():
        np.testing.assert_array_equal(reaches, expected[name] * 3, err_msg=name)

    # A part of the data finds the same with the ends of the beams of all data. Alone it is
    # refused, because none of its beams reaches the third channel.
    beam_radius = found["high"].beam_radius
    np.testing.assert_allclose(beam_radius[:2] / ARCMIN, [50.3, 16.8], atol=0.05)
    part = {"high": ps_xdt["high"].isel(time=slice(2, 6))}
    of_part = find_times_that_reach_image(
        part, img_xds, [AIRY, AIRY], None, beam_radius=beam_radius.values
    )
    np.testing.assert_array_equal(of_part["high"], expected["high"][2:6])
    with pytest.raises(ValueError, match="arcmin from the edge of the image"):
        find_times_that_reach_image(part, img_xds, [AIRY, AIRY], None)

    # What was found with all integrations holds for those that are left.
    before = {name: ms_xdt.time.values for name, ms_xdt in ps_xdt.items()}
    assert drop_times_outside_image(ps_xdt, found) == 3 * (1 + 4)
    img_xds = img_xds.isel(frequency=[1])
    other_beams = [{**AIRY, "dish_diameter": 100.0}] * 2
    again = find_times_that_reach_image(
        {"low": ps_xdt["low"]}, img_xds, other_beams, None
    )
    of_time = found["low"].values[np.isin(before["low"], ps_xdt["low"].time), 1:2]
    np.testing.assert_array_equal(again["low"], of_time)
    larger = data.make_image(TANGENT_POINT, 50, 64, CELL, (3e9,))
    with pytest.raises(ValueError, match="called for another image.*'low'"):
        find_times_that_reach_image(ps_xdt, larger, [AIRY, AIRY], None)


def test_a_beam_must_reach_the_image_at_its_highest_frequency():
    record, _ = check([(0, 40)], frequency=(1e9,))
    assert record["n_time_outside_image"] == 0
    message = (
        r"at 3 GHz: it ends 16.8 arcmin .* 29.3 arcmin from the edge.*phase_direction"
    )
    with pytest.raises(ValueError, match=message):
        check([(0, 40)], frequency=(1e9, 3e9))


def test_a_known_source_is_seen_by_the_nearest_pointing(diagnostic_warnings):
    """The sources are 8 and 18 arcmin from one phase centre, 32 and 42 from the other."""
    sources = [
        {
            "kind": "point",
            "flux": 1.0,
            "ra_dec": data.to_ra_dec(
                data.direction_at(TANGENT_POINT, (0.0, arcmin * ARCMIN))
            ),
            "name": name,
        }
        for name, arcmin in (("near", 20), ("far", 30))
    ]
    places = [(0, -12), (0, 12)]
    with diagnostic_warnings() as messages:
        record, _ = check(places, sky_components=sources)
    assert not messages
    assert record["beam_models"][0]["largest_used_rad_1GHz"] == pytest.approx(
        3 * 42 * ARCMIN, rel=1e-3
    )
    ends = [{**AIRY, "max_rad_1GHz": 3 * 15 * ARCMIN}] * 2
    with diagnostic_warnings() as messages:
        record, _ = check(places, sky_components=sources, beam_models=ends)
    assert len(messages) == 2
    for message in messages:
        assert "before the sky_components 1 (far)" in message.message
    # Nothing uses a beam beyond its end.
    for model in record["beam_models"]:
        assert model["largest_used_rad_1GHz"] == pytest.approx(
            3 * 15 * ARCMIN, rel=1e-3
        )


# An Airy disk falls to half of its power at 0.5145 wavelengths / diameter.
HALF_POWER = 0.51450 * speed_of_light / 3e9  # rad, for a dish of 1 m


def test_the_w_term_is_that_about_the_phase_centres():
    """The image is 0.48 x 0.64 rad wide, and the outer phase centres 0.3 rad from its
    centre: ``w`` is 5 percent larger on the tangent plane."""
    options = {
        "beam_models": [{**AIRY, "dish_diameter": 1.0}] * 2,
        "cell": 0.01,
        "primary_beam_limit": 0.5,
    }
    places = np.array([(0.0, 0.0), (0.0, 0.3), (0.0, -0.3)]) / ARCMIN
    record, ms_xdt = check(places, **options)
    w = np.abs(ms_xdt.UVW.values[..., 2]).max(axis=1).reshape(3, 3).max(axis=0)
    turns = 3e9 / speed_of_light * (1.0 - np.sqrt(1.0 - HALF_POWER**2))
    expected = turns * max(w[0], *(w[1:] / np.sqrt(1.0 - 0.3**2)))
    assert record["largest_w_phase"] == pytest.approx(expected, rel=6e-3)
    # The antennas of an outer phase centre see the half power radius of the other one.
    assert [model["largest_used_rad_1GHz"] for model in record["beam_models"]] == (
        pytest.approx([3.0 * (0.6 + HALF_POWER)] * 2, rel=2e-3)
    )

    def phase_without_w(turns_of_w):
        largest_w = {"ms_0": turns_of_w / turns}
        record, _ = check(places, largest_w=largest_w, gridder="without_w", **options)
        return record["largest_w_phase"]

    assert phase_without_w(0.06) == pytest.approx(0.06, rel=6e-3)
    with pytest.raises(ValueError, match="0.17 turns .*gridder='aw_projection'"):
        phase_without_w(0.17)


def test_the_phase_centers_of_a_mosaic_that_scans():
    """The antennas move over the sky, and one of them looks elsewhere all the time."""
    places = np.array([(0.0, 0.0), (0.0, 40.0), (6.0, 0.0)]) * ARCMIN
    scan = np.array([(-3.0, 0.0), (1.0, 0.0), (4.0, 0.5)]) * ARCMIN  # of the 3 times
    ps_xdt, reaches_image = {}, {}
    # The set that comes first was observed last.
    for name, start in (("late", 100.0), ("early", 0.0)):
        ms_xdt = data.make_mosaic(
            "circular", TANGENT_POINT, places, pointing_error=0.0
        ).ms_xdt
        geometry = ms_xdt["observation_geometry_xds"]
        for i in range(9):
            center = geometry.PHASE_CENTER_RA_DEC.values[i]
            at = data.to_ra_dec([data.direction_at(center, scan[i // 3])])[0]
            geometry.POINTING_RA_DEC[i] = at
        geometry.POINTING_RA_DEC[:, 3] = [2.0, 1.0]
        ms_xdt.dataset = ms_xdt.dataset.assign_coords(
            time=("time", start + np.arange(9.0), {"units": "s"})
        )
        ps_xdt[name] = ms_xdt
        reaches_image[name] = xr.DataArray(
            np.ones((9, 2), bool),
            dims=("time", "image_frequency"),
            coords={"image_frequency": [1e9, 2e9]},
        )
    # The first time of the first phase centre and all times of the second one are outside.
    # The second channel does not use the third one, either.
    reaches_image["early"][[0, 1, 4, 7]] = False
    reaches_image["early"][[2, 5, 8], 1] = False
    centers = describe_phase_centers(ps_xdt, reaches_image)
    assert centers.measurement_set.values.tolist() == ["early"] * 2 + ["late"] * 3
    # The other set uses the phase centre that this one does not use.
    assert centers.n_phase_center_outside_image == 0
    assert centers.n_time_outside_image == 4
    of_early = describe_phase_centers({"early": ps_xdt["early"]}, reaches_image)
    assert of_early.n_phase_center_outside_image == 1
    np.testing.assert_array_equal(centers.FIRST_TIME, [0, 2, 100, 101, 102])
    np.testing.assert_array_equal(centers.LAST_TIME, [6, 8, 106, 107, 108])
    assert centers.FIRST_TIME.attrs["units"] == "s"
    np.testing.assert_array_equal(centers.frequency, [1e9, 2e9])
    np.testing.assert_array_equal(
        centers.N_TIME_USED.T, [[2, 3, 3, 3, 3], [2, 0, 3, 3, 3]]
    )
    np.testing.assert_array_equal(centers.N_TIME_OUTSIDE_IMAGE, [1, 0, 0, 0, 0])
    mean_of_scan = np.array([scan[1:].mean(axis=0)] + [scan.mean(axis=0)] * 4)
    for i, row in enumerate(np.concatenate([places[[0, 2]], places])):
        center = data.to_ra_dec([data.direction_at(TANGENT_POINT, row)])[0]
        np.testing.assert_allclose(centers.PHASE_CENTER_RA_DEC[i], center, atol=1e-15)
        np.testing.assert_allclose(
            centers.POINTING_RA_DEC[i],
            data.to_ra_dec([data.direction_at(center, mean_of_scan[i])])[0],
            atol=1e-14,
        )
