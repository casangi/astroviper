"""Phase centre, pointing, zenith and receptors of an MSv4, from the inputs of the
simulator, from vectors and from astropy's horizontal frame."""

import gc
import weakref

import astropy.units as u
import numpy as np
import pytest
import xarray as xr
from astropy.coordinates import GCRS, AltAz, EarthLocation, SkyCoord, SpectralCoord
from astropy.time import Time
from xarray.core import indexing

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.coordinates import observation_geometry
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    aberration_scale,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    add_observation_geometry,
    array_motion,
    baseline_antennas,
    calculate_observation_geometry,
    calculate_pointing_motion,
    drop_times_outside_image,
    effective_integration_times,
    interval_width,
    phase_center_frame,
    pointing_samples_of_times,
    scale_uvw_by_aberration,
)
from astroviper.processing_functions.simulation.measurement_set_layout import (
    make_empty_visibility_xds,
    make_field_and_source_xds,
    make_frequency_coordinate,
    make_pointing_xds,
    make_time_coordinate,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    make_antenna_response,
)
from astroviper.processing_functions.visibility_prediction.point_source_visibilities import (
    add_point_source_visibilities,
)
from tests.unit.processing_functions.simulation.exact_interferometer import (
    carried,
    mueller_terms,
    north_and_east,
    unit_vector,
)
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)
from tests.unit.utils.io.test_measurement_set_v2_input import RecordingArray

N_TIME, N_ANTENNA, STEP = 5, 4, 0.9  # STEP in s
TIME = make_time_coordinate(
    {"time_start": "2026-03-01T14:00:00", "time_delta": STEP, "n_samples": N_TIME}
)
FIELD_NAME = np.array(["north", "east", "centre"])
FIELD_RA_DEC = np.array([[6.283, -0.31], [0.0007, -0.32], [6.2825, -0.33]])
FIELD_OF_TIME = np.array([1, 1, 2, 0, 1])
RECEPTOR_ANGLE = np.array([0.3, -1.2, 0.0, 2.0])  # of X; Y is 90 degrees further
POINTING = FIELD_RA_DEC[FIELD_OF_TIME][:, None] + np.random.default_rng(4).uniform(
    -2e-4, 2e-4, (N_TIME, N_ANTENNA, 2)
)

# The small rotation from ICRS to FK5, from the angles of the USNO Circular 179
XI, ETA, D_ALPHA = np.radians(np.array([9.1, -19.9, -22.9]) / 3600e3)
ICRS_TO_FK5 = np.array([[1, D_ALPHA, -XI], [-D_ALPHA, 1, -ETA], [XI, ETA, 1]])


def measurement_set(layout="vla.d", frame="fk5"):
    """The datasets of the simulator for 3 fields, 4 antennas and 2 baselines."""
    antenna_xds = read_telescope_layout(
        layout, antenna_selection=[5, 0, 9, 3], polarization_type=["X", "Y"]
    )
    antenna_xds["ANTENNA_RECEPTOR_ANGLE"][:] = RECEPTOR_ANGLE[:, None] + [0, np.pi / 2]
    frequency = {"freq_start": 3e9, "freq_delta": 1e6, "n_channels": 1}
    ms_xds = make_empty_visibility_xds(
        TIME,
        make_frequency_coordinate(frequency),
        ["XX", "YY"],
        antenna_xds,
        FIELD_NAME[FIELD_OF_TIME],
    )
    ms_xdt = xr.DataTree.from_dict(
        {
            "/": ms_xds.isel(baseline_id=[4, 1]),  # antennas 1 and 3, 0 and 2
            "antenna_xds": antenna_xds,
            "field_and_source_base_xds": make_field_and_source_xds(
                FIELD_NAME, FIELD_RA_DEC, frame
            ),
            "pointing_xds": make_pointing_xds(
                POINTING, TIME, antenna_xds.antenna_name.values, frame
            ),
        }
    )
    return ms_xdt.copy(deep=True)  # the tests change it


def set_pointing_table(ms_xdt, time, ra_dec, antenna_name=None):
    """Give the MSv4 a pointing table with times of its own (s after the data start), as
    XRADIO's converter makes it: with the labels of azimuth and altitude in every frame."""
    if antenna_name is None:
        antenna_name = ms_xdt["antenna_xds"].antenna_name.values
    time_pointing = {**TIME, "data": TIME["data"][0] + np.asarray(time)}
    pointing_xds = make_pointing_xds(ra_dec, time_pointing, antenna_name, "icrs")
    pointing_xds = pointing_xds.rename(time="time_pointing")
    ms_xdt["pointing_xds"] = xr.DataTree(
        pointing_xds.assign_coords(local_sky_dir_label=["az", "alt"])
    )


def test_the_inputs_of_the_simulator_come_back():
    ms_xdt = measurement_set(frame="icrs")
    geometry = calculate_observation_geometry(ms_xdt, "base", "icrs")
    in_fk5 = calculate_observation_geometry(ms_xdt, "base", "fk5")
    given = {
        "phase_center_ra_dec": FIELD_RA_DEC[FIELD_OF_TIME],
        "pointing_ra_dec": POINTING,
    }
    for name, ra_dec in given.items():
        np.testing.assert_array_equal(geometry[name], ra_dec)
        expected = unit_vector(ra_dec) @ ICRS_TO_FK5.T
        np.testing.assert_allclose(
            unit_vector(in_fk5[name]), expected, rtol=0, atol=1e-13
        )
    expected = geometry["zenith_direction"] @ ICRS_TO_FK5.T
    np.testing.assert_allclose(in_fk5["zenith_direction"], expected, rtol=0, atol=1e-13)
    np.testing.assert_array_equal(geometry["antenna_receptor_angle"], RECEPTOR_ANGLE)
    np.testing.assert_array_equal(geometry["antenna1"], [1, 0])
    np.testing.assert_array_equal(geometry["antenna2"], [3, 2])
    dtypes = {name: array.dtype for name, array in geometry.items()}
    assert dtypes.pop("antenna1") == dtypes.pop("antenna2") == np.int64
    assert set(dtypes.values()) == {np.dtype(np.float64)}


@pytest.mark.parametrize(
    "layout, site", [("vla.d", None), ("vla.d", "antenna"), ("alma.cycle8.3", None)]
)
def test_the_zenith_is_that_of_astropy(layout, site):
    """The mounts of the VLA are parallel to the vertical at its centre. This is up to
    300 m, 5e-5 rad, from the antennas. An equatorial mount has the vertical at the
    pole."""
    ms_xdt = measurement_set(layout)
    ms_xdt["antenna_xds"].coords["mount"] = (
        "antenna_name",
        ["ALT-AZ", "ALT-AZ", "EQUATORIAL", "ALT-AZ"],
    )
    zenith = calculate_observation_geometry(
        ms_xdt, "base", "fk5", parallactic_angle_site=site
    )["zenith_direction"]

    position = ms_xdt["antenna_xds"].ANTENNA_POSITION.values.copy()
    if (layout, site) == ("vla.d", None):
        position[:] = [-1601185.4, -5041977.5, 3554875.9]
    position[2] = [0.0, 0.0, 6356752.3]
    location = EarthLocation.from_geocentric(*(position.T * u.m))
    horizontal = AltAz(
        location=location[None],
        obstime=Time(TIME["data"], format="unix", scale="utc")[:, None],
    )
    altitude = np.full((N_TIME, N_ANTENNA), 90.0) * u.deg
    expected = SkyCoord(alt=altitude, az=0 * altitude, frame=horizontal)
    expected = expected.transform_to("fk5").cartesian.xyz.value
    np.testing.assert_allclose(zenith, np.moveaxis(expected, 0, -1), rtol=0, atol=1e-7)


def test_every_antenna_points_at_the_phase_center_without_a_table():
    ms_xdt = measurement_set()
    del ms_xdt["pointing_xds"]
    message = "no pointing table.*pointing='phase_center'.*'with_pointing': True"
    with pytest.raises(ValueError, match=message):
        calculate_observation_geometry(ms_xdt, "base", "fk5")
    geometry = calculate_observation_geometry(
        ms_xdt, "base", "icrs", pointing="phase_center"
    )
    np.testing.assert_array_equal(
        geometry["pointing_ra_dec"],
        np.repeat(geometry["phase_center_ra_dec"][:, None], N_ANTENNA, axis=1),
    )


def test_the_pointing_is_interpolated_between_the_samples_of_an_antenna():
    """Each antenna turns about an axis of its own with 1e-3 rad/s and passes the right
    ascension 0 at 2 s. The table has a sample every 0.3 s, a third of an integration.
    Along the chord between two samples that are an integration apart the direction is less
    than 1e-10 rad from that of the steady turn."""
    start = unit_vector(np.stack([np.zeros(4), [0.4, -0.9, 0.0, 1.2]], axis=-1))
    ahead = np.cross([0.0, 0.0, 1.0], start) + [[0, 0, 0.5]]
    ahead -= np.sum(ahead * start, axis=-1, keepdims=True) * start
    ahead /= np.linalg.norm(ahead, axis=-1, keepdims=True)

    def direction(time):
        angle = 1e-3 * (np.asarray(time)[:, None, None] - 2.0)
        return np.cos(angle) * start + np.sin(angle) * ahead

    # -0.2 to 4 s, and two times of the data, in any order
    table_time = np.append(np.arange(-2, 41, 3) / 10, [0.0, 2.7])[::-1]
    x, y, z = np.moveaxis(direction(table_time), -1, 0)
    table = np.stack([np.arctan2(y, x), np.arcsin(z)], axis=-1)  # -pi to pi
    # The samples of antenna 1 at 0.4 and 1.3 s are an integration apart.
    table[np.isin(table_time, [0.7, 1.0]), 1] = np.nan
    table[table_time == 2.7, 3, 1] = np.nan
    ms_xdt = measurement_set()
    names = ms_xdt["antenna_xds"].antenna_name.values
    set_pointing_table(ms_xdt, table_time, table[:, ::-1], names[::-1])

    # the times of the data are 0, 0.9, 1.8, 2.7 and 3.6 s
    ra_dec = calculate_observation_geometry(ms_xdt, "base", "icrs")["pointing_ra_dec"]
    expected = direction(STEP * np.arange(N_TIME))
    np.testing.assert_allclose(unit_vector(ra_dec), expected, rtol=0, atol=1e-9)
    # equal times: the values of the table
    np.testing.assert_array_equal(ra_dec[0], table[1])
    np.testing.assert_array_equal(ra_dec[3, [0, 2]], table[0, [0, 2]])


@pytest.mark.parametrize("layout", ["vla.d", "alma.cycle8.3"])
def test_a_pointing_table_in_azimuth_and_elevation(layout):
    """Its horizon is that of the array for the VLA and that of each antenna for ALMA,
    also for an equatorial mount."""
    ms_xdt = measurement_set(layout)
    ms_xdt["antenna_xds"].coords["mount"] = (
        "antenna_name",
        ["ALT-AZ", "ALT-AZ", "EQUATORIAL", "ALT-AZ"],
    )
    position = ms_xdt["antenna_xds"].ANTENNA_POSITION.values.copy()
    if layout == "vla.d":
        position[:] = [-1601185.365, -5041977.547, 3554875.87]
    horizontal = AltAz(
        location=EarthLocation.from_geocentric(*(position.T * u.m))[None],
        obstime=Time(TIME["data"], format="unix", scale="utc")[:, None],
    )
    table = SkyCoord(*np.moveaxis(POINTING, -1, 0), unit="rad", frame="icrs")
    table = table.transform_to(horizontal)
    set_pointing_table(
        ms_xdt,
        TIME["data"] - TIME["data"][0],
        np.stack([table.az.rad - 2 * np.pi, table.alt.rad], axis=-1),
    )
    ms_xdt["pointing_xds/POINTING_BEAM"].attrs["frame"] = "altaz"

    ra_dec = calculate_observation_geometry(ms_xdt, "base", "icrs")["pointing_ra_dec"]
    np.testing.assert_allclose(
        unit_vector(ra_dec), unit_vector(POINTING), rtol=0, atol=1e-9
    )


@pytest.mark.parametrize("frame", ["icrs", "fk5"])
def test_an_antenna_without_samples_has_no_direction(frame):
    """The data are at 0, 0.9, 1.8, 2.7 and 3.6 s. An antenna can be anywhere where its
    table has a gap longer than an integration."""
    ms_xdt = measurement_set()
    names = ms_xdt["antenna_xds"].antenna_name.values

    def directions(table_time, table, names=names):
        set_pointing_table(ms_xdt, table_time, table, names)
        return calculate_observation_geometry(ms_xdt, "base", frame)["pointing_ra_dec"]

    # One sample for each integration: none can be filled, also not at the ends.
    table = np.random.default_rng(5).uniform(0.1, 0.2, (N_TIME, N_ANTENNA, 2))
    has_sample = np.ones((N_TIME, N_ANTENNA), dtype=bool)
    has_sample[2, 0] = has_sample[0, 1] = has_sample[3:, 2] = False
    ra_dec = directions(
        STEP * np.arange(N_TIME), np.where(has_sample[..., None], table, np.nan)
    )
    expected = np.where(has_sample[..., None], table, np.nan)
    if frame == "icrs":
        np.testing.assert_array_equal(ra_dec, expected)
    else:
        np.testing.assert_array_equal(np.isnan(ra_dec), np.isnan(expected))

    # The table has a step of 0.5 s, and a sample holds for 0.3 s. From 0 to 2 s antenna 0
    # has none. A sample without a time or a declination is none: antenna 2 ends at 2.5 s.
    # Antenna 3 is not in the table.
    table_time = np.append(np.arange(-2, 9) / 2, np.nan)  # -1 to 4 s
    table = np.random.default_rng(6).uniform(0.1, 0.2, (12, 3, 2))
    table[3:6, 0] = np.nan
    table[8:, 2, 1] = np.nan
    ra_dec = directions(table_time, table, names[:3])
    has_direction = np.isfinite(ra_dec).all(axis=-1)
    assert np.isnan(ra_dec[~has_direction]).all()
    assert has_direction.T.tolist() == [
        [True, False, True, True, True],
        [True] * 5,
        [True, True, True, True, False],
        [False] * 5,
    ]
    if frame == "icrs":
        np.testing.assert_array_equal(ra_dec[2, 0], table[6, 0])  # that at 2 s
        np.testing.assert_array_equal(ra_dec[3, 2], table[7, 2])  # that at 2.5 s
        between = 0.8 * unit_vector(table[4, 1]) + 0.2 * unit_vector(table[3, 1])
        np.testing.assert_allclose(  # at 0.9 s, of the samples at 0.5 and 1 s
            unit_vector(ra_dec[1, 1]),
            between / np.linalg.norm(between),
            rtol=0,
            atol=1e-7,  # the times have a rounding of 2e-7 s
        )


@pytest.mark.parametrize("is_sorted", [True, False])
def test_a_pointing_table_in_blocks_and_a_part_of_it(is_sorted, monkeypatch):
    """The directions are the same numbers as with the whole table in one block. Samples of
    all antennas are missing, and two have the same time."""
    rng = np.random.default_rng(8)
    table_time = np.append(np.arange(-2, 15) * 0.3, 3.7)  # -0.6 to 4.2 s
    table_time[9] = table_time[8]
    table = rng.uniform(0.1, 0.2, (18, 3, 2))
    table[rng.random((18, 3)) < 0.4] = np.nan
    order = np.argsort(table_time) if is_sorted else rng.permutation(18)
    ms_xdt = measurement_set()
    names = ms_xdt["antenna_xds"].antenna_name.values
    set_pointing_table(ms_xdt, table_time[order], table[order], names[[3, 0, 2]])
    pointing_xds = ms_xdt["pointing_xds"].to_dataset(inherit=False)

    def geometry(pointing_xds, times=slice(None)):
        part = ms_xdt.isel(time=times)
        part["pointing_xds"] = xr.DataTree(pointing_xds)
        sample_step = add_observation_geometry({"ms": part}, "base", "fk5", 1)["ms"]
        return part["observation_geometry_xds"].POINTING_RA_DEC.values, sample_step

    expected, sample_step = geometry(pointing_xds)
    assert 0.2 < np.isnan(expected).mean() < 0.8
    assert sample_step == pytest.approx(0.3)

    # A lazy table is read in blocks of whole chunks, here of two samples.
    monkeypatch.setattr(observation_geometry, "_ANGLES_PER_BLOCK", 18)
    monkeypatch.setattr(observation_geometry, "_DIRECTIONS_PER_BLOCK", 5)
    reads = []
    beam = pointing_xds.POINTING_BEAM
    lazy_xds = pointing_xds.copy()
    lazy_xds["POINTING_BEAM"] = xr.Variable(
        beam.dims,
        indexing.LazilyIndexedArray(RecordingArray(beam.values, reads)),
        beam.attrs,
        {"preferred_chunks": {"time_pointing": 2}},
    )
    np.testing.assert_array_equal(geometry(lazy_xds)[0], expected)
    n_sample = [np.arange(18)[key[0]].size for key in reads]
    assert max(n_sample) == 2 and sum(n_sample) == 18

    # In another order of the integrations a time can be between those of an earlier part.
    for order, times, n_part, n_sample in (
        ([0, 1, 2, 3], [slice(0, 1), slice(3, 4)], 2, 13),
        ([0, 3, 2, 1], [slice(0, 2), slice(3, 4)], 1, 15),
    ):
        samples = pointing_samples_of_times(
            pointing_xds, ms_xdt.time[order], [[slice(0, 1)], times], sample_step
        )
        if not is_sorted:
            assert samples is None
            continue
        assert samples[0][0].start == samples[1][0].start and len(samples[1]) == n_part
        part_xds = pointing_xds.isel(time_pointing=np.r_[tuple(samples[1])])
        assert part_xds.sizes["time_pointing"] == n_sample
        part_xds.attrs["sample_step"] = sample_step
        places = np.array(order)[np.r_[tuple(times)]]
        np.testing.assert_array_equal(geometry(part_xds, places)[0], expected[places])


def test_an_antenna_without_a_baseline_needs_no_pointing():
    ms_xdt = measurement_set(frame="icrs")
    ms_xdt["pointing_xds/POINTING_BEAM"][:, [1, 3]] = np.nan
    ms_xdt.dataset = ms_xdt.dataset.isel(baseline_id=[1])  # antennas 0 and 2
    geometry = calculate_observation_geometry(ms_xdt, "base", "icrs")
    expected = POINTING.copy()
    expected[:, [1, 3]] = FIELD_RA_DEC[FIELD_OF_TIME][:, None]
    np.testing.assert_array_equal(geometry["pointing_ra_dec"], expected)


# Changes of the MSv4 after which its geometry is not known
def remove(path):
    dataset, _, name = path.rpartition("/")
    return lambda ms_xdt: ms_xdt[dataset or "/"].__delitem__(name)


def set_attribute(path, **attribute):
    return lambda ms_xdt: ms_xdt[path].attrs.update(attribute)


def set_second_element(path, value):
    return lambda ms_xdt: ms_xdt[path].__setitem__(1, value)


def one_antenna_twice(ms_xdt):
    ms_xdt["antenna_xds"].coords["antenna_name"] = ["W06", "W01", "W06", "W04"]


def ephemeris(ms_xdt):  # XRADIO: the phase centre at each time of the data
    field_xds = ms_xdt["field_and_source_base_xds"].to_dataset(inherit=False)
    field_xds = field_xds.isel(field_name=0, drop=True).expand_dims(time=ms_xdt.time)
    ms_xdt["field_and_source_base_xds"] = xr.DataTree(field_xds)


def polynomial(ms_xdt):
    pointing_xds = ms_xdt["pointing_xds"].to_dataset(inherit=False)
    ms_xdt["pointing_xds"] = xr.DataTree(pointing_xds.expand_dims(n_polynomial=2))


def other_labels(ms_xdt):
    ms_xdt["pointing_xds"].coords["local_sky_dir_label"] = ["l", "m"]


def pointing_times_in_tai(ms_xdt):
    set_pointing_table(ms_xdt, [-9.0, 9.0], np.full((2, N_ANTENNA, 2), 0.3))
    ms_xdt["pointing_xds/time_pointing"].attrs["scale"] = "tai"


PHASE_CENTER = "field_and_source_base_xds/FIELD_PHASE_CENTER_DIRECTION"
BEAM = "pointing_xds/POINTING_BEAM"


@pytest.mark.parametrize(
    "change, error, message",
    [
        (remove("antenna_xds"), KeyError, "antenna_xds.*load_sub_datasets=True"),
        (
            remove("field_and_source_base_xds"),
            KeyError,
            "field_and_source_base_xds.*load_sub_datasets=True",
        ),
        (remove("field_name"), KeyError, "field_name.*load_sub_datasets=True"),
        (remove(PHASE_CENTER), KeyError, "has no FIELD_PHASE_CENTER_DIRECTION"),
        (remove(BEAM), ValueError, "no POINTING_BEAM.*pointing='phase_center'"),
        (set_attribute("time", units="min"), ValueError, "time must be.*got.*'min'"),
        (set_attribute("time", scale="tai"), ValueError, "time must be.*got.*'tai'"),
        (set_attribute("time", format="mjd"), ValueError, "time must be.*got.*'mjd'"),
        (pointing_times_in_tai, ValueError, "time_pointing must be.*got.*'tai'"),
        # casacore's horizon at the geocentric vertical, up to 11 arcmin from altaz
        (set_attribute(BEAM, frame="AZEL"), ValueError, "POINTING_BEAM.*'AZEL'"),
        (set_attribute(BEAM, units="deg"), ValueError, "POINTING_BEAM.*'deg'"),
        (other_labels, ValueError, r"POINTING_BEAM.*\['l', 'm'\]"),
        (set_attribute(PHASE_CENTER, frame="fk4"), ValueError, "PHASE_CENTER.*'fk4'"),
        (set_second_element(PHASE_CENTER, np.nan), ValueError, r"finite.*\['east'\]"),
        (ephemeris, ValueError, "ephemeris.*'time', 'sky_dir_label'"),
        (polynomial, ValueError, "POINTING_BEAM.*n_polynomial"),
        (
            set_second_element("field_name", "south"),
            ValueError,
            r"field_name has \['south'\]",
        ),
        (
            set_second_element("baseline_antenna2_name", "X01"),
            ValueError,
            r"baseline_antenna2_name has \['X01'\]",
        ),
        (one_antenna_twice, ValueError, "antenna_name has a name more than once"),
        (
            set_second_element("antenna_xds/mount", "X-Y"),
            ValueError,
            r"ALT-AZ and EQUATORIAL only.*\['X-Y'\]",
        ),
        (
            set_second_element("antenna_xds/ANTENNA_POSITION", np.nan),
            ValueError,
            r"ANTENNA_POSITION is not finite.*\['W01'\]",
        ),
    ],
)
def test_data_without_a_known_geometry_are_refused(change, error, message):
    ms_xdt = measurement_set()
    change(ms_xdt)
    with pytest.raises(error, match=message):
        calculate_observation_geometry(ms_xdt, "base", "fk5")


@pytest.mark.parametrize(
    "choice, error, message",
    [
        ({"ms_data_group_in_name": "corrected"}, KeyError, "'corrected' does not name"),
        ({"direction_frame": "galactic"}, ValueError, "direction_frame.*'galactic'"),
        ({"pointing": "field"}, ValueError, "pointing must be.*'field'"),
        ({"parallactic_angle_site": "pad"}, ValueError, "parallactic_angle_site.*pad"),
    ],
)
def test_unknown_choices_are_refused(choice, error, message):
    arguments = {"ms_data_group_in_name": "base", "direction_frame": "fk5", **choice}
    with pytest.raises(error, match=message):
        calculate_observation_geometry(measurement_set(), **arguments)


def test_the_frame_of_the_phase_centers():
    ms_xdt = measurement_set(frame="icrs")
    assert phase_center_frame(ms_xdt, "base") == "icrs"
    ms_xdt["field_and_source_base_xds"].FIELD_PHASE_CENTER_DIRECTION.attrs["frame"] = (
        "galactic"
    )
    with pytest.raises(ValueError, match="frame icrs or fk5, got 'galactic'"):
        phase_center_frame(ms_xdt, "base")


# ----------------------------------------------------------------------------
# the geometry as a sub-dataset
# ----------------------------------------------------------------------------
BEAM_MODEL = {
    **{"W06": 1, "W01": 0, "E01": 2, "W04": 1},  # of the VLA
    **{"A011": 2, "A001": 2, "A023": 0, "A008": 1},  # of ALMA
}


def processing_set():
    """An observation of the VLA and one of ALMA."""
    return xr.DataTree.from_dict(
        {
            "vla": measurement_set("vla.d"),
            "alma": measurement_set("alma.cycle8.3"),
        }
    )


def keep_geometry(ps_xdt, **changed):
    settings = {
        "ms_data_group_in_name": "base",
        "direction_frame": "icrs",
        "n_beam_model": 3,
        "beam_model_map": BEAM_MODEL,
        **changed,
    }
    add_observation_geometry(ps_xdt, **settings)


def test_the_geometry_stays_with_the_data():
    """It is cut with the times and does not know the baselines. The pointing table
    leaves the memory."""
    ps_xdt = processing_set()
    geometry = {
        name: calculate_observation_geometry(ms_xdt, "base", "icrs")
        for name, ms_xdt in ps_xdt.items()
    }
    pointing_table = weakref.ref(ps_xdt["vla/pointing_xds/POINTING_BEAM"].values)
    gc.collect()  # the trees from which this one was made
    keep_geometry(ps_xdt)
    assert pointing_table() is None
    for name, site, beam_model in [
        ("vla", "array", [1, 0, 2, 1]),
        ("alma", "antenna", [2, 2, 0, 1]),
    ]:
        assert set(ps_xdt[name].children) == {
            "antenna_xds",
            "field_and_source_base_xds",
            "observation_geometry_xds",
        }
        part = ps_xdt[name].isel(time=slice(1, 4), baseline_id=[1])
        np.testing.assert_array_equal(baseline_antennas(part), [[0], [2]])
        xds = part["observation_geometry_xds"].dataset
        expected = {
            "PHASE_CENTER_RA_DEC": geometry[name]["phase_center_ra_dec"][1:4],
            "POINTING_RA_DEC": geometry[name]["pointing_ra_dec"][1:4],
            "ZENITH_DIRECTION": geometry[name]["zenith_direction"][1:4],
            "ANTENNA_RECEPTOR_ANGLE": RECEPTOR_ANGLE,
            "BEAM_MODEL_MAP": beam_model,
        }
        assert set(xds.data_vars) == set(expected)
        for variable, values in expected.items():
            np.testing.assert_array_equal(xds[variable], values, err_msg=variable)
        assert xds.POINTING_RA_DEC.dims == ("time", "antenna_name", "sky_dir_label")
        assert xds.ZENITH_DIRECTION.dims[1:] == ("antenna_name", "cartesian_pos_label")
        assert xds.attrs == {
            "frame": "icrs",
            "field_and_source": "field_and_source_base_xds",
            "pointing": "pointing_table",
            "parallactic_angle_site": site,
        }


@pytest.mark.parametrize(
    "changed, name",
    [
        ({"direction_frame": "fk5"}, "vla"),
        ({"pointing": "phase_center"}, "vla"),
        ({"parallactic_angle_site": "antenna"}, "vla"),
        ({"beam_model_map": {**BEAM_MODEL, "A001": 1}}, "alma"),
        ({"ms_data_group_in_name": "shifted"}, "vla"),
    ],
)
def test_a_geometry_with_other_settings_is_not_taken(changed, name):
    ps_xdt = processing_set()
    for ms_xdt in ps_xdt.values():
        field_xds = ms_xdt["field_and_source_base_xds"].dataset
        ms_xdt["field_and_source_shifted_xds"] = xr.DataTree(field_xds)
        ms_xdt.attrs["data_groups"]["shifted"] = {
            "field_and_source": "field_and_source_shifted_xds"
        }
    keep_geometry(ps_xdt)
    kept = [ms_xdt["observation_geometry_xds"] for ms_xdt in ps_xdt.values()]
    keep_geometry(ps_xdt)  # the same settings
    with pytest.raises(ValueError, match="with other settings") as error:
        keep_geometry(ps_xdt, **changed)
    assert repr(name) in error.value.__notes__[0]
    for ms_xdt, before in zip(ps_xdt.values(), kept, strict=True):
        assert ms_xdt["observation_geometry_xds"] is before


def test_numbers_of_beam_models_belong_to_one_order_of_the_antennas():
    numbers = [1, 0, 2, 1]
    ps_xdt = {name: measurement_set("vla.d") for name in ("first", "second")}
    keep_geometry(ps_xdt, beam_model_map=numbers)
    for ms_xdt in ps_xdt.values():
        found = ms_xdt["observation_geometry_xds"].BEAM_MODEL_MAP.values
        np.testing.assert_array_equal(found, numbers)

    other_order = measurement_set("vla.d")
    antenna_xds = other_order["antenna_xds"].dataset
    other_order["antenna_xds"] = xr.DataTree(
        antenna_xds.isel(antenna_name=[1, 0, 2, 3])
    )
    with pytest.raises(ValueError, match=r"must be a dict .* got \[1, 0, 2, 1\]"):
        keep_geometry({**ps_xdt, "third": other_order}, beam_model_map=numbers)
    assert "observation_geometry_xds" not in other_order.children


def test_a_refused_processing_set_is_not_changed():
    ps_xdt = processing_set()
    del ps_xdt["alma"]["pointing_xds"]
    children = {name: set(ms_xdt.children) for name, ms_xdt in ps_xdt.items()}
    with pytest.raises(ValueError, match="no pointing table") as error:
        keep_geometry(ps_xdt)
    assert "'alma'" in error.value.__notes__[0]
    with pytest.raises(ValueError, match=r"the antennas \['A011', 'A001'"):
        keep_geometry(ps_xdt, beam_model_map=dict(list(BEAM_MODEL.items())[:4]))
    assert {name: set(ms.children) for name, ms in ps_xdt.items()} == children
    # every antenna at the phase centre needs no table
    keep_geometry(ps_xdt, pointing="phase_center")
    for ms_xdt in ps_xdt.values():
        xds = ms_xdt["observation_geometry_xds"].dataset
        difference = xds.POINTING_RA_DEC - xds.PHASE_CENTER_RA_DEC
        assert "pointing_xds" not in ms_xdt.children and not difference.any()


# ----------------------------------------------------------------------------
# a mosaic for a small image
# ----------------------------------------------------------------------------
def test_times_whose_beams_do_not_reach_the_image_are_dropped():
    """The image has two channels, and the second one uses other times."""
    ps_xdt = processing_set()
    keep_geometry(ps_xdt, direction_frame="fk5")
    ps_xdt["other"] = ps_xdt["vla"].isel(time=[2, 3]).copy(deep=True)
    time = ps_xdt["vla"].time.values
    reaches_image = {
        name: xr.DataArray(
            np.array(reaches, dtype=bool),
            dims=("time", "image_frequency"),
            coords={"image_frequency": [1e9, 2e9]},
        )
        for name, reaches in (
            ("vla", [[1, 0], [1, 1], [0, 0], [0, 0], [0, 1]]),
            ("alma", [[1, 1]] * N_TIME),
            ("other", [[0, 0]] * 2),
        )
    }
    assert drop_times_outside_image(ps_xdt, reaches_image) == 2 + 2
    assert set(ps_xdt.children) == {"vla", "alma"}
    assert ps_xdt["alma"].sizes["time"] == N_TIME
    chosen = ps_xdt["vla"]["observation_geometry_xds"].REACHES_IMAGE
    np.testing.assert_array_equal(chosen, [[1, 0], [1, 1], [0, 1]])
    # The times of the first channel alone.
    of_channel = {"vla": ps_xdt["vla"].copy()}
    first = {"vla": chosen.sel(image_frequency=[1e9])}
    assert drop_times_outside_image(of_channel, first) == 1
    np.testing.assert_array_equal(of_channel["vla"].time, time[:2])

    # What is left still belongs together: visibilities against the exact interferometer.
    kept = [0, 1, 4]
    ms_xdt = ps_xdt["vla"]
    np.testing.assert_array_equal(ms_xdt.time, time[kept])
    geometry = ms_xdt["observation_geometry_xds"]
    models = [aperture_model(seed, (0.4, 1.5)) for seed in (1, 2, 3)]
    labels = ["XX", "XY", "YX", "YY"]
    antenna1, antenna2 = baseline_antennas(ms_xdt)
    uvw = np.random.default_rng(6).uniform(-90, 90, (N_TIME, 2, 3))
    flux = np.array([[0.7, 0.2j, -0.2j, 0.4]])
    source_ra_dec = FIELD_RA_DEC[1:2] + 3e-3
    visibility = np.zeros((3, 2, 1, 4), complex)
    add_point_source_visibilities(
        visibility,
        uvw[kept],
        antenna1,
        antenna2,
        [1.1e9],
        flux[:, None, None],
        source_ra_dec[None],
        make_antenna_response(
            labels,
            geometry.PHASE_CENTER_RA_DEC.values,
            geometry.POINTING_RA_DEC.values,
            geometry.ZENITH_DIRECTION.values,
            geometry.BEAM_MODEL_MAP.values,
            pack_beam_models([as_dataset(model, labels) for model in models], [1.1e9]),
            np.arange(16),
            geometry.ANTENNA_RECEPTOR_ANGLE.values,
        ),
    )
    geometry = calculate_observation_geometry(measurement_set(), "base", "fk5")
    expected = mueller_terms(
        uvw=uvw,
        antenna1=[1, 0],
        antenna2=[3, 2],
        frequency=[1.1e9],
        circular=False,
        flux=flux,
        source_ra_dec=source_ra_dec,
        phase_center_ra_dec=FIELD_RA_DEC[FIELD_OF_TIME],
        pointing_ra_dec=POINTING,
        zenith=geometry["zenith_direction"],
        receptor_angle=RECEPTOR_ANGLE,
        models=models,
        beam_model_map=[1, 0, 2, 1],
    ).sum(axis=-1)[kept]
    assert np.abs(expected).max() > 0.1
    np.testing.assert_allclose(visibility, expected, rtol=0, atol=1e-10)


# ----------------------------------------------------------------------------
# the scale of the baselines for an array that moves
# ----------------------------------------------------------------------------
DAY = 86400.0
VLA_POSITION = np.array([-1601185.4, -5041977.5, 3554875.9])
VLA = EarthLocation.from_geocentric(*VLA_POSITION, unit=u.m)


def measured_data(observer="TOPO"):
    """An MSv4 of the VLA with its geometry. Its times are from July to October, up to 100
    days apart, when the Sun is on the other side of the sky."""
    ms_xdt = measurement_set(frame="icrs")
    del ms_xdt["pointing_xds"]
    time = TIME["data"][0] + np.array([140.0, 140.25, 140.5, 190.0, 240.0]) * DAY
    ms_xds = ms_xdt.to_dataset()
    ms_xdt.dataset = ms_xds.assign_coords(time=ms_xds.time.copy(data=time))
    ms_xdt.frequency.attrs["observer"] = observer
    # Any directions, but the lengths are the distances between the antennas.
    uvw = np.random.default_rng(8).normal(size=(N_TIME, 2, 3))
    uvw /= np.linalg.norm(uvw, axis=-1, keepdims=True)
    position = ms_xdt["antenna_xds"].ANTENNA_POSITION.values
    uvw *= np.linalg.norm(
        np.subtract(*position[np.stack(baseline_antennas(ms_xdt))]), axis=-1
    )[:, None]
    uvw[1, 0] = np.nan
    ms_xdt["UVW"] = xr.DataArray(uvw, dims=("time", "baseline_id", "uvw_label"))
    ms_xdt.attrs["data_groups"]["base"]["uvw"] = "UVW"
    add_observation_geometry(
        {"vla": ms_xdt}, "base", "icrs", 3, np.zeros(N_ANTENNA, int), "phase_center"
    )
    return ms_xdt


def factors_of_uvw(ms_xdt):
    """``[n_time, 3]`` what :func:`scale_uvw_by_aberration` does to the baselines."""
    before = ms_xdt.UVW.values
    scale_uvw_by_aberration({"vla": ms_xdt}, "base")
    factors = ms_xdt.UVW.values / before
    assert np.nanmax(np.ptp(factors, axis=1)) < 1e-15  # the same for all baselines
    return factors[:, 1]


def test_the_baselines_get_the_scale_of_the_apparent_sky_of_astropy():
    """The offsets of two sources opposite each other, along the axes that are carried to the
    apparent phase centre: the terms of second order cancel in their difference. Astropy also
    has the bending of the light by the Sun, up to 2e-8 of an offset here."""
    ms_xdt = measured_data()
    offset = 4e-3
    expected = np.zeros((N_TIME, 3))
    for t, time in enumerate(Time(ms_xdt.time.values, format="unix", scale="utc")):
        position, velocity = VLA.get_gcrs_posvel(time)
        frame = GCRS(obstime=time, obsgeoloc=position, obsgeovel=velocity)
        center = unit_vector(FIELD_RA_DEC[FIELD_OF_TIME[t]])
        along = np.sqrt(1.0 - offset**2)
        axes = north_and_east(center)[::-1]
        directions = [center]
        for axis in axes:
            directions += [along * center + sign * offset * axis for sign in (1, -1)]
        at_rest = SkyCoord(*np.transpose(directions), representation_type="cartesian")
        seen = at_rest.transform_to(frame).cartesian.xyz.value.T
        axes = [carried(axis, center, seen[0]) for axis in axes]
        expected[t, 0] = (seen[1] - seen[2]) @ axes[0] / (2.0 * offset)
        expected[t, 1] = (seen[3] - seen[4]) @ axes[1] / (2.0 * offset)
        toward = np.sum((seen[1:] - seen[0]) ** 2, axis=1) / 2.0  # 1 - n
        expected[t, 2] = np.mean(toward) / (1.0 - along)
    factors = factors_of_uvw(ms_xdt)
    assert np.ptp(factors[:, 0]) > 1e-4  # of the epochs
    assert np.ptp(factors[:2, 0]) > 3e-7  # of six hours, for the same field
    np.testing.assert_allclose(factors, expected, rtol=0, atol=3e-8)


@pytest.mark.filterwarnings("ignore:No velocity defined on frame")
@pytest.mark.parametrize("observer, frame", [("BARY", "icrs"), ("lsrk", "lsrk"), ("lsrd", "lsrd")])  # fmt: skip
def test_converted_frequencies_have_a_part_of_the_scale(observer, frame):
    """The number of wavelengths of a baseline is that with the frequencies of the array.
    Astropy converts them with the velocities along the line of sight: 5e-9 are missing."""
    ms_xdt = measured_data()
    factors = factors_of_uvw(ms_xdt)
    center = SkyCoord(
        *FIELD_RA_DEC[FIELD_OF_TIME].T * u.rad,
        distance=np.ones(N_TIME) * u.Mpc,
        radial_velocity=np.zeros(N_TIME) * u.km / u.s,
    )
    times = Time(ms_xdt.time.values, format="unix", scale="utc")
    ratio = [
        SpectralCoord(1.0 * u.GHz, observer=VLA.get_itrs(time), target=source)
        .with_observer_stationary_relative_to(frame)
        .to_value(u.GHz)
        for time, source in zip(times, center, strict=True)
    ]
    of_observer = measured_data(observer)
    converted = factors_of_uvw(of_observer)
    assert np.ptp(ratio) > 1e-4
    np.testing.assert_allclose(
        converted * np.array(ratio)[:, None], factors, rtol=0, atol=1e-8
    )
    # The frequency that the array measures, over that of the data.
    for data, expected in (
        (ms_xdt, np.ones(N_TIME)),
        (of_observer, 1.0 / np.array(ratio)),
    ):
        factor = data["observation_geometry_xds"].FREQUENCY_FACTOR
        assert factor.dims == ("time",)
        np.testing.assert_allclose(factor, expected, rtol=0, atol=1e-8)


def test_the_baselines_are_scaled_once_and_in_a_new_array():
    ms_xdt = measured_data()
    ms_xdt.UVW.attrs["frame"] = "icrs"
    stored = ms_xdt.UVW.values
    kept = stored.copy()
    ps_xdt = {"vla": ms_xdt}
    scale_uvw_by_aberration(ps_xdt, "base")
    np.testing.assert_array_equal(stored, kept)
    scaled = ms_xdt.UVW
    assert scaled.attrs["frame"] == "icrs" and scaled.dtype == np.float64
    np.testing.assert_array_equal(np.isnan(scaled), np.isnan(kept))
    velocity = ms_xdt["observation_geometry_xds"].ARRAY_VELOCITY
    assert velocity.dims == ("time", "cartesian_pos_label")
    scale_uvw_by_aberration(ps_xdt, "base")
    assert ms_xdt.UVW.values is scaled.values
    # The scale stays with the times that are left.
    drop_times_outside_image(
        ps_xdt,
        {
            "vla": xr.DataArray(
                np.arange(N_TIME)[:, None] > 2,
                dims=("time", "image_frequency"),
                coords={"image_frequency": [1e9]},
            )
        },
    )
    left = ps_xdt["vla"]["observation_geometry_xds"].ARRAY_VELOCITY
    np.testing.assert_array_equal(left, velocity[3:])


def without_geometry(ms_xdt):
    del ms_xdt["observation_geometry_xds"]


def without_observer(ms_xdt):
    del ms_xdt.frequency.attrs["observer"]


def of_another_observer(ms_xdt):
    ms_xdt.frequency.attrs["observer"] = "CMB"


def times_in_tai(ms_xdt):
    ms_xdt.time.attrs["scale"] = "tai"


@pytest.mark.parametrize(
    "change, error, message",
    [
        (without_geometry, KeyError, "call add_observation_geometry first"),
        (without_observer, ValueError, "observer of frequency must be .*got None"),
        (of_another_observer, ValueError, "'TOPO', 'BARY', 'lsrk', 'lsrd'.*got 'CMB'"),
        (times_in_tai, ValueError, "time"),
    ],
)
def test_no_baselines_are_scaled_if_a_velocity_is_unknown(change, error, message):
    good, bad = measured_data(), measured_data()
    stored = good.UVW.values
    change(bad)
    with pytest.raises(error, match=message) as caught:
        scale_uvw_by_aberration({"good": good, "bad": bad}, "base")
    assert caught.value.__notes__ == ["This is about the Measurement Set 'bad'."]
    assert good.UVW.values is stored
    assert "ARRAY_VELOCITY" not in good["observation_geometry_xds"]


def scaled_already(ms_xdt, part):
    """The baselines of ``ms_xdt`` with a ``part`` of the scale that another program would
    give to all of their axes."""
    geometry = ms_xdt["observation_geometry_xds"]
    phase_center = geometry.PHASE_CENTER_RA_DEC.values
    velocity, _ = array_motion(
        ms_xdt.time.values,
        ms_xdt["antenna_xds"].ANTENNA_POSITION.values[0],
        phase_center,
        "TOPO",
    )
    scale = 1.0 + part * (aberration_scale(velocity, phase_center) - 1.0)
    ms_xdt["UVW"] = ms_xdt.UVW * xr.DataArray(scale, dims="time")


def test_baselines_that_have_the_scale_are_refused():
    """Those that are nearer to it than to the distances between the antennas."""
    not_scaled, good, bad = measured_data(), measured_data(), measured_data()
    scaled_already(not_scaled, 0.45)
    scale_uvw_by_aberration({"not scaled": not_scaled}, "base")
    scaled_already(bad, 0.55)
    stored = good.UVW.values
    with pytest.raises(
        ValueError, match="have the scale of the aberration already"
    ) as caught:
        scale_uvw_by_aberration({"good": good, "bad": bad}, "base")
    assert caught.value.__notes__ == ["This is about the Measurement Set 'bad'."]
    assert good.UVW.values is stored
    # Without the distances between the antennas, or with wrong ones, nothing can be told.
    position = bad["antenna_xds"].ANTENNA_POSITION
    for factor in (0.0, 1.001):
        ms_xdt = bad.copy(deep=True)
        moved = VLA_POSITION + factor * (position - VLA_POSITION)
        ms_xdt["antenna_xds"]["ANTENNA_POSITION"] = moved
        scale_uvw_by_aberration({"bad": ms_xdt}, "base")


# ----------------------------------------------------------------------------
# channels and integrations with a width, and antennas that move
# ----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "attrs, width",
    [
        ({"channel_width": {"attrs": {"units": "Hz"}, "data": -2e6, "dims": []}}, 2e6),
        ({"channel_width": {"data": [1e6, 2e6]}}, 2e6),
        ({"channel_width": {"data": np.nan}}, 0.0),
        ({"channel_width": None}, 0.0),
        ({}, 0.0),
    ],
)
def test_width_of_a_channel(attrs, width):
    frequency = xr.DataArray([3e9], dims="frequency", attrs=attrs)
    assert interval_width(frequency, "channel_width") == width


@pytest.mark.parametrize("each_channel", [False, True])
def test_the_length_of_an_integration_is_that_of_its_samples(each_channel):
    """Of those that are not flagged. Without one, the attribute tells it."""
    ms_xdt = measured_data()
    ms_xdt.time.attrs["integration_time"] = {"data": 6.0}
    np.testing.assert_array_equal(
        effective_integration_times(ms_xdt, "base"), np.full(N_TIME, 6.0)
    )
    dims = ("time", "baseline_id", "frequency", "polarization")
    n_channel, n_polarization = (ms_xdt.sizes[name] for name in dims[2:])
    flag = np.zeros((N_TIME, 2, n_channel, n_polarization), dtype=bool)
    length = np.array([[3.0, 3.0], [2.0, 5.0], [np.nan, 4.0], [0.0, 1.0], [5.0, 6.0]])
    flag[1, 1], flag[3, 1] = True, True
    flag[4, 1, 0, 0] = True  # The other correlations are good.
    ms_xdt["FLAG"] = xr.Variable(dims, flag)
    ms_xdt.attrs["data_groups"]["base"]["flag"] = "FLAG"
    if each_channel:
        length = np.broadcast_to(length[..., None, None], flag.shape)
    ms_xdt["EFFECTIVE_INTEGRATION_TIME"] = xr.Variable(dims[: length.ndim], length)
    # Each correlation is a sample if the lengths are those of the channels.
    last = 5.0 if each_channel else 5.5
    np.testing.assert_array_equal(
        effective_integration_times(ms_xdt, "base"), [3.0, 2.0, 4.0, 6.0, last]
    )


def test_antennas_move_as_their_neighbouring_directions_tell():
    """Along a parallel of declination 60 degrees with 2e-4 rad on the sky in an integration,
    for the integrations 0 to 3 and, after a gap, 4 to 7. In 6 and 7 they stand still."""
    time = 0.5 * np.array([0, 1, 2, 3, 9, 10, 11, 12], dtype=float) + 1.7e9
    step, dec = 2e-4, np.pi / 3
    place = np.array([0, 1, 2, 3, 40, 41, 42, 42], dtype=float)
    pointing = np.empty((8, 3, 2))
    pointing[..., 0] = 1.0 + step * place[:, None] / np.cos(dec)
    pointing[..., 1] = dec
    expected = step * np.array([1, 1, 1, 1, 1, 1, 0, 0])
    way = calculate_pointing_motion(time, pointing, 0.5)
    np.testing.assert_allclose(way[:, 0], expected, rtol=1e-6)
    # The mean of the two steps is along the parallel. One step alone is on a great circle.
    np.testing.assert_allclose(way[1:3, 1], 0.0, atol=1e-12)
    np.testing.assert_allclose(way[:, 1], 0.0, atol=step**2)
    # With the same speed, an integration of 0.6 s takes them farther. One that is shorter by
    # 0.5 percent than the distance of the times has no gap.
    for length in (0.6, 0.5 / 1.005):
        other = calculate_pointing_motion(time, pointing, length)
        np.testing.assert_allclose(other, length / 0.5 * way, rtol=1e-12)
    # Where data are missing, the way is shorter, and there is no gap.
    length = np.array([0.5, 0.25, 0.5, 0.1, 0.5, 0.5, 0.2, 0.5])
    shorter = calculate_pointing_motion(time, pointing, length, 0.5)
    np.testing.assert_allclose(shorter, length[:, None] / 0.5 * way, rtol=1e-12)

    # One antenna goes its own way, and two others have gaps in the pointing table.
    pointing = np.concatenate([pointing, pointing[:, :2]], axis=1)
    pointing[:, 0] = np.random.default_rng(1).uniform(-1.0, 1.0, (8, 2))
    pointing[2, 1], pointing[4:, 2] = np.nan, np.nan
    found = calculate_pointing_motion(time, pointing, 0.5)
    np.testing.assert_allclose(found[:6], way[:6], rtol=0, atol=1e-7)

    # Nothing is known without a neighbour or a direction, and an integration that is shorter
    # than the distance of the times has gaps.
    for unknown in (
        calculate_pointing_motion(time[:1], pointing[:1], 0.5),
        calculate_pointing_motion(time, np.full((8, 3, 2), np.nan), 0.5),
        calculate_pointing_motion(time, pointing, 0.4),
    ):
        assert np.isnan(unknown).all()
