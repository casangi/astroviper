"""Unit tests for what a report tells of the input of a run
(astroviper.distributed_applications.imaging.reports_generation.input_report)."""

import types

import numpy as np
import pytest
import xarray as xr
from astropy.coordinates import SkyCoord
from astropy.time import Time
from xradio.measurement_set import open_processing_set

from astroviper.distributed_applications.imaging.reports_generation import input_report
from tests.utils.imaging_runs import ARCSEC, FIELD_CENTRE, N_ANTENNA
from tests.utils.reports import RecordedReport


def _set(times, length):
    """A Measurement Set of three antennas with their baselines to themselves and 4
    channels."""
    first, second = np.triu_indices(3)
    names = np.array(["a", "b", "c"])
    attrs = {} if length is None else {"integration_time": {"data": length}}
    dims = ("time", "baseline_id", "uvw_label")
    return xr.Dataset(
        {"UVW": (dims, np.zeros((len(times), len(first), 3)))},
        attrs={"data_groups": {"base": {"uvw": "UVW"}}},
        coords={
            "time": ("time", np.array(times, dtype=float), attrs),
            "frequency": ("frequency", np.arange(4.0)),
            "baseline_antenna1_name": ("baseline_id", names[first]),
            "baseline_antenna2_name": ("baseline_id", names[second]),
        },
    )


def test_time_on_the_source():
    """From the start of the first integration to the end of the last one; an integration
    counts once if several sets hold parts of it, as those of two spectral windows."""
    sets = [
        _set([100.0, 110.0, 120.0], 10.0),
        _set([100.0001, 110.0, 120.0], 10.0),
        _set([500.0, 502.0], 2.0),
    ]
    ends, n_integrations, time_on_source = input_report._integrations(sets)
    assert ends == (95.0, 503.0)
    assert (n_integrations, time_on_source) == (5, 34.0)
    # The last integration of a scan is shorter: its middle is 3 s after that before it.
    shorter = [_set([100.0, 110.0, 113.0], 10.0)]
    assert input_report._integrations(shorter) == ((95.0, 118.0), 3, 23.0)
    # Each baseline has its own length: that of the longest one counts, not the 5 s of one
    # with flagged data, and a time without any gets the length of the set.
    lengths = np.array([[9.0, 5.0], [3.0, np.nan], [np.nan, np.nan]])
    of_baselines = _set([100.0, 110.0, 120.0], 10.0).isel(baseline_id=[1, 2])
    of_baselines["EFFECTIVE_INTEGRATION_TIME"] = ("time", "baseline_id"), lengths
    ends, _, time_on_source = input_report._integrations([of_baselines])
    assert ends == (95.5, 125.0) and time_on_source == 9.0 + 3.0 + 10.0
    # Without the length of an integration it is the time between two of them.
    ends, *found = input_report._integrations([_set([100.0, 110.0, 120.0], None)])
    assert ends == (95.0, 125.0) and found == [3, pytest.approx(30.0)]
    assert input_report._integrations([_set([100.0], None)]) == ((100.0, 100.0), 1, 0.0)


def test_visibilities_that_were_observed():
    """Not those of an antenna with itself, nor of a time without a baseline, which has no
    uvw."""
    ms_xdt = _set([1.0, 2.0], 1.0)
    assert input_report._n_samples(ms_xdt, "base") == 2 * 3 * 4
    ms_xdt["UVW"][1, [1, 3]] = np.nan  # of the antennas a and b, and of b with itself
    assert input_report._n_samples(ms_xdt, "base") == (2 * 3 - 1) * 4


@pytest.mark.parametrize("most_read", [5_000_000, 100])
def test_what_a_report_tells_of_the_input(processing_set, monkeypatch, most_read):
    """The numbers of the simulation and the shortest of the stored baselines. Of more
    visibilities than a report reads, it takes some of the times."""
    monkeypatch.setattr(input_report, "_MAX_UVW_READ", most_read)
    run_input = input_report.read_input(
        {"ps_store": processing_set, "processing_set_data_group_name": "base"}
    )
    assert (run_input.telescope, run_input.n_antennas) == ("VLA", N_ANTENNA)
    start = Time("2019-10-03T19:00:00", scale="utc").unix
    middles = start + 1800.0 * (np.arange(4) + 0.5)  # of the samples
    # Half an integration of 1800 s at both ends.
    np.testing.assert_allclose(
        run_input.time_range, middles[[0, -1]] + [-900.0, 900.0], atol=1e-3
    )
    np.testing.assert_allclose(run_input.spectral_windows, [(3e9, 5e9, 6, 1e7)])
    assert (run_input.n_integrations, run_input.time_on_source) == (4, 4 * 1800.0)
    # With two correlations of each visibility.
    assert run_input.n_samples == 4 * N_ANTENNA * (N_ANTENNA - 1) // 2 * 6
    ps_xdt = open_processing_set(processing_set)
    uvw = np.stack([ps_xdt[name]["UVW"].values for name in ps_xdt])
    if most_read == 100:  # of 4 times with 28 baselines
        uvw = uvw[:, ::2]
    length = np.hypot(uvw[..., 0], uvw[..., 1])
    assert run_input.shortest_baseline == length[length > 0].min()
    np.testing.assert_array_equal(run_input.uvw, uvw.reshape(-1, 3))
    # The names of the fields of a mosaic do not fill the page.
    cell = input_report._cell_text([f"field_{number}" for number in range(400)])
    assert cell == "400 entries: field_0, field_1, field_2, ..., field_399"
    assert input_report._cell_text((3.0, ["a", "b"])) == "3, a, b"


def test_centre_of_the_image_against_the_field(processing_set):
    """The section on the input takes the centre in the frame of the image: the same two
    numbers in FK5 are another direction than those of the field in ICRS."""
    run_input = input_report.read_input(
        {"ps_store": processing_set, "processing_set_data_group_name": "base"}
    )
    in_icrs, in_fk5 = (
        SkyCoord(*FIELD_CENTRE, unit="rad", frame=name) for name in ("icrs", "fk5")
    )
    distance = in_icrs.separation(in_fk5).arcsec
    assert 0.01 < distance < 0.1
    for centre, ending in (
        ((FIELD_CENTRE, "icrs"), "(icrs), the centre of the image."),
        ((FIELD_CENTRE, "fk5"), f"(fk5), {distance:.4g} arcsec from it."),
        (None, "(icrs)."),
    ):
        document = RecordedReport()
        images = types.SimpleNamespace(
            centre=centre, phase_centers=None, cell_size=ARCSEC
        )
        input_report.add_input(document, run_input, images)
        ((sentences,), *_) = document.arguments("text")
        assert sentences.endswith(ending)
    # A mosaic has no field in the middle.
    document = RecordedReport()
    images.phase_centers = object()
    input_report.add_input(document, run_input, images)
    assert run_input.centre not in str(document.arguments("text"))
