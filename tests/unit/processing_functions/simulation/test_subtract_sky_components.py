"""Known sources in the visibilities of the exact interferometer, outside of the image."""

from functools import cache

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.simulation import subtract_sky_components as module
from astroviper.processing_functions.simulation.sky_components import (
    sky_components_from_point_source_list,
)
from astroviper.processing_functions.simulation.subtract_sky_components import (
    subtract_sky_components,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    add_data_effects,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    make_point_source_list,
    set_point_sources_of_channel,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.simulation import exact_interferometer as exact
from tests.unit.processing_functions.visibility_prediction.test_data_effects import (
    OF_AVERAGED_CHANNELS,
    OF_SMOOTHED_CHANNELS,
)

# Pixels beyond the image, not at their centres, and I, Q, U, V in Jy.
POINT = ((66.3, 12.8), (4.0, 0.5, -0.3, 0.2))
GAUSSIAN = ((20.4, -9.7), (3.0, -0.2, 0.1, 0.1))
FWHM = 12 * np.pi / 180 / 3600
CENTERS = {"circular": field.CENTER, "linear": (1.0, 1.4)}


def _gaussian_visibility(ms_xdt, center):
    """Visibility of a round Gaussian of 1 Jy, over that of a point at its centre.

    By hand: ``integral of G(x) exp(2 pi i (b . (s0 + x) - b . s0))`` over the tangent
    plane at the source, where the sphere falls away by ``x**2 / 2``.
    """
    phase_center = exact.unit_vector(center)
    source = exact.unit_vector(field.source_ra_dec(center, GAUSSIAN[0]))
    north, east = exact.north_and_east(phase_center)
    baseline = ms_xdt.UVW.values @ np.stack([east, north, phase_center])
    along = np.stack([*exact.north_and_east(source), source], axis=-1)
    v, u, w = np.moveaxis(baseline @ along, -1, 0)[..., None] * (
        ms_xdt.frequency.values / exact.SPEED_OF_LIGHT
    )
    variance = FWHM**2 / (8 * np.log(2))
    spread = 1 + 2j * np.pi * w * variance
    return np.exp(-2 * np.pi**2 * variance * (u**2 + v**2) / spread) / spread


@cache
def _observation(
    basis="circular", frequency=(field.FREQUENCY,), n_time=12, sources=field.SOURCES
):
    """The data of ``sources`` without and with the two known sources, and these as sky
    components.

    The known sources are brighter by a half in the third channel: with an image of two
    channels, the second one.
    """
    center = CENTERS[basis]

    def observe(sources):
        return field.observe(
            basis, center=center, frequency=frequency, n_time=n_time, sources=sources
        )

    spectrum = np.array([1.0, 1.0, 1.5])[: len(frequency)]
    ms_xdt = observe(sources)
    with_known_sources = ms_xdt.copy(deep=True)
    of_gaussian = _gaussian_visibility(ms_xdt, center)
    with_known_sources.VISIBILITY.values += spectrum[:, None] * (
        observe([POINT]).VISIBILITY.values
        + observe([GAUSSIAN]).VISIBILITY.values * of_gaussian[..., None]
    )
    components = [
        {
            "kind": kind,
            "flux": spectrum[::2, None] * (field.TO_CORRELATIONS[basis] @ stokes),
            "ra_dec": field.source_ra_dec(center, pixel),
            **shape,
        }
        for kind, (pixel, stokes), shape in (
            ("point", POINT, {}),
            ("gaussian", GAUSSIAN, {"major": FWHM, "minor": FWHM}),
        )
    ]
    return ms_xdt, with_known_sources, components


def _beam_models(basis):
    return [field.beam_dataset(model, basis) for model in field.BEAM_MODELS]


@pytest.mark.parametrize("basis", CENTERS)
def test_only_the_other_sources_are_left(basis, monkeypatch):
    """Also in single precision, in blocks of integrations, with a missing row, and of
    lazy data."""
    expected, observed, components = _observation(
        basis, (2.92e9, 2.94e9, 3.07e9), n_time=3, sources=field.SOURCES[:1]
    )
    single = observed.isel(polarization=[3, 0]).copy(deep=True)
    single["VISIBILITY"] = single.VISIBILITY.astype(np.complex64)
    single.UVW.values[1, 4] = np.nan
    lazy = observed.copy(deep=True)
    lazy.dataset = lazy.dataset.chunk(baseline_id=9)
    ps_xdt = {"lazy": lazy, "single": single}
    visibility = single.VISIBILITY.values
    monkeypatch.setattr(module, "BLOCK_SAMPLES", 2 * observed.VISIBILITY[0].size)
    subtract_sky_components(
        ps_xdt,
        field.empty_image(
            field.CORRELATIONS[basis], CENTERS[basis], frequency=(2.93e9, 3.07e9)
        ),
        components,
        _beam_models(basis),
        None,
        "base",
        processing_function_threads=2,
    )
    assert abs(observed.VISIBILITY - expected.VISIBILITY).max() > 0.1
    np.testing.assert_allclose(
        ps_xdt["lazy"].VISIBILITY, expected.VISIBILITY, rtol=0, atol=1e-9
    )
    assert ps_xdt["single"].VISIBILITY.values is visibility
    difference = visibility - expected.VISIBILITY.values[..., [3, 0]]
    assert np.isfinite(difference).all()
    difference[1, 4] = 0.0
    assert np.abs(difference).max() < 2e-6


def test_the_image_of_a_field_with_strong_sources_outside():
    """Their sidelobes stop the cycles, unless the data do not hold them any more. The sky
    model lists the sources in the image, one of them between the pixels."""
    sources = (*field.SOURCES, ((25.4, 30.3), (2.0, -0.15, 0.1, -0.05)))
    _, observed, components = _observation(sources=sources)
    without = field.errors(field.image([observed])[0], sources)
    ps_xdt = {"ms_0": observed.copy(deep=True)}
    subtract_sky_components(
        ps_xdt,
        field.empty_image(field.CORRELATIONS["circular"]),
        components,
        _beam_models("circular"),
        None,
        "base",
    )
    img_xds, timing_df, record = field.image(list(ps_xdt.values()))
    error = field.errors(img_xds, sources)
    assert max(values.max() for values in error.values()) < 1e-6, error
    assert timing_df.n_cycles.item() <= 14
    assert record[0, 0, 0]["n_listed_point_sources"][-1] == len(sources)
    assert without["residual"].max() > 1e-3 and without["model"].max() > 1e-2, without


@pytest.mark.parametrize(
    "effects, channel_width",
    [(OF_AVERAGED_CHANNELS, 1e7), (OF_SMOOTHED_CHANNELS, 4e6)],
    ids=["averaged channels", "smoothed channels"],
)
def test_a_known_source_with_the_effects_of_measured_data(effects, channel_width):
    """In March, with averaged channels of 10 MHz or smoothed ones of 4 MHz, and integrations
    of 10 s, in each of which the equal antennas move by 1 arcmin."""
    observed = field.observe(
        beam_model_map=(1,) * 9,
        n_time=3,
        time=1772323200.0 + 10.0 * np.arange(3),
        sources=[POINT],
        pointing_error=0.0,
        vertical_spread=0.0,
        channel_width=channel_width,
        hanning_smoothing="hanning_smoothing" in effects,
        integration_time=10.0,
        scan_rate=[0.08 * field.ARCMIN, 0.06 * field.ARCMIN],
    )
    left = []
    for data_effects in (effects, None):
        ps_xdt = {"ms_0": observed.copy(deep=True)}
        add_data_effects(ps_xdt, "base", data_effects)
        subtract_sky_components(
            ps_xdt,
            field.empty_image(field.CORRELATIONS["circular"]),
            _observation()[2][:1],
            _beam_models("circular"),
            None,
            "base",
        )
        left.append(np.abs(ps_xdt["ms_0"].VISIBILITY.values).max())
    assert left[0] < 1.5e-4 and left[1] > 2e-3, left


def test_a_known_source_in_an_integration_with_missing_data():
    """The second one has a half of its length: the baselines turn by a half of the angle, and
    the antennas move by a half of the way. The attribute of the times does not tell this."""
    observed = field.observe(
        beam_model_map=(1,) * 9,
        n_time=3,
        time=1772323200.0 + 10.0 * np.arange(3),
        sources=[POINT],
        pointing_error=0.0,
        vertical_spread=0.0,
        integration_time=np.array([10.0, 5.0, 10.0]),
        scan_rate=[0.08 * field.ARCMIN, 0.06 * field.ARCMIN],
    )
    left = []
    for lost in ([], ["EFFECTIVE_INTEGRATION_TIME"]):
        ms_xdt = observed.copy(deep=True)
        for name in lost:
            del ms_xdt[name]
        ps_xdt = {"ms_0": ms_xdt}
        add_data_effects(
            ps_xdt, "base", ["aberration", "integration_time", "beam_motion"]
        )
        subtract_sky_components(
            ps_xdt,
            field.empty_image(field.CORRELATIONS["circular"]),
            _observation()[2][:1],
            _beam_models("circular"),
            None,
            "base",
        )
        left.append(np.abs(ms_xdt.VISIBILITY.values).max(axis=(1, 2, 3)))
    assert left[0][1] < 1e-5 and left[1][1] > 1e-3, left
    np.testing.assert_array_equal(left[1][[0, 2]], left[0][[0, 2]])


@pytest.mark.parametrize("basis", CENTERS)
def test_the_listed_point_sources_of_a_stored_image_are_known_sources(basis, tmp_path):
    """One source with a spectrum, and one that only the first channel has."""
    center, frequency = CENTERS[basis], (2.93e9, 3.07e9)
    places = [(25.4, 30.3), (66.3, 12.8)]
    stokes = np.array([[2.0, -0.15, 0.1, -0.05], [4.0, 0.5, -0.3, 0.2]])
    channels = [stokes, 1.5 * stokes[:1]]
    ps_xdt = {}
    for channel, flux in enumerate(channels):
        ps_xdt[f"ms_{channel}"] = field.observe(
            basis,
            center=center,
            frequency=frequency[channel : channel + 1],
            n_time=3,
            sources=list(zip(places, flux, strict=False)),
        )
    img_xds = field.empty_image(list("IQUV"), center, frequency)
    img_xds["SKY_RESIDUAL"] = (
        ("time", "frequency", "polarization", "l", "m"),
        np.zeros((1, 2, 4, *field.IMAGE_SIZE)),
        {"sky_convention": "flat_noise"},
    )
    img_xds.attrs["data_groups"] = {"residual": {"sky": "SKY_RESIDUAL"}}
    assert sky_components_from_point_source_list(img_xds) == []
    make_point_source_list(img_xds, 3)
    ra_dec = np.array([field.source_ra_dec(center, place) for place in places])
    for channel, flux in enumerate(channels):
        listed = PointSources(flux, ra_dec[: len(flux)])
        set_point_sources_of_channel(img_xds, (0, channel), listed)
    img_xds.to_zarr(tmp_path / "field.img.zarr")

    components = sky_components_from_point_source_list(
        xr.open_zarr(tmp_path / "field.img.zarr")
    )
    components.sort(key=lambda component: component["stokes"][0, 0])
    assert [component["kind"] for component in components] == ["point"] * 2
    for component, place in zip(components, ra_dec, strict=True):
        np.testing.assert_array_equal(component["ra_dec"], place)
    np.testing.assert_array_equal(
        [component["stokes"] for component in components],
        [[stokes[0], 1.5 * stokes[0]], [stokes[1], np.zeros(4)]],
    )
    subtract_sky_components(
        ps_xdt,
        field.empty_image(field.CORRELATIONS[basis], center, frequency),
        components,
        _beam_models(basis),
        None,
        "base",
    )
    for ms_xdt in ps_xdt.values():
        np.testing.assert_allclose(ms_xdt.VISIBILITY, 0.0, rtol=0, atol=1e-10)

    two_times = xr.concat([img_xds, img_xds.assign_coords(time=[1])], "time")
    with pytest.raises(ValueError, match="must have one time, got 2"):
        sky_components_from_point_source_list(two_times)


def test_the_parameters_of_the_beams_act():
    """The data come from simpler beams, which the parameters make of the beam models."""
    models = [field.at_one_frequency_without_leakage(m) for m in field.BEAM_MODELS]
    ms_xdt = field.observe(n_time=3, sources=[POINT], models=models)
    assert np.abs(ms_xdt.VISIBILITY).max() > 0.1
    subtract_sky_components(
        {"ms_0": ms_xdt},
        field.empty_image(field.CORRELATIONS["circular"]),
        _observation()[2][:1],
        _beam_models("circular"),
        field.SIMPLER_BEAMS,
        "base",
    )
    assert np.abs(ms_xdt.VISIBILITY).max() < 1e-9


def test_a_beam_that_ends_before_the_sources():
    _, observed, components = _observation()
    ps_xdt = {"ms_0": observed.copy(deep=True)}
    subtract_sky_components(
        ps_xdt,
        field.empty_image(field.CORRELATIONS["circular"]),
        components,
        _beam_models("circular"),
        {"beyond_valid_radius": "zero"},
        "base",
    )
    assert ps_xdt["ms_0"].VISIBILITY.identical(observed.VISIBILITY)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"flux": np.ones((3, 4))}, "n_frequency=1"),
        ({"flux": np.ones((12, 1, 4))}, "n_time=1"),
        ({"kind": "comet"}, "comet"),
    ],
)
def test_a_wrong_component_changes_nothing(change, message):
    _, observed, components = _observation()
    ps_xdt = {"ms_0": observed.copy(deep=True)}
    with pytest.raises(ValueError, match=message):
        subtract_sky_components(
            ps_xdt,
            field.empty_image(field.CORRELATIONS["circular"]),
            [components[1], {**components[0], **change}],
            _beam_models("circular"),
            None,
            "base",
        )
    assert ps_xdt["ms_0"].VISIBILITY.identical(observed.VISIBILITY)
