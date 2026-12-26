"""The comparison of an image with the known sky, against sums over its sources."""

import numpy as np
import pytest
import xarray as xr
from astropy.coordinates import SkyCoord
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.image_analysis.known_sky_comparison import (
    LINEAR_POLARIZATION,
    brightest_compact_sources,
    brightest_extended_source,
    check_known_sky_grid,
    compare_with_known_sky,
    comparison_of_region,
    convolve_with_restoring_beam,
    error_of_angular_scales,
    known_sky_error_statistics,
    known_sky_on_image,
    linear_polarization,
    polarization_angle_error,
    region_of_emission,
    shared_pixels,
)

CELL = np.radians(0.5 / 3600)
CENTER = np.array([1.0, 0.2])
SIZE = (96, 80)
BEAMS = np.array([[5.0, 3.0, 0.6], [4.5, 2.8, -0.4]])  # pixels, pixels, rad
# Offsets from the centre in pixels to the east and north, and I, Q, U, V in Jy.
SOURCES = (
    ((0, 0), (1.0, 0.1, -0.05, 0.02)),
    ((20, -12), (0.6, -0.1, 0.08, 0.0)),
    ((-14, 22), (0.4, 0.0, 0.0, 0.0)),
)
SPECTRUM = np.array([1.0, 1.5])
FFT = {"fft_backend": "scipy", "processing_function_threads": 1}


def empty_sky(size=SIZE, cell=CELL, center=CENTER, frame="icrs", do_sky_coords=False):
    return make_empty_sky_image(
        phase_center=center,
        image_size=list(size),
        cell_size=np.array([-cell, cell]),
        frequency_coords=np.array([1.0e9, 1.1e9]),
        pol_coords=list("IQUV"),
        time_coords=[0],
        direction_reference=frame,
        do_sky_coords=do_sky_coords,
    )


def known_sky(size=SIZE, **options):
    """The sources at the centres of pixels, in Jy/pixel."""
    xds = empty_sky(size, **options)
    sky = np.zeros((1, 2, 4, *size))
    for (east, north), flux in SOURCES:
        pixel = (size[0] // 2 - east, size[1] // 2 + north)
        sky[(0, slice(None), slice(None), *pixel)] = np.outer(SPECTRUM, flux)
    xds["SKY"] = (("time", "frequency", "polarization", "l", "m"), sky)
    return xds


def beam_at(offset, beam):
    """The restoring beam about a place, at each pixel of the image."""
    east = -(np.arange(SIZE[0]) - SIZE[0] // 2)[:, None] - offset[0]
    north = (np.arange(SIZE[1]) - SIZE[1] // 2)[None, :] - offset[1]
    along = east * np.sin(beam[2]) + north * np.cos(beam[2])
    across = east * np.cos(beam[2]) - north * np.sin(beam[2])
    return np.exp(
        -4.0 * np.log(2.0) * ((along / beam[0]) ** 2 + (across / beam[1]) ** 2)
    )


def level_of(offset):
    """The primary beam: 0.5 at 40 pixels from the centre."""
    return 0.5 ** ((offset[0] ** 2 + offset[1] ** 2) / 40.0**2)


def primary_beam():
    east = -(np.arange(SIZE[0]) - SIZE[0] // 2)[:, None]
    north = (np.arange(SIZE[1]) - SIZE[1] // 2)[None, :]
    return level_of((east, north))


def expected_sky(corrected):
    """The known sky with the beams as a sum over the sources, Jy/beam."""
    return np.stack(
        [
            sum(
                factor
                * (1.0 if corrected else level_of(offset))
                * np.multiply.outer(flux, beam_at(offset, beam))
                for offset, flux in SOURCES
            )
            for factor, beam in zip(SPECTRUM, BEAMS, strict=True)
        ]
    )[None]


# The errors that are put into the image: a place, and I, Q, U, V in Jy/beam.
IMAGE_ERROR = ((30, 41), np.array([0.02, 0.003, -0.004, 0.001]))
# The model has this much too much in one pixel, in Jy/pixel times the primary beam.
MODEL_OFFSET, MODEL_ERROR = (10, 5), np.array([0.05, 0.0, 0.01, 0.0])


def images(corrected):
    """Restored images of the known sky, with the errors."""
    xds = empty_sky()
    dims = ("time", "frequency", "polarization", "l", "m")
    restored = expected_sky(corrected)
    restored[(0, slice(None), slice(None), *IMAGE_ERROR[0])] += IMAGE_ERROR[1]
    level = np.broadcast_to(primary_beam(), restored.shape).copy()
    if corrected:
        restored[level < 0.3] = np.nan
    model = known_sky()["SKY"].values * level
    pixel = (SIZE[0] // 2 - MODEL_OFFSET[0], SIZE[1] // 2 + MODEL_OFFSET[1])
    model[(0, slice(None), slice(None), *pixel)] += MODEL_ERROR
    beams = np.repeat(BEAMS[None, :, None], 4, axis=2) * [CELL, CELL, 1.0]
    xds["SKY_RESTORED"] = (dims, restored)
    xds["SKY_MODEL"] = (dims, model)
    xds["PRIMARY_BEAM"] = (dims, level)
    xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = ((*dims[:3], "beam_params_label"), beams)
    return xds


@pytest.mark.parametrize("corrected", [False, True])
@pytest.mark.parametrize("size", [SIZE, (120, 130), (60, 58)])
def test_errors_that_were_put_into_the_image(corrected, size):
    img_xds, sky_xds = images(corrected), known_sky(size)
    check_known_sky_grid(sky_xds, img_xds)
    comparison = compare_with_known_sky(
        img_xds,
        known_sky_on_image(sky_xds["SKY"], img_xds),
        primary_beam_corrected=corrected,
        primary_beam_limit=0.3,
        **FFT,
    )
    expected = expected_sky(corrected)
    np.testing.assert_allclose(
        comparison["KNOWN_SKY"].values, expected, rtol=0, atol=2e-15
    )
    # Compared are the pixels that both images have, inside of the primary beam.
    offset = [np.abs(np.arange(n) - n // 2 + 0.5)[..., None] for n in SIZE]
    compared = (
        (offset[0] < size[0] / 2)
        & (offset[1].T < size[1] / 2)
        & (primary_beam() >= 0.3)
    )
    assert np.array_equal(comparison["COMPARED"].values[0], np.stack([compared] * 2))
    peak = np.where(compared, expected[0, :, 0], 0).max(axis=(1, 2))
    np.testing.assert_allclose(comparison["PEAK"].values[0], peak, rtol=1e-14)

    numbers = known_sky_error_statistics(comparison).isel(time=0)
    names = [*"IQUV", LINEAR_POLARIZATION]
    assert numbers["polarization"].values.tolist() == names
    size_of = np.append(np.abs(IMAGE_ERROR[1]), np.hypot(0.003, 0.004))
    np.testing.assert_allclose(
        numbers["LARGEST_ERROR"].transpose("frequency", ...).values,
        size_of / peak[:, None],
        rtol=1e-11,
    )
    np.testing.assert_allclose(
        numbers["RMS_ERROR"].transpose("frequency", ...).values,
        size_of / peak[:, None] / np.sqrt(compared.sum()),
        rtol=1e-11,
    )
    # The error of the model alone, with the beam.
    level = level_of(MODEL_OFFSET) if corrected else 1.0
    size_of = np.append(MODEL_ERROR, MODEL_ERROR[2]) / level
    for channel, beam in enumerate(BEAMS):
        shape = np.where(compared, beam_at(MODEL_OFFSET, beam), 0.0)
        for number, value in (
            ("LARGEST_MODEL_ERROR", 1.0),
            ("RMS_MODEL_ERROR", np.sqrt((shape**2).sum() / compared.sum())),
        ):
            np.testing.assert_allclose(
                numbers[number].isel(frequency=channel).values,
                size_of * value / peak[channel],
                rtol=1e-11,
                atol=1e-15,
            )


def axis_m_from_north(img_xds):
    """The angle from north at each pixel through east to the axis m of the image, which goes
    along the great circle from the centre to the pixel."""
    center = img_xds.attrs["coordinate_system_info"]["reference_direction"]["data"]
    center = SkyCoord(*center, unit="rad")
    pixels = SkyCoord(img_xds.right_ascension, img_xds.declination, unit="rad")
    ahead = pixels.position_angle(center).rad + np.pi
    return ahead - center.position_angle(pixels).rad


@pytest.mark.parametrize("turned_to_north", [False, True])
def test_source_near_an_edge_and_the_pole(turned_to_north):
    """The beam of a source near the northern edge does not come back at the southern one. An
    imager with beam models takes it relative to the axis m of the image and turns Q and U to
    north at each pixel afterwards. The pole is 2 pixels away from the source."""
    pixel = SIZE[0] // 2 + 2, SIZE[1] - 3
    offset = SIZE[0] // 2 - pixel[0], pixel[1] - SIZE[1] // 2
    pole = np.array([1.0, 0.5 * np.pi - (offset[1] - 1) * CELL])
    img_xds = empty_sky(center=pole, do_sky_coords=True)
    flux = SOURCES[0][1]
    sky = np.zeros((1, 2, 4, *SIZE))
    sky[(..., *pixel)] = flux
    linear = np.full(SIZE, complex(*flux[1:3]))
    if turned_to_north:
        angle = axis_m_from_north(img_xds)
        linear *= np.exp(2j * (angle - angle[pixel]))
    restored = np.empty_like(sky)
    for channel, beam in enumerate(BEAMS):
        planes = [
            np.full(SIZE, flux[0]),
            linear.real,
            linear.imag,
            np.full(SIZE, flux[3]),
        ]
        restored[0, channel] = planes * beam_at(offset, beam)
    dims = ("time", "frequency", "polarization", "l", "m")
    beams = np.repeat(BEAMS[None, :, None], 4, axis=2) * [CELL, CELL, 1.0]
    img_xds["SKY_RESTORED"], img_xds["SKY_MODEL"] = (dims, restored), (dims, sky)
    img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = (*dims[:3], "beam_params_label"), beams

    def errors(turned_to_north):
        comparison = compare_with_known_sky(
            img_xds, img_xds["SKY_MODEL"], turned_to_north=turned_to_north, **FFT
        )
        assert not comparison["MODEL_ERROR"].any()
        return np.abs(comparison["ERROR"]).max(("time", "frequency", "l", "m")).values

    np.testing.assert_allclose(errors(turned_to_north), 0.0, atol=1e-10)
    assert errors(not turned_to_north)[1:3].min() > 0.02


def test_region_with_its_own_peak():
    """The errors in the region of the second source are parts of its brightness. A region
    without a source keeps the peak of the image."""
    comparison = compare_with_known_sky(
        images(False), known_sky_on_image(known_sky()["SKY"], empty_sky()), **FFT
    )
    offset, _ = SOURCES[1]
    pixel = (SIZE[0] // 2 - offset[0], SIZE[1] // 2 + offset[1])
    region = {axis: slice(at - 6, at + 6) for axis, at in zip("lm", pixel, strict=True)}
    part = comparison_of_region(comparison, region)
    expected = expected_sky(False)[(..., *region.values())]
    peak = expected[0, :, 0].max(axis=(1, 2))
    np.testing.assert_allclose(part["PEAK"].values[0], peak, rtol=1e-14)
    np.testing.assert_allclose(
        part["ERROR"].values * peak[:, None, None, None],
        part["RESTORED"].values - expected,
        rtol=0,
        atol=1e-14,
    )
    whole = comparison["PEAK"].values[0]
    np.testing.assert_allclose(
        part["MODEL_ERROR"].values,
        comparison["MODEL_ERROR"].isel(region).values
        * (whole / peak)[:, None, None, None],
        rtol=1e-14,
    )
    given = comparison_of_region(comparison, region, peak=2.0)
    np.testing.assert_array_equal(given["PEAK"].values, [[2.0, 2.0]])
    np.testing.assert_allclose(
        2.0 * given["ERROR"].values,
        part["ERROR"].values * peak[:, None, None, None],
        rtol=1e-13,
    )
    empty = comparison.isel(l=slice(0, 4), m=slice(0, 4)).copy(deep=True)
    empty["KNOWN_SKY"][:] = 0.0
    kept = comparison_of_region(empty, {"l": slice(0, 4), "m": slice(0, 4)})
    np.testing.assert_array_equal(kept["PEAK"].values[0], whole)
    np.testing.assert_array_equal(kept["ERROR"].values, empty["ERROR"].values)


@pytest.mark.parametrize("corrected", [False, True])
def test_sky_and_model_that_are_those_of_the_image(corrected):
    """A caller that applied the primary beam itself gets the same comparison."""
    img_xds = images(corrected)
    sky = known_sky_on_image(known_sky()["SKY"], img_xds)
    options = {"primary_beam_corrected": corrected, "primary_beam_limit": 0.3, **FFT}
    expected = compare_with_known_sky(img_xds, sky, **options)
    level = img_xds["PRIMARY_BEAM"]
    if corrected:
        model = img_xds["SKY_MODEL"].where(level >= 0.3, 0.0) / level
        applied = img_xds.assign(SKY_MODEL=model)
    else:
        applied, sky = img_xds, sky * level.values
    found = compare_with_known_sky(applied, sky, apply_primary_beam=False, **options)
    xr.testing.assert_allclose(found, expected, rtol=1e-13, atol=1e-15)


def test_image_that_was_not_restored():
    """The model with the beam plus the residual, in single precision."""
    img_xds = images(False).astype(np.float32)
    img_xds["SKY_RESIDUAL"] = xr.full_like(img_xds["SKY_MODEL"], 0.01)
    sky = known_sky_on_image(known_sky()["SKY"], img_xds)
    arguments = {"primary_beam_limit": 0.3, **FFT}
    comparison = compare_with_known_sky(
        img_xds.drop_vars("SKY_RESTORED"), sky, **arguments
    )
    expected = 0.01 + 0.05 * beam_at(MODEL_OFFSET, BEAMS[1])
    peak = float(comparison["PEAK"].values[0, 1])
    compared = comparison["COMPARED"].values[0, 1]
    error = comparison["ERROR"].sel(polarization="I").values[0, 1]
    assert error.dtype == np.float32
    np.testing.assert_allclose(
        error[compared], expected[compared] / peak, rtol=0, atol=1e-6
    )
    # Without the primary beam the known sky is taken as it is, and without a model its
    # error is left out.
    comparison = compare_with_known_sky(
        img_xds.drop_vars(["PRIMARY_BEAM", "SKY_MODEL"]), sky, peak=2.0, **arguments
    )
    assert comparison["COMPARED"].all() and "MODEL_ERROR" not in comparison
    error = expected_sky(False) - expected_sky(True)
    error[(0, slice(None), slice(None), *IMAGE_ERROR[0])] += IMAGE_ERROR[1]
    np.testing.assert_allclose(comparison["ERROR"].values, error / 2, atol=1e-6)
    for names, message in (
        (["SKY_RESTORED", "SKY_RESIDUAL"], "neither SKY_RESTORED nor SKY_MODEL"),
        ([], "is 0 wherever"),
    ):
        with pytest.raises(ValueError, match=message):
            compare_with_known_sky(img_xds.drop_vars(names), 0 * sky, **arguments)
    with pytest.raises(ValueError, match="No pixel of the image"):
        compare_with_known_sky(img_xds, sky, primary_beam_limit=2.0, **FFT)
    img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"][:] = np.nan
    with pytest.raises(ValueError, match="no restoring beam"):
        compare_with_known_sky(img_xds, sky, **arguments)


def test_planes_that_only_the_image_has():
    sky = known_sky((60, 130))["SKY"].isel(polarization=[2, 0], frequency=[0])
    on_image = known_sky_on_image(sky, empty_sky())
    expected = known_sky()["SKY"].values[:, :1].copy()
    expected[:, :, [1, 3]] = 0.0
    expected[:, :, :, :18] = expected[:, :, :, 78:] = np.nan
    np.testing.assert_array_equal(on_image.values, expected)


def test_grids_that_do_not_match():
    img_xds = empty_sky()
    l = img_xds["l"].values  # noqa: E741
    assert shared_pixels(l, l[10:20] + 5e-4 * CELL) == (slice(10, 20), slice(0, 10))
    for places, message in (
        (l + 0.3 * CELL, "0.3 of a cell beside"),
        (1.001 * l, "1.001 times as large"),
        (l[::-1], "-1 times as large"),
        (l + 100 * CELL, "no pixel in common"),
        (l[:1], "at least two pixels"),
    ):
        with pytest.raises(ValueError, match=message):
            shared_pixels(l, places)
    for options, message in (
        ({"cell": 0.5 * CELL}, "along l its cells are 0.5 times"),
        ({"center": CENTER + [0, 0.01 * CELL]}, "centre lies 0.01 cells"),
        (
            {"center": CENTER + [0, 0.01 * CELL], "frame": "fk5"},
            "in fk5, those of the image in icrs",
        ),
    ):
        with pytest.raises(ValueError, match=message):
            check_known_sky_grid(empty_sky(**options), img_xds)
    # The same place on the sky, told in the other frame.
    there = SkyCoord(*CENTER, unit="rad", frame="icrs").fk5
    there = np.array([there.ra.rad, there.dec.rad])
    assert check_known_sky_grid(empty_sky(center=there, frame="fk5"), img_xds) == ""
    # The same numbers with the name of the other frame.
    frames = check_known_sky_grid(empty_sky(frame="fk5"), img_xds)
    assert frames == "its directions are in fk5, those of the image in icrs"
    # A known sky without a direction belongs to the centre of the image.
    undirected = empty_sky()
    del undirected.attrs["coordinate_system_info"]
    assert check_known_sky_grid(undirected, img_xds) == ""


def test_angle_of_the_linear_polarization():
    """All vectors (Q, U) of the image are turned by 0.02 rad, twice the angle."""
    img_xds = images(True)
    turn = np.exp(0.02j) * (
        expected_sky(True)[:, :, 1] + 1j * expected_sky(True)[:, :, 2]
    )
    img_xds["SKY_RESTORED"][:, :, 1] = turn.real
    img_xds["SKY_RESTORED"][:, :, 2] = turn.imag
    comparison = compare_with_known_sky(
        img_xds,
        known_sky_on_image(known_sky()["SKY"], img_xds),
        primary_beam_corrected=True,
        **FFT,
    )
    noise = 0.004 / img_xds["PRIMARY_BEAM"].isel(polarization=0, drop=True)
    error, n_pixels = polarization_angle_error(comparison, noise)
    np.testing.assert_allclose(error.values, 0.01, rtol=1e-10)
    length = np.hypot(*expected_sky(True)[0, 0, 1:3])
    assert int(n_pixels.values[0, 0]) == (length > 0.04 / primary_beam()).sum()
    planes = comparison["KNOWN_SKY"].sel(polarization=["I", "V"])
    assert linear_polarization(planes) is planes


def test_error_of_each_angular_scale():
    """A wave has one angular scale, and a constant factor has all."""
    n_l, n_m = 96, 80
    rng = np.random.default_rng(3)
    sky = rng.normal(size=(n_l, n_m))
    scale, ratio = error_of_angular_scales(0.1 * sky, sky, CELL, 4 * CELL, **FFT)
    np.testing.assert_allclose(ratio, 0.1, rtol=1e-12)
    assert np.all(np.diff(scale) < 0)
    assert 4 * CELL < scale[-1] < 5 * CELL and scale[0] == pytest.approx(96 * CELL)
    # The wave has 8 periods along l: 12 pixels each.
    wave = np.cos(2 * np.pi * 8 * np.arange(n_l) / n_l)[:, None] * np.ones(n_m)
    scale, ratio = error_of_angular_scales(wave, sky, CELL, 4 * CELL, **FFT)
    ring = ratio > 1e-6
    assert ring.sum() == 1
    assert scale[ring][0] == pytest.approx(12 * CELL, rel=0.13)
    # The sum over the ring, term by term.
    u, v = np.fft.fftfreq(n_l), np.fft.fftfreq(n_m)
    distance = np.hypot(u[:, None], v)
    edges = 2.0 ** ((np.arange(16) - 0.5) / 3) / 96
    low = edges[edges <= 1 / 12][-1]
    inside = (distance >= low) & (distance < low * 2 ** (1 / 3))
    power = (np.abs(np.fft.fft2(sky)) ** 2)[inside].sum()
    expected = np.sqrt(2 * (0.5 * n_l * n_m) ** 2 / power)
    assert ratio[ring][0] == pytest.approx(expected, rel=1e-10)


def test_region_of_the_emission():
    brightness = np.zeros((2, 300, 400))
    brightness[0, 100:120, 50] = 1.0
    brightness[1, 140, 60] = -0.02
    brightness[0, 280, 390] = 0.005
    brightness[0, 0, 0] = np.nan
    l_pixels, m_pixels = region_of_emission(brightness, 4.0)
    # 41 pixels and 12 on each side; the shorter side is that in 1.6, or 16 beams.
    assert (l_pixels, m_pixels) == (slice(88, 153), slice(24, 88))
    brightness[0, 280, 390] = 0.5
    assert region_of_emission(brightness, 4.0) == (slice(0, 300), slice(0, 400))
    assert region_of_emission(0 * brightness, 4.0) == (slice(0, 300), slice(0, 400))
    # At the border the rectangle moves into the image.
    corner = np.zeros((300, 400))
    corner[0, 399] = 1.0
    assert region_of_emission(corner, 4.0) == (slice(0, 64), slice(336, 400))


def test_brightest_compact_sources():
    sky = known_sky()["SKY"].values[0, 0, 0]
    east = -(np.arange(SIZE[0]) - SIZE[0] // 2)[:, None]
    north = (np.arange(SIZE[1]) - SIZE[1] // 2)[None, :]
    # A cloud brighter than all sources, and a source too close to a brighter one.
    cloud = 0.2 * np.exp(-((east - 5) ** 2 + (north - 25) ** 2) / (2 * 8.0**2))
    sky = sky + cloud
    sky[SIZE[0] // 2 - 2, SIZE[1] // 2 + 1] += 0.5
    level = primary_beam()
    with_beam = np.zeros(SIZE)
    for i, j in np.argwhere(sky * level > 1e-6):
        offset = (SIZE[0] // 2 - i, j - SIZE[1] // 2)
        with_beam += sky[i, j] * level[i, j] * beam_at(offset, BEAMS[0])
    compared = np.ones(SIZE, bool)
    arguments = (sky, with_beam, compared, 5.0)
    places = brightest_compact_sources(*arguments, primary_beam=level)
    expected = [(SIZE[0] // 2 - e, SIZE[1] // 2 + n) for (e, n), _ in SOURCES]
    assert sorted(map(tuple, places.tolist())) == sorted(expected)
    values = with_beam[tuple(places.T)]
    assert np.all(np.diff(values) <= 0)
    first = brightest_compact_sources(*arguments, primary_beam=level, n_sources=1)
    assert first.tolist() == places[:1].tolist()
    compared[tuple(places[0])] = False
    others = brightest_compact_sources(*arguments, primary_beam=level)
    assert places[0].tolist() not in others.tolist()


def test_brightest_extended_source():
    """A cloud with more flux than a smaller one is found, not a brighter point source, not
    a group of point sources, and nothing below the faintest level."""
    size, width = (700, 600), 5.0
    east = np.arange(size[0], dtype=float)[:, None]
    north = np.arange(size[1], dtype=float)[None, :]

    def cloud(i, j, sigma):
        shape = np.exp(-((east - i) ** 2 + (north - j) ** 2) / (2 * sigma**2))
        return shape / (2 * np.pi * sigma**2)

    beam = np.array([width, width, 0.0])
    sky = np.zeros(size)
    for i, j, flux in ((100, 500, 5.0), (650, 60, 0.3), (656, 62, 0.4), (662, 60, 0.3)):
        sky[i, j] = flux
    with_beam = sky.copy()[None]
    convolve_with_restoring_beam(with_beam, beam, 1.0, **FFT)
    compared = np.ones(size, bool)
    arguments = {"compared": compared, "beam_width": width, "faintest": 5e-3}
    assert brightest_extended_source(sky, with_beam[0], **arguments) is None

    # 2 Jy and 0.5 Jy, 21 and 11 mJy per beam.
    sky += 2.0 * cloud(400, 300, 20.0) + 0.5 * cloud(200, 100, 14.0)
    with_beam = sky.copy()[None]
    convolve_with_restoring_beam(with_beam, beam, 1.0, **FFT)
    l_pixels, m_pixels = brightest_extended_source(sky, with_beam[0], **arguments)
    # The pixels above 1 % of the peak are those within 3.03 sigma of the middle.
    for pixels, middle in ((l_pixels, 400), (m_pixels, 300)):
        assert pixels.start < middle - 61 and pixels.stop > middle + 61
        assert abs(0.5 * (pixels.start + pixels.stop) - middle - 0.5) <= 1
        assert pixels.stop - pixels.start < 180
    # Without its pixels the other cloud is the one.
    compared[300:500, 200:400] = False
    l_pixels, m_pixels = brightest_extended_source(sky, with_beam[0], **arguments)
    assert l_pixels.start < 200 < l_pixels.stop and m_pixels.start < 100 < m_pixels.stop
    arguments["faintest"] = 0.03
    assert brightest_extended_source(sky, with_beam[0], **arguments) is None
    assert brightest_extended_source(sky, with_beam[0], ~compared, width, 9.0) is None
    # An apparent image: the primary beam is a factor of the known sky.
    level = np.full(size, 0.5)
    arguments |= {"faintest": 2.5e-3, "compared": np.ones(size, bool)}
    l_pixels, _ = brightest_extended_source(
        sky, 0.5 * with_beam[0], primary_beam=level, **arguments
    )
    assert l_pixels.start < 400 < l_pixels.stop
