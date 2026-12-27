"""The comparison of an image with the known sky, against sums over its sources."""

import numpy as np
import pytest
import xarray as xr
from astropy.coordinates import SkyCoord
from scipy.special import erf
from xradio.image import make_empty_sky_image

from astroviper.processing_functions.image_analysis.known_sky_comparison import (
    LINEAR_POLARIZATION,
    KnownPointSources,
    add_to_pixels,
    brightest_compact_sources,
    brightest_extended_source,
    check_known_sky_grid,
    compare_with_image,
    compare_with_known_sky,
    comparison_of_region,
    convolve_with_restoring_beam,
    invented_flux,
    known_point_sources,
    known_sky_error_statistics,
    known_sky_on_image,
    mean_of_the_point_sources,
    polarization_angle_error,
    region_of_emission,
    rms_at_angular_scales,
    shared_pixels,
    values_at_places,
    with_pixels_around,
    without_compact_sources,
)
from astroviper.processing_functions.simulation import stokes_sky_model_cube
from astroviper.processing_functions.simulation.sky_components import (
    drawn_point_sources,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    add_simulated_point_sources,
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


def expected_sky(corrected, sources=SOURCES):
    """The known sky with the beams as a sum over the sources, Jy/beam."""
    return np.stack(
        [
            sum(
                factor
                * (1.0 if corrected else level_of(offset))
                * np.multiply.outer(flux, beam_at(offset, beam))
                for offset, flux in sources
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


def direction_of(offset, center=CENTER):
    """Right ascension and declination of an offset from the centre in pixels."""
    ra, dec = center
    east = np.array([-np.sin(ra), np.cos(ra), 0.0])
    north = np.array(
        [-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)]
    )
    l, m = np.array(offset) * CELL  # noqa: E741
    x, y, z = l * east + m * north
    x, y, z = np.array([x, y, z]) + np.sqrt(1 - l**2 - m**2) * np.cross(east, north)
    return np.arctan2(y, x), np.arcsin(z)


def axis_m_from_north(center, ra, dec):
    """The angle from north at some directions through east to the axis m of an image, which
    goes along the great circle from its centre to them."""
    center, places = SkyCoord(*center, unit="rad"), SkyCoord(ra, dec, unit="rad")
    ahead = places.position_angle(center).rad + np.pi
    return ahead - center.position_angle(places).rad


@pytest.mark.parametrize("listed", [False, True])
@pytest.mark.parametrize("turned_to_north", [False, True])
def test_source_near_an_edge_and_the_pole(turned_to_north, listed):
    """The beam of a source near the northern edge does not come back at the southern one. An
    imager with beam models takes it relative to the axis m of the image and turns Q and U to
    north at each pixel afterwards. The pole is 2 pixels away from the source, which lies at
    the centre of a pixel, or between the pixels and then in the list of the known sky."""
    pixel = SIZE[0] // 2 + 2, SIZE[1] - 3
    offset = np.array([SIZE[0] // 2 - pixel[0], pixel[1] - SIZE[1] // 2])
    center = np.array([1.0, 0.5 * np.pi - (offset[1] - 1) * CELL])
    img_xds = empty_sky(center=center, do_sky_coords=True)
    flux = np.array(SOURCES[0][1])
    model = np.zeros((1, 2, 4, *SIZE))
    sources = None
    if listed:
        offset = offset + [0.3, -0.4]
        sources = KnownPointSources(
            np.broadcast_to(flux[:, None], (1, 2, 4, 1)),
            np.broadcast_to(offset * CELL, (1, 2, 1, 2)),
            np.broadcast_to(pixel, (1, 2, 1, 2)),
        )
    else:
        model[(..., *pixel)] = flux
    linear = np.full(SIZE, complex(*flux[1:3]))
    if turned_to_north:
        angle = axis_m_from_north(center, img_xds.right_ascension, img_xds.declination)
        at_source = axis_m_from_north(center, *direction_of(offset, center))
        linear *= np.exp(2j * (angle - at_source))
    restored = np.empty_like(model)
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
    img_xds["SKY_RESTORED"], img_xds["SKY_MODEL"] = (dims, restored), (dims, model)
    img_xds["BEAM_FIT_PARAMS_SKY_RESTORED"] = (*dims[:3], "beam_params_label"), beams

    def errors(turned_to_north):
        found = compare_with_known_sky(
            img_xds,
            img_xds["SKY_MODEL"],
            sources,
            turned_to_north=turned_to_north,
            **FFT,
        )
        # The model is the known sky without the list.
        missing = found["KNOWN_SKY"] / found["PEAK"] if listed else 0.0
        np.testing.assert_allclose(found["MODEL_ERROR"] + missing, 0.0, atol=1e-12)
        return np.abs(found["ERROR"]).max(("time", "frequency", "l", "m")).values

    np.testing.assert_allclose(errors(turned_to_north), 0.0, atol=1e-10)
    assert errors(not turned_to_north)[1:3].min() > 0.02


# In the middle of four pixels, two in one pixel, and at the centre of a pixel.
BETWEEN = (
    ((0.5, -0.5), (1.0, 0.1, -0.05, 0.02)),
    ((20.3, -12.2), (0.6, -0.1, 0.08, 0.0)),
    ((19.8, -11.7), (0.2, 0.0, 0.0, 0.03)),
    ((-14, 22), (0.4, 0.0, 0.0, 0.0)),
)


def simulated_sky(size, sources):
    """The image of point sources as the simulator makes it, with its list."""
    xds = empty_sky(size)
    drawing = {
        "components": [
            {
                "kind": "point",
                "flux": np.outer(SPECTRUM, [i + q, u + 1j * v, u - 1j * v, i - q]),
                "ra_dec": direction_of(offset),
            }
            for offset, (i, q, u, v) in sources
        ],
        "l_axis": xds["l"].values,
        "m_axis": xds["m"].values,
        "phase_center_ra_dec": CENTER,
        "polarization_basis": "linear",
        "stokes": list("IQUV"),
        "n_frequency": 2,
    }
    dims = ("time", "frequency", "polarization", "l", "m")
    xds["SKY"] = (dims, stokes_sky_model_cube(**drawing)[None])
    add_simulated_point_sources(xds, *drawn_point_sources(**drawing))
    return xds


def parted(sky_xds, img_xds, channel):
    """The pixels of a channel without the listed sources, and these sources."""
    sky = known_sky_on_image(sky_xds["SKY"][0, channel], img_xds)
    sources = known_point_sources(sky_xds, (0, channel), "base", img_xds)
    add_to_pixels(sky.values, sources, -1.0)
    return sky, sources


@pytest.mark.parametrize("corrected", [False, True])
@pytest.mark.parametrize("size", [SIZE, (120, 130), (60, 58)])
def test_point_sources_between_the_pixels(corrected, size):
    """An exact image of them has no error, although the known sky has them in pixels."""
    img_xds, sky_xds = images(corrected), simulated_sky(size, BETWEEN)
    exact = expected_sky(corrected, BETWEEN)
    img_xds["SKY_RESTORED"][:] = np.where(
        np.isfinite(img_xds["SKY_RESTORED"]), exact, np.nan
    )
    # A model with each source in the nearest pixel, times the primary beam there.
    in_pixels = [
        ((0, 0), BETWEEN[0][1]),
        ((20, -12), np.add(BETWEEN[1][1], BETWEEN[2][1])),
    ]
    in_pixels.append(BETWEEN[3])
    img_xds["SKY_MODEL"][:] = 0.0
    for (east, north), flux in in_pixels:
        pixel = (SIZE[0] // 2 - east, SIZE[1] // 2 + north)
        img_xds["SKY_MODEL"][(0, slice(None), slice(None), *pixel)] = np.outer(
            SPECTRUM * level_of((east, north)), flux
        )
    of_model = expected_sky(corrected, in_pixels) - exact
    options = {
        "primary_beam_corrected": corrected,
        "primary_beam_limit": 0.3,
        **FFT,
    }
    for channel in range(2):
        planes = img_xds.isel(time=0, frequency=channel)
        sky, sources = parted(sky_xds, img_xds, channel)
        assert np.abs(sky).max() < 1e-15
        comparison = compare_with_known_sky(planes, sky, sources, **options)
        compared = comparison["COMPARED"].values
        peak = float(comparison["PEAK"])
        assert np.abs(comparison["ERROR"].values[:, compared]).max() < 1e-9
        np.testing.assert_allclose(
            comparison["MODEL_ERROR"].values[:, compared],
            of_model[0, channel][:, compared] / peak,
            rtol=0,
            atol=1e-9,
        )
        # A model that lists the sources with half of their flux.
        found = compare_with_known_sky(
            planes.assign(SKY_MODEL=xr.zeros_like(planes["SKY_MODEL"])),
            sky,
            sources,
            model_point_sources=sources._replace(flux=0.5 * sources.flux),
            **options,
        )
        np.testing.assert_allclose(
            found["MODEL_ERROR"].values[:, compared],
            -0.5 * exact[0, channel][:, compared] / peak,
            rtol=0,
            atol=1e-9,
        )
        # From the pixels alone, the same image would look wrong.
        add_to_pixels(sky.values, sources)
        alone = compare_with_known_sky(planes, sky, **options)
        assert np.nanmax(np.abs(alone["ERROR"])) > 0.15


@pytest.mark.parametrize("corrected", [False, True])
def test_pixels_that_hold_the_integrals_of_an_extended_source(corrected):
    """With the beam they give its exact image, though they are the sky smoothed by a pixel.
    A model that holds its brightness at the centres of the pixels has no error, either."""
    size, offset, flux = (120, 130), (3.3, -7.8), (2.0, 0.2, 0.0, -0.1)
    widths = np.array([4.0, 5.0])  # along l and m, in pixels
    sides = [
        (np.arange(n + 1) - n // 2 - 0.5 - place) * 2.0 * np.sqrt(np.log(2.0)) / width
        for n, place, width in zip(size, (-offset[0], offset[1]), widths, strict=True)
    ]
    along_l, along_m = (0.5 * np.diff(erf(side)) for side in sides)
    sky_xds = empty_sky(size)
    sky_xds["SKY"] = (
        ("frequency", "polarization", "l", "m"),
        np.einsum("f,p,l,m->fplm", SPECTRUM, flux, along_l, along_m),
    )
    img_xds = images(corrected)
    img_xds["PRIMARY_BEAM"][:] = 0.5
    options = {"primary_beam_corrected": corrected, **FFT}
    for channel, beam in enumerate(BEAMS):
        of_channel = SPECTRUM[channel] * np.array(flux)[:, None, None]
        shape, height = image_of_a_gaussian(beam, widths)
        img_xds["SKY_RESTORED"][0, channel] = (
            (1.0 if corrected else 0.5) * of_channel * height * beam_at(offset, shape)
        )
        at_the_centres = beam_at(offset, (widths[1], widths[0], 0.0))
        at_the_centres *= 4.0 * np.log(2.0) / np.pi / widths.prod()
        img_xds["SKY_MODEL"][0, channel] = 0.5 * of_channel * at_the_centres
        planes = img_xds.isel(time=0, frequency=channel)
        around = with_pixels_around(planes, sky_xds, beam[0] * CELL)
        sky = known_sky_on_image(sky_xds["SKY"][channel], around)
        comparison = compare_with_known_sky(
            planes, sky, pixels_hold_integrals=True, **options
        )
        for name in ("ERROR", "MODEL_ERROR"):
            assert np.abs(comparison[name]).max() < 1e-8
        # Taken for point sources they are too faint.
        alone = compare_with_known_sky(planes, sky, **options)
        for name in ("ERROR", "MODEL_ERROR"):
            assert 0.01 < float(alone[name].max()) < 0.02


def image_of_a_gaussian(beam, widths):
    """The shape of a Gaussian source with ``widths`` along l and m in an image with a
    ``beam``, as :func:`beam_at` takes it, and its height for a source of 1 Jy."""
    major, minor, angle = beam
    along = np.array([np.sin(angle), np.cos(angle)])
    across = np.array([np.cos(angle), -np.sin(angle)])
    squares, axes = np.linalg.eigh(
        major**2 * np.outer(along, along)
        + minor**2 * np.outer(across, across)
        + np.diag(widths**2)
    )
    shape = (*np.sqrt(squares[::-1]), np.arctan2(*axes[:, 1]))
    return shape, major * minor / np.sqrt(squares.prod())


@pytest.mark.parametrize("corrected", [False, True])
def test_known_sky_beyond_the_edge_of_the_image(corrected):
    """The restoring beam brings a part of the flux of sources beside the image into it,
    times the primary beam at the edge, but not over the opposite edge."""
    beside = (((52, 10), (0.9, 0.2, 0.0, 0.0)), ((-30, -44), (0.7, 0.0, 0.1, 0.0)))
    img_xds, sky_xds = images(corrected), known_sky((160, 140))
    for (east, north), flux in beside:
        pixel = (slice(None), slice(None), 80 - east, 70 + north)
        sky_xds["SKY"].values[0][pixel] = np.outer(SPECTRUM, flux)
    level = 1.0 if corrected else 0.5
    img_xds["PRIMARY_BEAM"][:] = 0.5
    img_xds["SKY_RESTORED"][:] = level * expected_sky(True, (*SOURCES, *beside))
    options = {"primary_beam_corrected": corrected, **FFT}
    for channel, beam in enumerate(BEAMS):
        planes = img_xds.isel(time=0, frequency=channel)
        around = with_pixels_around(planes, sky_xds, beam[0] * CELL)
        assert all(around.sizes[axis] > planes.sizes[axis] for axis in ("l", "m"))
        sky = known_sky_on_image(sky_xds["SKY"][0, channel], around)
        comparison = compare_with_known_sky(planes, sky, **options)
        assert comparison["ERROR"].shape == (4, *SIZE)
        assert np.abs(comparison["ERROR"]).max() < 1e-9
        # Without these pixels the image would look wrong at its edge.
        sky = known_sky_on_image(sky_xds["SKY"][0, channel], planes)
        alone = compare_with_known_sky(planes, sky, **options)
        assert np.abs(alone["ERROR"]).max() > 0.05
    assert with_pixels_around(img_xds, known_sky((60, 58)), 1.0) is img_xds


def test_mean_of_point_sources_at_other_places():
    """Each source counts with its part of the mean if the planes list other places."""
    img_xds = images(False)
    first, second = (
        parted(simulated_sky(SIZE, sources), img_xds, 0)[1]
        for sources in (BETWEEN[:2], BETWEEN[1:])
    )
    mean = mean_of_the_point_sources([first, second])
    planes = np.zeros((2, 4, *SIZE))
    add_to_pixels(planes[0], mean)
    add_to_pixels(planes[1], first, 0.5)
    add_to_pixels(planes[1], second, 0.5)
    np.testing.assert_allclose(planes[0], planes[1], atol=1e-15)
    assert len(mean.places) == 5
    same = mean_of_the_point_sources([first, first._replace(flux=3 * first.flux)])
    np.testing.assert_allclose(same.flux, 2 * first.flux)
    assert same.places is first.places


def test_listed_sources_at_the_centres_of_pixels():
    """They give the same image as their pixels, also beside the edges of the image and in
    single precision; those outside of the image and unused places of the list do not
    count. So do those that the model lists beside its pixels."""
    sources = (
        *SOURCES,
        ((48, -40), (0.3, 0.0, 0.1, 0.0)),  # the first pixels of both axes
        ((-47, 38), (0.7, 0.0, 0.0, 0.1)),
        ((50, 3), (5.0, 0.0, 0.0, 0.0)),
    )
    sky_xds = simulated_sky((120, 130), sources)
    assert sky_xds.sizes["point_source"] == len(sources)
    sky_xds = sky_xds.pad(point_source=(0, 1))
    img_xds = images(False).astype(np.float32)
    # Other planes in another order.
    img_xds = img_xds.isel(polarization=[3, 0, 2], time=0, frequency=1)
    whole = known_sky_on_image(sky_xds["SKY"][0, 1], img_xds)
    assert np.count_nonzero(whole.sel(polarization="I")) == len(sources) - 1
    expected = compare_with_known_sky(img_xds, whole, **FFT)
    sky, listed = parted(sky_xds, img_xds, 1)
    assert not sky.any() and listed.flux.shape == (3, len(sources) - 1)
    found = compare_with_known_sky(img_xds, sky, listed, **FFT)
    for name in ("KNOWN_SKY", "ERROR", "MODEL_ERROR"):
        assert found[name].dtype == np.float32
        np.testing.assert_allclose(found[name], expected[name], rtol=0, atol=6e-7)

    in_model = known_point_sources(
        simulated_sky(SIZE, SOURCES), (0, 1), "base", img_xds
    )
    level = img_xds["PRIMARY_BEAM"].values[(slice(None), *in_model.pixels.T)]
    apparent = in_model._replace(flux=level * in_model.flux)
    add_to_pixels(img_xds["SKY_MODEL"].values, apparent, -1.0)
    found = compare_with_known_sky(
        img_xds, sky, listed, model_point_sources=in_model, **FFT
    )
    np.testing.assert_allclose(
        found["MODEL_ERROR"], expected["MODEL_ERROR"], rtol=0, atol=6e-7
    )


def test_values_near_pixels_that_are_not_finite():
    """As those of a primary beam that is known only above its limit, here in the first 25
    rows: a source near the edge gets the value at its place, too."""
    l, m = CELL * np.arange(40), CELL * np.arange(30)  # noqa: E741

    def beam(l, m):  # noqa: E741
        return np.exp(-((l / CELL + 300.0) ** 2 + (m / CELL) ** 2) / 500.0**2)

    planes = np.where(np.arange(40) < 25, beam(l[:, None], m).T, np.nan).T[None]
    places = np.array([(10.5, 12.3), (23.5, 14.5), (24.2, 3.4), (-0.4, 29.3)]) * CELL
    values = values_at_places(planes, places, l, m)[0]
    expected = beam(*places.T)
    # All pixels that the splines take are known, or the four around the place.
    np.testing.assert_allclose(values[[0, 3]], expected[[0, 3]], rtol=1e-9)
    np.testing.assert_allclose(values[1], expected[1], rtol=2e-6)
    assert values[2] == planes[0, 24, 3]


def test_fluxes_of_point_sources_between_the_pixels():
    """A narrow beam loses a part of its height in the interpolation, 5 % at a width of 2
    pixels: the fluxes are exact. Two sources far apart, two channels, two planes."""
    l, m = -CELL * np.arange(60), CELL * np.arange(50)  # noqa: E741
    places = np.array([(-14.5, 12.5), (-40.2, 35.7)]) * CELL
    fluxes = np.array([[2.0, -0.5], [0.01, 3.0]])  # [stokes, source]
    beams = np.array([(2.1, 2.0, 0.3), (5.0, 2.5, -1.1)]) * [CELL, CELL, 1.0]
    distance = (
        np.stack(np.meshgrid(l, m, indexing="ij"), axis=-1)[..., None, :] - places
    )
    planes = np.zeros((2, 2, len(l), len(m)))
    for channel, (major, minor, angle) in enumerate(beams):
        # From the north (+m) to the east (+l).
        along = distance @ [np.sin(angle), np.cos(angle)]
        across = distance @ [np.cos(angle), -np.sin(angle)]
        widths = (along / major) ** 2 + (across / minor) ** 2
        planes[channel] = np.einsum("sk,lmk->slm", fluxes, 0.5 ** (4 * widths))
    without = values_at_places(planes, places, l, m)
    assert without[0, 0, 0] / fluxes[0, 0] == pytest.approx(0.955, abs=0.003)
    found = values_at_places(planes, places, l, m, beams[:, None])
    np.testing.assert_allclose(found, [fluxes, fluxes], rtol=1e-7)
    # The edge of the known pixels beside the first source.
    planes[1, 0, 12] = np.nan
    found = values_at_places(planes, places, l, m, beams[:, None])
    np.testing.assert_allclose(found, [fluxes, fluxes], rtol=1e-7)


def test_largest_error_as_a_multiple_of_the_noise():
    """At the edge of the primary beam a larger difference is only a peak of the noise,
    which is 0.001 Jy/beam in the centre."""
    img_xds, noise = images(True), 0.001
    edge = (5, 60)
    at_edge = primary_beam()[edge]
    img_xds["SKY_RESTORED"][(0, slice(None), slice(None), *edge)] += 0.03
    comparison = compare_with_known_sky(
        img_xds,
        known_sky_on_image(known_sky()["SKY"], img_xds),
        primary_beam_corrected=True,
        primary_beam_limit=0.15,
        **FFT,
    )
    pixels = {"l": img_xds["l"].values, "m": img_xds["m"].values}
    level = xr.DataArray(primary_beam(), dims=("l", "m"), coords=pixels)

    def noise_of(stokes):
        # Two planes have the rms of their noise.
        return (3.0 if stokes == ["V"] else 1.0) * noise / level

    peak = comparison["PEAK"].values[0]
    alone = known_sky_error_statistics(comparison).isel(time=0)
    np.testing.assert_allclose(
        alone["LARGEST_ERROR"].sel(polarization="I").values, 0.03 / peak, rtol=1e-10
    )
    assert alone["LARGEST_ERROR_TIMES_NOISE"].isnull().all()
    assert alone["KNOWN_SKY_TIMES_NOISE"].isnull().all()
    numbers = known_sky_error_statistics(comparison, noise_of).isel(time=0)
    numbers = numbers.transpose("frequency", "polarization", "axis")
    here = primary_beam()[IMAGE_ERROR[0]]
    assert 0.03 * at_edge < 0.02 * here
    for stokes, size, factor, place in (
        ("I", 0.02, here / noise, IMAGE_ERROR[0]),
        ("V", 0.03, at_edge / (3.0 * noise), edge),
        (LINEAR_POLARIZATION, 0.03 * np.sqrt(2.0), at_edge / noise, edge),
    ):
        plane = numbers.sel(polarization=stokes)
        np.testing.assert_allclose(plane["LARGEST_ERROR"], size / peak, rtol=1e-10)
        np.testing.assert_allclose(
            plane["LARGEST_ERROR_TIMES_NOISE"], [size * factor] * 2, rtol=1e-10
        )
        expected = [[pixels[axis][k] for axis, k in zip("lm", place, strict=True)]] * 2
        np.testing.assert_array_equal(plane["LARGEST_ERROR_PLACE"].values, expected)
    # What the noise adds to the rms: with the same pixels as the rms of the errors.
    compared = comparison["COMPARED"].values[0, 0]
    of_noise = noise * np.sqrt((primary_beam()[compared] ** -2.0).mean())
    np.testing.assert_allclose(
        numbers["NOISE"].isel(frequency=1).values,
        of_noise * np.array([1.0, 1.0, 1.0, 3.0, np.sqrt(2.0)]),
        rtol=1e-12,
    )
    brightest = expected_sky(True)[0, :, 0] * primary_beam() / noise
    brightest = np.where(comparison["COMPARED"].values[0], brightest, 0.0)
    np.testing.assert_allclose(
        numbers["KNOWN_SKY_TIMES_NOISE"].sel(polarization="I").values,
        brightest.max(axis=(1, 2)),
        rtol=1e-10,
    )
    # A region has the places of its own pixels, with the noise of the whole image.
    region = {"l": slice(0, 20), "m": slice(50, 70)}
    part = known_sky_error_statistics(comparison.isel(region), noise_of)
    np.testing.assert_allclose(
        part["LARGEST_ERROR_TIMES_NOISE"].sel(polarization="I").values,
        [[0.03 * at_edge / noise] * 2],
        rtol=1e-10,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("kind", ["none", "number", "image"])
def test_numbers_of_an_image_of_more_rows_than_a_block(dtype, kind):
    """They are those of the formulas for whole planes, with pixels that are not compared,
    NaN and places without a noise."""
    rng, shape = np.random.default_rng(3), (150, 70)
    axes = {"l": np.linspace(1e-3, -1e-3, shape[0]), "m": np.linspace(-1e-3, 1e-3, 70)}
    compared = rng.random((2, *shape)) > 0.3
    compared[1, :64] = False  # nothing in a whole block
    peak = np.array([3.0, 5.0])
    planes = {
        name: rng.normal(size=(4, 2, *shape)).astype(dtype)
        for name in ("KNOWN_SKY", "RESTORED", "ERROR", "MODEL_ERROR")
    }
    for name in ("ERROR", "MODEL_ERROR"):
        planes[name][:, ~compared] = np.nan
    dims = ("polarization", "frequency", "l", "m")
    comparison = xr.Dataset(
        {
            **{name: (dims, values) for name, values in planes.items()},
            "COMPARED": (dims[1:], compared),
            "PEAK": ("frequency", peak),
        },
        coords={**axes, "polarization": list("IQUV")},
    )
    level = rng.uniform(0.5, 2.0, shape)
    level[100:103] = np.nan
    if kind != "image":
        level[:] = np.nan if kind == "none" else 0.7
    noise = {
        "none": None,
        "number": lambda stokes: 0.7 * len(stokes),
        "image": lambda stokes: xr.DataArray(
            len(stokes) * level, dims=("l", "m"), coords=axes
        ),
    }[kind]
    names = [*"IQUV", LINEAR_POLARIZATION]
    clear_from = dict(zip(names, [1.0, 2.0, 1.5, 1e3, 2.5], strict=True))
    numbers = known_sky_error_statistics(comparison, noise, clear_from)
    assert numbers["polarization"].values.tolist() == names
    for row, group in enumerate(([0], [1], [2], [3], [1, 2])):
        for channel, is_compared in enumerate(compared):
            size = {
                name: np.sqrt(
                    (values[group, channel].astype(np.float64) ** 2).sum(axis=0)
                )
                for name, values in planes.items()
            }
            of_noise = np.where(is_compared, len(group) * level, np.nan)
            times_noise = size["ERROR"] * peak[channel] / of_noise
            has_noise = kind != "none"
            sought = times_noise if has_noise else size["ERROR"]
            place = np.unravel_index(np.nanargmax(sought), shape)
            # The largest one of those above the limit, which Stokes V does not reach.
            clear = np.where(times_noise > clear_from[names[row]], size["ERROR"], -1.0)
            largest = place
            if has_noise and row != 3:
                largest = np.unravel_index(np.argmax(clear), shape)
                assert clear[largest] > size["ERROR"][place] or kind == "number"
            expected = {
                "N_COMPARED": np.count_nonzero(is_compared),
                "CLEAREST_ERROR": size["ERROR"][place],
                "CLEAREST_ERROR_PLACE": [axes["l"][place[0]], axes["m"][place[1]]],
                "PEAK_KNOWN_SKY": size["KNOWN_SKY"][is_compared].max(),
                "PEAK_RESTORED": size["RESTORED"][is_compared].max(),
                "LARGEST_ERROR": size["ERROR"][largest],
                "LARGEST_ERROR_PLACE": [axes["l"][largest[0]], axes["m"][largest[1]]],
                "RMS_ERROR": np.sqrt((size["ERROR"][is_compared] ** 2).mean()),
                "LARGEST_MODEL_ERROR": np.nanmax(size["MODEL_ERROR"]),
                "RMS_MODEL_ERROR": np.sqrt(np.nanmean(size["MODEL_ERROR"] ** 2)),
            }
            nothing = dict.fromkeys(
                (
                    "KNOWN_SKY_TIMES_NOISE",
                    "LARGEST_ERROR_TIMES_NOISE",
                    "CLEAREST_ERROR_TIMES_NOISE",
                    "NOISE",
                ),
                np.nan,
            )
            in_noise = {
                "KNOWN_SKY_TIMES_NOISE": np.nanmax(size["KNOWN_SKY"] / of_noise)
                if has_noise
                else np.nan,
                "LARGEST_ERROR_TIMES_NOISE": times_noise[largest],
                "CLEAREST_ERROR_TIMES_NOISE": times_noise[place],
                "NOISE": np.sqrt(len(group)) * np.sqrt(np.nanmean(of_noise**2))
                if has_noise
                else np.nan,
            }
            expected |= in_noise if has_noise else nothing
            found = numbers.isel(polarization=row, frequency=channel)
            assert set(found.data_vars) == set(expected)
            for name, value in expected.items():
                np.testing.assert_allclose(
                    found[name].values,
                    value,
                    rtol=1e-12 if dtype is np.float64 else 3e-7,
                    err_msg=name,
                )


@pytest.mark.parametrize("corrected", [False, True])
def test_images_that_are_read_when_they_are_needed(corrected):
    """Lazily opened images give the comparison of those in memory, and no image that is
    given is changed."""
    img_xds = images(corrected)
    sky = known_sky_on_image(known_sky()["SKY"], img_xds)
    given = img_xds.copy(deep=True), sky.copy(deep=True)
    options = {"primary_beam_corrected": corrected, "primary_beam_limit": 0.3, **FFT}
    expected = compare_with_known_sky(img_xds, sky, **options)
    chunks = {"frequency": 1, "polarization": 3, "l": 50, "m": 80}
    found = compare_with_known_sky(img_xds.chunk(chunks), sky, **options)
    xr.testing.assert_identical(found, expected)
    xr.testing.assert_identical(img_xds, given[0])
    xr.testing.assert_identical(sky, given[1])


def test_flux_that_only_the_model_has():
    """What the model holds where the known sky with the beam is fainter than the noise,
    but not a component that is less than 5 times the noise: this counts only for the whole
    flux in the empty sky of a plane with a clearer one."""
    img_xds, noise = images(False), 0.001
    faint = (80, 12)
    img_xds["SKY_MODEL"][(0, slice(None), 0, *faint)] += 4 * noise
    comparison = compare_with_known_sky(
        img_xds,
        known_sky_on_image(known_sky()["SKY"], img_xds),
        primary_beam_corrected=False,
        primary_beam_limit=0.15,
        **FFT,
    )
    channel = {"time": 0, "frequency": 1}
    found = invented_flux(
        comparison.isel(channel), img_xds["SKY_MODEL"].isel(channel), lambda _: noise
    )
    np.testing.assert_allclose(found["INVENTED_FLUX"], MODEL_ERROR, atol=1e-12)
    in_the_empty_sky = MODEL_ERROR + [4 * noise, 0, 0, 0]
    np.testing.assert_allclose(
        found["FLUX_IN_THE_EMPTY_SKY"], in_the_empty_sky, atol=1e-12
    )
    places = found["INVENTED_FLUX_PLACE"].values
    np.testing.assert_allclose(places[0], np.array(MODEL_OFFSET) * CELL)
    np.testing.assert_array_equal(np.isfinite(places[:, 0]), MODEL_ERROR > 0)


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
    # The whole of a large image has the same peak and is not copied.
    everything = comparison_of_region(comparison, {"l": slice(None), "m": slice(None)})
    xr.testing.assert_identical(everything, comparison)
    for name in ("ERROR", "MODEL_ERROR"):
        assert np.shares_memory(everything[name].values, comparison[name].values)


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


def test_image_against_that_of_another_run():
    """The other image takes the place of the known sky with the beam: the errors are what was
    put into the image, at the pixels that both have in all planes."""
    size = (150, 20)  # more rows than a block
    reference = xr.DataArray(
        np.random.default_rng(4).normal(size=(2, *size)),
        dims=("polarization", "l", "m"),
        coords={
            "polarization": ["I", "Q"],
            "l": -CELL * np.arange(size[0]),
            "m": CELL * np.arange(size[1]),
            "frequency": 1e9,  # of the channel
        },
    )
    reference[0, 100, 7] = -50.0
    restored = reference.copy()
    restored[1, 120, 2] += 5.0
    reference[1, 3, 4], restored[0, 9, 9] = np.nan, np.inf
    compared = compare_with_image(
        restored.transpose("m", "polarization", "l"), reference
    )
    assert float(compared["PEAK"]) == 50.0
    error, both = np.zeros((2, *size)), np.ones(size, dtype=bool)
    error[1, 120, 2] = 0.1
    both[[3, 9], [4, 9]] = False
    np.testing.assert_array_equal(compared["COMPARED"], both)
    np.testing.assert_allclose(
        compared["ERROR"], np.where(both, error, np.nan), atol=1e-14
    )
    np.testing.assert_array_equal(compared["KNOWN_SKY"], reference)
    # The coordinates of the pixels, and not those of the channel.
    assert set(compared.coords) == {"polarization", "l", "m"}
    assert "MODEL_ERROR" not in compared
    assert float(compare_with_image(restored, reference, 25.0)["ERROR"].max()) == 0.2

    with pytest.raises(ValueError, match=r"shapes \(2, 149, 20\) and \(2, 150, 20\)"):
        compare_with_image(restored[:, 1:], reference)
    with pytest.raises(ValueError, match="reference is 0 wherever"):
        compare_with_image(restored, 0.0 * reference)
    with pytest.raises(ValueError, match="No pixel .* with the reference"):
        compare_with_image(restored, np.nan * reference)


def test_planes_that_only_the_image_has():
    sky = known_sky((60, 130))["SKY"].isel(polarization=[2, 0], frequency=[0])
    on_image = known_sky_on_image(sky, empty_sky())
    expected = known_sky()["SKY"].values[:, :1].copy()
    expected[:, :, [1, 3]] = 0.0
    expected[:, :, :, :18] = expected[:, :, :, 78:] = np.nan
    np.testing.assert_array_equal(on_image.values, expected)


def test_pixels_of_the_known_sky_that_are_not_finite():
    """They are counted, in the channel that has the most of them, and the pixels up to a
    distance are not compared; the edge of a known sky that is smaller than the image is no
    such pixel. The flux of the pixels up to this distance counts: an exact image has no
    error."""
    sky = known_sky((60, 58))["SKY"]
    sky[0, 0, 1, 20, 30] = np.nan
    sky[0, 1, 0, 40:42, 10] = [np.inf, np.nan]
    alone = known_sky_on_image(sky, empty_sky())
    assert alone.attrs == {"n_shared_pixels": 60 * 58, "n_unknown_pixels": 2}
    outside = np.ones(SIZE, dtype=bool)
    outside[18:78, 11:69] = False
    assert np.isfinite(alone.values[0, 0, 0][~outside]).all()
    wide = known_sky_on_image(sky, empty_sky(), margin=4.0)
    assert wide.attrs == alone.attrs
    np.testing.assert_array_equal(wide.values, alone.values)
    l_pixel, m_pixel = np.indices(SIZE)
    for channel, places in enumerate(([(38, 41)], [(58, 21), (59, 21)])):
        distance = np.min(
            [np.hypot(l_pixel - at[0], m_pixel - at[1]) for at in places], axis=0
        )
        for on_image, margin in ((alone, 0.0), (wide, 4.0)):
            np.testing.assert_array_equal(
                on_image["is_known"].values[0, channel], ~outside & (distance > margin)
            )

    img_xds, sky = images(False), known_sky()["SKY"]
    img_xds["SKY_RESTORED"][:] = expected_sky(False)
    pixel = tuple(np.argwhere(sky.values[0, 0, 0])[0] + [2, 3])
    sky[(0, slice(None), 0, *pixel)] = np.nan
    compared = compare_with_known_sky(
        img_xds, known_sky_on_image(sky, img_xds, margin=5.0), **FFT
    )
    distance = np.hypot(l_pixel - pixel[0], m_pixel - pixel[1])
    for channel in range(2):
        np.testing.assert_array_equal(compared.COMPARED[0, channel], distance > 5.0)
    assert np.nanmax(np.abs(compared.ERROR)) < 1e-9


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


def test_rms_at_each_angular_scale():
    """A wave has one angular scale, noise has all."""
    n_l, n_m = 96, 80
    noise = np.random.default_rng(3).normal(size=(n_l, n_m))
    scale, sizes = rms_at_angular_scales(noise, CELL, 4 * CELL, **FFT)
    assert np.all(np.diff(scale) < 0)
    assert 4 * CELL < scale[-1] < 5 * CELL and scale[0] == pytest.approx(96 * CELL)
    # The same with the sums over the rings written out, over the whole uv plane.
    distance = np.hypot(np.fft.fftfreq(n_l)[:, None], np.fft.fftfreq(n_m))
    power = np.abs(np.fft.fft2(noise)) ** 2 / (n_l * n_m) ** 2
    edges = 2.0 ** ((np.arange(len(scale) + 1) - 0.5) / 3) / 96
    expected = [
        np.sqrt(power[(distance >= low) & (distance < high)].sum())
        for low, high in zip(edges[:-1], edges[1:], strict=True)
    ]
    np.testing.assert_allclose(sizes, expected, rtol=1e-10)
    # The wave has 8 periods along l, 12 pixels each, and the rms sqrt(0.5).
    wave = np.cos(2 * np.pi * 8 * np.arange(n_l) / n_l)[:, None] * np.ones(n_m)
    scale, sizes = rms_at_angular_scales(wave, CELL, 4 * CELL, **FFT)
    ring = sizes > 1e-6
    assert ring.sum() == 1
    assert scale[ring][0] == pytest.approx(12 * CELL, rel=0.13)
    assert sizes[ring][0] == pytest.approx(np.sqrt(0.5), rel=1e-12)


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
    arguments = (sky, with_beam, compared, 5.0, 1e-3)
    places = brightest_compact_sources(*arguments, primary_beam=level)
    expected = [(SIZE[0] // 2 - e, SIZE[1] // 2 + n) for (e, n), _ in SOURCES]
    assert sorted(map(tuple, places.tolist())) == sorted(expected)
    # The faintest brightness of each pixel: none counts in the half with the first source.
    limit = np.where(east >= 0, 10.0, 1e-3)
    chosen = brightest_compact_sources(*arguments[:4], limit, level)
    assert chosen.tolist() == [[SIZE[0] // 2 + 14, SIZE[1] // 2 + 22]]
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
    size, width, faintest = (700, 600), 5.0, 5e-3
    east = np.arange(size[0], dtype=float)[:, None]
    north = np.arange(size[1], dtype=float)[None, :]

    def cloud(i, j, sigma):
        shape = np.exp(-((east - i) ** 2 + (north - j) ** 2) / (2 * sigma**2))
        return shape / (2 * np.pi * sigma**2)

    def with_beam(sky):
        beam = np.array([width, width, 0.0])
        return convolve_with_restoring_beam(sky[None].astype(float), beam, 1.0, **FFT)[
            0
        ]

    def found_in(sky, compared=np.True_, primary_beam=None):
        level = 1.0 if primary_beam is None else primary_beam
        extended = without_compact_sources(
            sky, with_beam(level * sky), faintest, primary_beam
        )
        return brightest_extended_source(
            with_beam(level * sky if extended is None else extended),
            np.broadcast_to(compared, size),
            width,
            faintest,
        )

    points = np.zeros(size)
    for i, j, flux in ((100, 500, 5.0), (650, 60, 0.3), (656, 62, 0.4), (662, 60, 0.3)):
        points[i, j] = flux
    assert found_in(points) is None

    # 2 Jy and 0.5 Jy, 21 and 11 mJy per beam.
    clouds = 2.0 * cloud(400, 300, 20.0) + 0.5 * cloud(200, 100, 14.0)
    l_pixels, m_pixels, peak = found_in(points + clouds)
    assert peak == pytest.approx(with_beam(clouds)[400, 300], rel=1e-6)
    # The pixels above 1 % of the peak are those within 3.03 sigma of the middle.
    for pixels, middle in ((l_pixels, 400), (m_pixels, 300)):
        assert pixels.start < middle - 61 and pixels.stop > middle + 61
        assert abs(0.5 * (pixels.start + pixels.stop) - middle - 0.5) <= 1
        assert pixels.stop - pixels.start < 180
    # A point source that is a thousand times as bright, beside it or as its core, does
    # not change it.
    for m_pixel in (355, 300):
        core = np.zeros(size)
        core[400, m_pixel] = 20.0
        *region, its_peak = found_in(clouds + core)
        assert region == [l_pixels, m_pixels]
        # 9 pixels under the core have the brightness of those 3 pixels away, 1 % less.
        assert its_peak == pytest.approx(peak, rel=5e-3)
    # An apparent image: the primary beam is a factor of the known sky.
    *region, its_peak = found_in(
        2.0 * (clouds + points), primary_beam=np.full(size, 0.5)
    )
    assert region == [l_pixels, m_pixels]
    assert its_peak == pytest.approx(peak, rel=1e-6)
    # Without its pixels the other cloud is the one.
    compared = np.ones(size, bool)
    compared[300:500, 200:400] = False
    l_pixels, m_pixels, _ = found_in(clouds, compared)
    assert l_pixels.start < 200 < l_pixels.stop and m_pixels.start < 100 < m_pixels.stop
    # Nothing is brighter than the faintest level.
    assert found_in(0.2 * clouds) is None
