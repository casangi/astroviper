"""Unit tests for the images of a run as the sections of its report take them
(astroviper.distributed_applications.imaging.reports_generation.run_images)."""

import tracemalloc

import numpy as np
import pytest
import xarray as xr
from dask.array import map_blocks
from scipy.stats import norm

from astroviper.distributed_applications.imaging.reports_generation import run_images
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    RunImages,
    channels_text,
    find_sources,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    sin_pixel_to_celestial_coord,
)
from tests.utils.imaging_runs import (
    ARCSEC,
    AREA,
    DIMS,
    LIMIT,
    NOISE,
    SIZE,
    WIDTH,
    give_list,
    images_of_a_run,
    primary_beam,
    squared_distance,
    statistics_of,
)
from tests.utils.traced_memory import traced_memory


def _images(xds, **options):
    noise = statistics_of(xds)["sky_residual"]["mad_sigma"]
    return RunImages(xds, primary_beam_limit=LIMIT, noise=noise, **options)


def test_channels_in_words():
    frequency = 3e9 + 1e7 * np.arange(40)
    assert channels_text([7], frequency) == "channel 7 (3.07 GHz)"
    assert channels_text([0, 1, 2, 7], frequency) == (
        "channels 0 to 2 (3 to 3.02 GHz), 7 (3.07 GHz)"
    )
    assert channels_text(range(1, 40, 2), frequency) == (
        "20 ranges of channels from 1 to 39 (3.01 to 3.39 GHz)"
    )
    cube = _images(images_of_a_run(3, "I"))
    assert cube.in_channels([0, 1, 2]) == " in all 3 channels"
    assert cube.in_channels([1]) == " in channel 1 (3.1 GHz)"
    terms = _images(images_of_a_run(3, "I", "taylor_term"))
    assert terms.in_channels([0, 2]) == " in Taylor terms 0 and 2"
    assert _images(images_of_a_run(1, "I")).in_channels([0]) == ""


@pytest.mark.parametrize(
    "stokes, noise, flux, expected",
    [
        ("I", None, [1.0, 3.0, 2.0], 1),
        ("I", None, [1.0, 1.0, 1.0, 1.0, 1.0], 2),  # the same in all
        ("I", None, [np.nan, 1.0, np.nan], 1),
        ("I", None, [np.nan, np.nan, np.nan], 1),
        # A channel without data has no flux, however large its number is.
        ("I", [1.0, 1.0, 0.0, 1.0, 1.0], [1.0, 2.0, 9.0, 3.0, 1.0], 3),
        ("I", [1.0, 0.0, 0.0], [0.0, 0.0, 0.0], 0),
        # Stokes V has no sign that counts.
        ("V", None, [-0.1, -0.05, 0.02], 0),
    ],
)
def test_channel_with_the_most(stokes, noise, flux, expected):
    if noise is not None:
        noise = xr.DataArray(np.array(noise)[None, :, None], dims=DIMS[:3])
    xds = images_of_a_run(len(flux), stokes)
    images = RunImages(xds, primary_beam_limit=LIMIT, noise=noise)
    assert images.channel_with_the_most(flux) == expected


def test_blocks_of_channels_are_the_chunks_of_the_image():
    """Also with a coordinate in other chunks, and an image in memory is taken channel by
    channel."""
    xds = images_of_a_run(5, "I")
    beams = xr.DataArray(np.ones(5), dims="frequency").chunk({"frequency": 3})
    stored = xds.assign(SKY_RESIDUAL=xds["SKY_RESIDUAL"].chunk({"frequency": 2}))
    images = RunImages(stored.assign_coords(area=beams), primary_beam_limit=LIMIT)
    blocks = images.blocks_of_channels("SKY_RESIDUAL")
    assert blocks == [slice(0, 2), slice(2, 4), slice(4, 5)]
    channels = images.blocks_of_channels("SKY_MODEL")
    assert channels == [slice(channel, channel + 1) for channel in range(5)]


def _counted(values, chunks, reads):
    """An image in ``chunks`` that are copies of the ``values``, made when they are read.
    ``reads`` gets the place of each chunk that is read."""

    def read(block_info=None):
        place = block_info[None]["array-location"]
        reads.append(tuple(start for start, _ in place))
        return values[tuple(slice(*ends) for ends in place)].copy()

    meta = np.empty((0,) * values.ndim, values.dtype)
    return map_blocks(read, chunks=chunks, dtype=values.dtype, meta=meta)


def _dataset(images):
    """The images ``{name: image (time, frequency, polarization, l, m)}`` in a dataset."""
    (_, n_channels, n_stokes, n_l, n_m), *_ = (image.shape for image in images.values())
    coords = {
        "frequency": 3e9 + 1e7 * np.arange(n_channels),
        "polarization": list("IQUV")[:n_stokes],
        "l": -ARCSEC * np.arange(n_l),
        "m": ARCSEC * np.arange(n_m),
    }
    return xr.Dataset({name: (DIMS, image) for name, image in images.items()}, coords)


def test_values_farthest_from_0_over_the_channels():
    """With their sign, and without the pixels that have no value. Each chunk is read once,
    and the memory never holds more than two images and one chunk, twice while it is
    read."""
    rng = np.random.default_rng(8)
    n_channel, shape = 7, (2, 400, 300)
    values = rng.normal(size=(1, n_channel, *shape)).astype(np.float32)
    values[0, [0, 3], 0, 5, 7], values[0, 2, 1, 8, 9] = np.nan, -9.0
    values[0, :, 1, 1, 1] = np.nan
    reads = []
    chunks = [(1,), (3, 3, 1), *((size,) for size in shape)]
    xds = _dataset({"SKY_RESIDUAL": _counted(values, chunks, reads)})
    images = RunImages(xds, primary_beam_limit=LIMIT)
    tracemalloc.start()
    found = images.farthest_from_zero("SKY_RESIDUAL")
    _, most = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert found.dims == ("polarization", "l", "m") and found.dtype == values.dtype
    place = np.nan_to_num(np.abs(values[0])).argmax(axis=0)
    expected = np.take_along_axis(values[0], place[None], axis=0)[0]
    np.testing.assert_array_equal(found, expected)
    assert np.isnan(found[1, 1, 1]) and found[1, 8, 9] == -9.0
    assert sorted(reads) == [(0, first, 0, 0, 0) for first in (0, 3, 6)]
    assert most < 1.05 * (2 + 2 * 3) * found.nbytes


@pytest.mark.parametrize("n_in_a_chunk", [1, 4])
def test_planes_of_two_large_images_side_by_side(monkeypatch, n_in_a_chunk):
    """Who takes them one after the other reads each chunk once, and the memory holds one
    chunk of each image. After the section nothing of them stays."""
    shape = (1, 2, 4, 500, 600)
    rng, reads = np.random.default_rng(3), []
    values = {
        name: rng.random(shape, np.float32) for name in ("SKY_MODEL", "SKY_RESTORED")
    }
    chunks = [(1,), (1, 1), (n_in_a_chunk,) * (4 // n_in_a_chunk), (500,), (600,)]
    xds = _dataset(
        {name: _counted(image, chunks, reads) for name, image in values.items()}
    )
    n_bytes = 4 * 500 * 600  # of one plane
    monkeypatch.setattr(run_images, "_KEPT_BYTES", 2 * n_bytes)
    images = RunImages(xds, primary_beam_limit=LIMIT)

    def section():
        reads.clear()
        for index, label in enumerate(images.stokes):
            for name, image in values.items():
                plane = images.planes(name, 1, label)
                assert np.array_equal(plane, image[0, 1, index])
        images.release_large_planes()

    most, left = traced_memory(section)
    places = [(0, 1, first, 0, 0) for first in range(0, 4, n_in_a_chunk)]
    assert sorted(reads) == sorted(2 * places)
    # A chunk is copied while it is read, and the test needs a quarter of a plane.
    assert most < (3 * n_in_a_chunk + 0.4) * n_bytes and left < 0.3 * n_bytes


@pytest.mark.parametrize("n_kept, is_kept", [(3, False), (4, True)])
def test_images_of_a_channel(monkeypatch, n_kept, is_kept):
    """They are in memory if a quarter of what is kept holds the planes of one channel,
    else they stay lazily opened."""
    xds = images_of_a_run(6, "IV")
    of_one_channel = xds["SKY_RESIDUAL"].nbytes // 6
    monkeypatch.setattr(run_images, "_KEPT_BYTES", n_kept * of_one_channel)
    images = _images(xds.chunk({"frequency": 3}))
    found = images.images_of(4)
    for name in ("SKY_RESIDUAL", "PRIMARY_BEAM"):
        assert (found[name].chunks is None) == is_kept
        np.testing.assert_array_equal(found[name], xds[name][0, 4])
    level = xds["PRIMARY_BEAM"][0, 4, 0]
    np.testing.assert_array_equal(images.primary_beam(4), level.where(level >= LIMIT))


def _listed(xds, pixels, flux):
    """A list of the point sources ``flux`` in Jy at some ``pixels`` ``(l, m)``."""
    cell = [np.diff(xds[axis].values[:2])[0] for axis in ("l", "m")]
    return flux, sin_pixel_to_celestial_coord(
        np.array([1.0, 0.2]), np.array([SIZE, SIZE]), np.array(cell), np.array(pixels)
    )


@pytest.mark.parametrize("is_stored", [False, True])
def test_model_with_the_listed_point_sources(is_stored):
    """Each part of the model that is read has their flux times the primary beam in the
    pixels nearest to them, as an image in memory and as one in a store, of which no more is
    read. The model of the run stays as it is."""
    xds = images_of_a_run(2)
    rng = np.random.default_rng(3)
    # The first two have the same nearest pixel.
    pixels = np.array([[60.2, 70.4], [59.6, 69.7], [100.0, 20.6]])
    flux = rng.normal(size=(3, 4))
    give_list(xds, [_listed(xds, pixels, flux), _listed(xds, pixels[:1], 2 * flux[:1])])
    stored = xds["SKY_MODEL"].values.copy()
    expected, level = stored[0].copy(), xds["PRIMARY_BEAM"].values[0]
    for channel, sources in enumerate((flux, 2 * flux[:1])):
        for of_source, (row, column) in zip(
            sources, [(60, 70), (60, 70), (100, 21)], strict=False
        ):
            at = (channel, slice(None), row, column)
            expected[at] += of_source * level[at]
    reads = []
    if is_stored:
        chunks = ((1,), (1, 1), (4,), (50, 50, 28), (64, 64))
        xds["SKY_MODEL"] = DIMS, _counted(stored, chunks, reads)
        # A coordinate with chunks of its own.
        velocity = xr.DataArray(np.arange(2.0), dims="frequency").chunk(frequency=2)
        xds = xds.assign_coords(velocity=velocity)
    images = RunImages(xds, primary_beam_limit=LIMIT)
    model = images.images["SKY_MODEL"]
    assert bool(model.chunks) == is_stored
    reads.clear()
    part = model.isel(frequency=1, polarization=slice(1, 3), l=slice(40, 90), m=70)
    np.testing.assert_allclose(part, expected[1, 1:3, 40:90, 70], atol=1e-15)
    assert len(reads) == (2 if is_stored else 0)
    np.testing.assert_allclose(model, expected, atol=1e-15)
    np.testing.assert_array_equal(xds["SKY_MODEL"], stored)
    np.testing.assert_array_equal(images.n_listed_sources, [3, 1])
    np.testing.assert_allclose(
        images.flux_of_listed_sources, [flux[:, 0].sum(), 2 * flux[0, 0]]
    )


def test_rings_at_the_listed_point_sources():
    """Those with a flux in a plane, at most the 100 brightest ones."""
    xds = images_of_a_run(2)
    flux = np.outer(np.geomspace(1.0, 0.1, 110), [1.0, 0.1, 0.0, 0.0])
    flux[3, 1] = 0.0
    pixels = np.random.default_rng(5).uniform(10, SIZE - 10, (110, 2))
    give_list(xds, [_listed(xds, pixels, flux)], max_point_sources=120)
    images = RunImages(xds, primary_beam_limit=LIMIT)
    places = (pixels - SIZE // 2) * [-ARCSEC, ARCSEC]
    name = "point sources that the sky model lists beside its pixels"
    for stokes, expected, number in (
        (None, places, 110),
        ("Q", np.delete(places, 3, axis=0), 109),
    ):
        rings = images.rings(0, stokes)
        assert rings["name_of_rings"] == f"the 100 brightest of the {number} {name}"
        np.testing.assert_allclose(rings["rings"], expected[:100], atol=1e-3 * ARCSEC)
    assert images.rings(0, "V") == images.rings(1) == {}
    without = RunImages(images_of_a_run(1), primary_beam_limit=LIMIT)
    assert without.rings(0) == {}


def test_sources_in_the_order_of_their_brightness_on_the_sky():
    """The image that is not corrected for the primary beam, in which they are sought, has
    another order. A source with more flux than one like the beam is extended."""
    xds = images_of_a_run(
        1,
        "I",
        sources=(
            ((0, 0), (0.03,), WIDTH),
            ((0, 45), (0.04,), WIDTH),  # the primary beam is 0.5
            ((-40, -30), (0.02,), 1.4 * WIDTH),  # twice the flux of one like the beam
        ),
    )
    images = _images(xds)
    found = find_sources(images, 0)
    middle = SIZE // 2
    assert found.places.tolist() == [
        [middle, middle + 45],
        [middle, middle],
        [middle + 40, middle - 30],
    ]
    apparent = images.apparent(0, "I").values
    assert apparent[tuple(found.places[0])] < apparent[tuple(found.places[1])]
    assert [found.regions[tuple(place)] for place in found.places] == [1, 2, 3]
    assert found.is_extended.tolist() == [False, False, True]


def test_flux_of_the_sources_that_is_left_in_the_residual():
    """One fifth of Stokes Q of the first source was not deconvolved, and the model holds
    twice Stokes U of the third."""
    xds = images_of_a_run()
    channel = 1
    level = primary_beam(squared_distance((0, 0)))
    shape = 0.5 ** (squared_distance((0, 0)) / (0.5 * WIDTH) ** 2)
    xds["SKY_RESIDUAL"][0, channel, 1] += 0.2 * 0.1 * shape
    third = 0.5 ** (squared_distance((-30, 34)) / WIDTH**2)
    faint = 0.004 * primary_beam(30**2 + 34**2) * third
    xds["SKY_RESIDUAL"][0, channel, 2] -= faint
    images = _images(xds)
    left = images.left_in_residual(find_sources(images, channel))
    # The region above 5 times the noise and one beam around it.
    radius = 0.5 * WIDTH * np.sqrt(np.log2(1.0 / (5 * NOISE))) + WIDTH
    noise = NOISE * np.sqrt(np.pi * radius**2 / AREA)
    assert left.left[0, 1] == pytest.approx(0.02, abs=5 * noise)
    assert left.flux[0, 1] == pytest.approx(0.1, abs=5 * noise)
    flux = (faint / level).sum() / AREA
    assert left.left[2, 2] == pytest.approx(-flux, abs=5 * left.noise[2, 2])
    # The noise of a flux grows with the root of the number of the beams of its region, and
    # is divided by the primary beam at the source.
    assert left.noise[0] == pytest.approx([noise] * 4, rel=0.05)
    assert left.noise[2, 0] > 2 * left.noise[0, 0]
    part, flux, _ = left.of_planes()
    assert part[1] / flux[1] == pytest.approx(0.2, abs=0.02)
    assert part[2] < -5 * noise and np.abs(part[0] / flux[0]) < 0.01


@pytest.mark.parametrize("beam_width", [WIDTH, 1.0])
def test_largest_residual_of_a_cube(beam_width):
    """Its place, and a limit that noise in so many beams and planes exceeds with a chance
    of 1 %, but never less than 5."""
    xds = images_of_a_run()
    xds["SKY_RESIDUAL"][0, 1, 2, 40, 50] = -20 * NOISE
    beams = xds["BEAM_FIT_PARAMS_SKY_RESTORED"].copy()
    beams[..., :2] = beam_width * ARCSEC
    images = _images(xds.assign(BEAM_FIT_PARAMS_SKY_RESTORED=beams))
    peaks = statistics_of(xds)["sky_residual"]["peak"]
    largest = images.largest_residual(peaks)
    assert largest.times_noise == pytest.approx(20)
    assert largest.brightness == pytest.approx(-20 * NOISE)
    assert (largest.channel, largest.stokes, largest.pixel) == (1, "U", (40, 50))
    assert largest.n_planes == 1
    # Rounded up to the tenth: the largest one with more than 0.01 such places is below.
    n_beams, n_values = 2 * 4 * SIZE**2 / beam_width**2, 2 * 4 * SIZE**2
    level = np.array([largest.limit, largest.limit - 0.1])
    peaks = 16 * np.log(2) * n_beams * level * norm.pdf(level) / (2 * np.pi)
    n_places = np.minimum(peaks, 2 * n_values * norm.sf(level))
    assert n_places[0] <= 0.01 < n_places[1]
    assert largest.limit == {6.0: 5.4, 1.0: 5.4}[beam_width]


@pytest.mark.parametrize(
    "beams, expected",
    [
        # major, minor, position angle in degrees
        ([[6.0, 5.99, 0.0], [6.0, 5.99, 70.0]], True),  # nearly round
        ([[6.0, 4.0, 89.9], [6.0, 4.0, -90.0]], True),  # half a turn
        ([[6.0, 4.0, 10.0], [6.0, 4.0, 20.0]], False),
        ([[6.0, 4.0, 10.0], [6.3, 4.0, 10.0]], False),
        ([[6.0, 4.0, 10.0], [np.nan, np.nan, np.nan]], True),
    ],
)
def test_beams_that_are_the_same(beams, expected):
    xds = images_of_a_run(2, "I")
    beams = np.array(beams) * [ARCSEC, ARCSEC, np.pi / 180.0]
    xds["BEAM_FIT_PARAMS_SKY_RESTORED"][0, :, 0] = beams
    assert _images(xds).beams_are_the_same == expected


@pytest.mark.parametrize(
    "without_residual, is_simulated, expected",
    [("V", True, True), ("V", False, False), ("", True, False), ("IV", True, False)],
)
def test_data_without_noise_of_unknown_weights(
    without_residual, is_simulated, expected
):
    """Simulated data have no noise if the residual of a Stokes plane is 0 at every pixel,
    but not that of all: the scale of colors then begins with the rms of what is left."""
    xds = images_of_a_run(2, "IV")
    for label in without_residual:
        xds["SKY_RESIDUAL"].loc[{"polarization": label}] = 0.0
    images = _images(xds)
    images.is_simulated = is_simulated
    assert images.is_without_noise == expected
    if "I" not in without_residual:
        assert images.noise_of_colors(0, ["I"]) == {
            "noise": pytest.approx(NOISE),
            "has_noise": not expected,
            "noise_name": "the rms of the residual" if expected else "the noise",
        }
    if expected:
        assert images.text_without_noise == "The data were simulated without noise."
        of_nothing = images.noise_of_colors(0, ["V"])
        assert (of_nothing["noise"], of_nothing["has_noise"]) == (None, False)


def test_noise_that_is_not_that_of_the_weights():
    """The planes whose noise is more than 1.3 times that of the weights are told, and those
    whose noise is less than it by this factor. Only the weights of simulated data are known
    to be right."""
    xds = images_of_a_run(3, "IQ")
    ratio = np.array([[2.0, 1.2], [3.0, 1.0], [1.0, 1.5]])

    def texts(noise_of_weights, is_simulated=False):
        images = _images(xds, noise_of_weights=noise_of_weights)
        images.is_simulated = is_simulated
        found = images.text_on_much_noise(), images.text_on_little_noise()
        return [text.replace("\N{NO-BREAK SPACE}", " ") for text in found]

    of_weights = xr.DataArray((NOISE / ratio)[None], dims=DIMS[:3])
    much, little = texts(of_weights)
    assert (
        "Stokes I up to 3 times in channels 0 to 1 (3 to 3.1 GHz); Stokes Q 1.5 times in "
        "channel 2 (3.2 GHz)."
    ) in much
    assert much.endswith("emission or its sidelobes, or the weights are too large.")
    assert texts(of_weights, is_simulated=True)[0].endswith(
        "emission or its sidelobes."
    )
    assert little == ""
    much, little = texts(xr.DataArray((NOISE * ratio)[None], dims=DIMS[:3]))
    assert (
        "Stokes I down to 0.33 times in channels 0 to 1 (3 to 3.1 GHz); Stokes Q 0.67 "
        "times in channel 2 (3.2 GHz)."
    ) in little
    assert much == ""
    assert texts(None) == ["", ""]  # not known
