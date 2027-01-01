"""The images, the noise and the statistics of Taylor terms for the report of a continuum
run, on images whose Taylor terms and whose noise are known."""

import numpy as np
import pytest
import xarray as xr
from xradio.image import make_empty_sky_image

from astroviper.distributed_applications.imaging.reports_generation.taylor_images import (
    INDEX_TIMES_NOISE,
    LARGEST_INDEX_ERROR,
    ContinuumChannels,
    KnownTaylorTerms,
    TaylorNoise,
    continuum_channels,
    spectral_index,
    statistics_of_taylor_images,
    statistics_of_the_deconvolution,
    taylor_images,
    true_spectral_index,
)
from astroviper.distributed_applications.imaging.reports_generation.taylor_term_report import (
    index_columns,
)
from astroviper.distributed_applications.reports.figure_style import part_text
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
)
from astroviper.processing_functions.image_analysis import plane_statistics
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    add_simulated_point_sources,
)
from astroviper.utils.io.image_store import write_zarr_image_store

ARCSEC = np.pi / (180 * 3600)
N_L, N_M = 160, 140
CELL = 9.0 * ARCSEC
L = -CELL * (np.arange(N_L) - N_L // 2)
M = CELL * (np.arange(N_M) - N_M // 2)
NU0 = 3e9
FREQUENCY = np.linspace(2.2e9, 3.6e9, 5)
X = FREQUENCY / NU0 - 1.0
WEIGHTS = np.array([3.0, 1.0, 4.0, 2.0, 2.0])
LIMIT = 0.2
IMAGE_PARAMS = {
    "primary_beam_model": "airy",
    "list_dish_diameters": [25.0],
    "list_blockage_diameters": [2.36],
    "reference_frequency": NU0,
    "n_taylor_terms": 2,
    "frequency_coords": FREQUENCY,
}
TERMS = ("time", "taylor_term", "polarization", "l", "m")


def _channels(mode="mvc", approximation="local_beam_moments", are_recorded=True):
    """Channels with the noise ``1 / sqrt(weight)``, that of natural weights."""
    weights = np.stack([WEIGHTS, 2.0 * WEIGHTS], axis=1)
    return ContinuumChannels(
        FREQUENCY,
        weights,
        1e-3 / np.sqrt(weights),
        are_recorded,
        mode,
        approximation,
        IMAGE_PARAMS,
    )


def _image(residual, primary_beam):
    """A continuum image as a run returns it. Its point spread functions have the moments
    of WEIGHTS in their centre."""
    moments = np.array([(WEIGHTS * X**k).sum() for k in range(3)]) / WEIGHTS.sum()
    psf = np.zeros((1, 3, 2, N_L, N_M))
    psf[0, :, :, N_L // 2, N_M // 2] = moments[:, None]
    beam = [60 * ARCSEC, 50 * ARCSEC, 0.3]
    return xr.Dataset(
        {
            "SKY_RESIDUAL": (TERMS, residual[None]),
            "SKY_RESTORED_FLAT_NOISE": (TERMS, 1.0 + residual[None]),
            "SKY_MODEL": (TERMS, np.zeros_like(residual[None])),
            "POINT_SPREAD_FUNCTION": (("time", "psf_taylor_order", *TERMS[2:]), psf),
            "PRIMARY_BEAM": (
                ("time", "frequency", *TERMS[2:]),
                np.broadcast_to(primary_beam, (1, 1, 2, N_L, N_M)).copy(),
            ),
            "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION": (
                ("time", "polarization", "beam_params"),
                np.broadcast_to(beam, (1, 2, 3)).copy(),
            ),
        },
        coords={
            "time": [0.0],
            "taylor_term": [0, 1],
            "psf_taylor_order": [0, 1, 2],
            "polarization": ["I", "V"],
            "l": L,
            "m": M,
            "frequency": [NU0],
        },
    )


@pytest.fixture(scope="module")
def noise_terms():
    """The Taylor terms of an image of nothing but noise: ``{convention: (terms [taylor_term,
    l, m], mean primary beam)}`` with a fit at each pixel, as MVC does it with the primary
    beams, and with one fit for the whole image."""
    rng = np.random.default_rng(17)
    noise = 1e-3 / np.sqrt(WEIGHTS)
    planes = noise[:, None, None] * rng.standard_normal((len(WEIGHTS), N_L, N_M))
    beams = _channels().primary_beam(np.hypot(L[:, None], M).ravel())
    beams = beams.reshape(len(WEIGHTS), N_L, N_M)
    mean_beam = np.tensordot(WEIGHTS / WEIGHTS.sum(), beams, axes=1)
    powers = X[None, :] ** np.arange(2)[:, None]

    def fit(weights, planes):
        """The weighted least-squares fit of the terms at each pixel."""
        normal = np.einsum("nxy,in,jn->xyij", weights, powers, powers)
        right = np.einsum("nxy,in,nxy->xyi", weights, powers, planes)
        return np.linalg.solve(normal, right[..., None])[..., 0].transpose(2, 0, 1)

    # The image of a channel is its beam times the sky, plus the noise.
    of_the_sky = fit(WEIGHTS[:, None, None] * beams**2, planes / beams)
    flat = fit(np.broadcast_to(WEIGHTS[:, None, None], planes.shape), planes)
    return {"local": (mean_beam * of_the_sky, mean_beam), "flat": (flat, mean_beam)}


def _dataset(terms, primary_beam):
    """The images of a report with these terms in Stokes I, and with twice their values and
    another weight in Stokes V."""
    residual = np.stack([terms, 2.0 * terms], axis=1)
    images = _image(residual, primary_beam)[["SKY_RESIDUAL"]]
    images["PRIMARY_BEAM"] = (TERMS[2:], np.broadcast_to(primary_beam, (2, N_L, N_M)))
    return images


@pytest.mark.parametrize("kind", ["local", "flat"])
def test_noise_against_images_of_noise(noise_terms, kind):
    """The noise of the terms and its change with the place against noise images whose
    terms are fitted here; it is flat once divided by what the class gives."""
    terms, primary_beam = noise_terms[kind]
    approximation = {"local": "local_beam_moments", "flat": "channel_psf"}[kind]
    noise = TaylorNoise(
        _dataset(terms, primary_beam), _channels("mvc", approximation), LIMIT
    )
    inside = primary_beam > LIMIT
    # In the centre: the covariance of the fit with the weights 1 / noise**2
    normal = [[(WEIGHTS * X ** (i + j)).sum() for j in range(2)] for i in range(2)]
    expected = 1e-3 * np.sqrt(np.diag(np.linalg.inv(normal)))
    np.testing.assert_allclose(noise.levels[0, :, 0], expected, rtol=0.03)
    np.testing.assert_allclose(noise.levels[0, :, 1], 2 * expected, rtol=0.03)
    np.testing.assert_allclose(
        np.sqrt(np.diagonal(noise.calculated[0])), expected, rtol=1e-9
    )
    edges = np.quantile(primary_beam[inside], np.linspace(0, 1, 6))
    for term in range(2):
        flat = noise.flat_residual(term, 0)
        assert np.isfinite(flat).sum() == inside.sum() and np.isnan(flat[~inside]).all()
        apparent = noise.covariance(term, term, ["I"], corrected=False)
        corrected = noise.covariance(term, term, ["I"], corrected=True)
        if kind == "flat":
            assert np.ndim(apparent) == 0 or np.ptp(apparent[inside]) < 1e-12
        np.testing.assert_allclose(
            corrected[inside],
            np.broadcast_to(apparent, inside.shape)[inside] / primary_beam[inside] ** 2,
            rtol=1e-9,
        )
        for low, high in zip(edges[:-1], edges[1:], strict=True):
            ring = (primary_beam > low) & (primary_beam <= high) & inside
            assert ring.sum() > 1000
            np.testing.assert_allclose(flat[ring].std(), expected[term], rtol=0.05)
            np.testing.assert_allclose(
                terms[term][ring].std(),
                np.sqrt(np.broadcast_to(apparent, inside.shape)[ring].mean()),
                rtol=0.05,
            )


def test_the_noise_of_an_mvc_image_grows_away_from_the_centre(noise_terms):
    """At the edge the upper channels see little of the sky: Taylor term 1 of the image
    that is not corrected is noisier there than in the centre."""
    terms, primary_beam = noise_terms["local"]
    noise = TaylorNoise(_dataset(terms, primary_beam), _channels(), LIMIT)
    covariance = noise.covariance(1, 1, ["I"], corrected=False)
    centre = covariance[N_L // 2, N_M // 2]
    edge = np.nanmax(covariance)
    assert edge > 1.3 * centre


def test_images_of_a_run_as_a_report_takes_them(noise_terms):
    """The names of a cube's images, one primary beam and one beam for all terms, and the
    residual that the restored image holds: the solution of the equations of the terms,
    whose right-hand sides the run writes."""
    terms, primary_beam = noise_terms["flat"]
    moments = np.array([(WEIGHTS * X**k).sum() for k in range(3)]) / WEIGHTS.sum()
    hessian = np.array([[moments[0], moments[1]], [moments[1], moments[2]]])
    right_hand_sides = np.tensordot(hessian, terms, axes=1)
    image = _image(np.stack([right_hand_sides] * 2, axis=1), primary_beam)
    for mode in ("mvc", "mfs"):
        images = taylor_images(image, "mtmfs", LIMIT, mode)
        assert set(images) == {
            "SKY_RESIDUAL",
            "SKY_RESTORED",
            "SKY_MODEL",
            "PRIMARY_BEAM",
            "POINT_SPREAD_FUNCTION",
            "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
        }
        assert images["PRIMARY_BEAM"].dims == ("time", "polarization", "l", "m")
        assert images["POINT_SPREAD_FUNCTION"].dims == images["PRIMARY_BEAM"].dims
        beams = images["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"]
        assert beams.dims == ("time", "polarization", "beam_params_label")
        assert float(images["frequency"]) == NU0
        has_value = np.isfinite(images["SKY_RESIDUAL"].values[0, 0, 0])
        inside = primary_beam > LIMIT if mode == "mvc" else np.ones_like(has_value)
        np.testing.assert_array_equal(has_value, inside)
        found = images["SKY_RESIDUAL"].values[0, :, 1]
        np.testing.assert_allclose(found[:, inside], terms[:, inside], rtol=1e-9)
    # Without the point spread function the residual is not known.
    images = taylor_images(
        image.drop_vars("POINT_SPREAD_FUNCTION"), "mtmfs", LIMIT, "mfs"
    )
    assert "SKY_RESIDUAL" not in images


def test_channels_of_a_run(noise_terms):
    """The weights that the run recorded; else those with the moments of the point spread
    functions, which give the same terms of the noise."""
    image = _image(np.zeros((2, 2, N_L, N_M)), noise_terms["flat"][1])
    recorded = xr.Dataset(
        {
            "SUM_OF_WEIGHTS": (("polarization", "frequency"), [2 * WEIGHTS, WEIGHTS]),
            "SENSITIVITY": (("polarization", "frequency"), np.full((2, 5), 0.01)),
        },
        coords={"polarization": ["V", "I"], "frequency": FREQUENCY},
    )
    parameters = {"continuum_mode": "mfs"}
    channels = continuum_channels(
        {"weight_statistics": recorded}, parameters, IMAGE_PARAMS, image
    )
    assert channels.are_recorded and not channels.fits_each_pixel
    np.testing.assert_array_equal(channels.weights, np.outer(WEIGHTS, [1, 2]))
    np.testing.assert_allclose(channels.x, X)
    assert channels.has_weight.all()
    flagged = np.where(np.arange(5)[:, None] == 3, 0.0, channels.weights)
    of_flagged = channels._replace(weights=flagged)
    assert of_flagged.has_weight.tolist() == [True, True, True, False, True]
    channels = continuum_channels({}, {}, IMAGE_PARAMS, image)
    assert not channels.are_recorded and channels.fits_each_pixel
    for order in range(3):
        np.testing.assert_allclose(
            (channels.weights[:, 1] * X**order).sum(),
            (WEIGHTS * X**order).sum() / WEIGHTS.sum(),
            atol=1e-12,
        )


def test_statistics_of_the_terms_and_of_the_deconvolution(noise_terms, monkeypatch):
    """Those of the terms have the axis of the terms, those of the deconvolution are of the
    image that the run writes for Taylor term 0. An image is read one plane after the other,
    as the planes of a large one do not fit into the memory together."""
    n_planes, of_planes = [], plane_statistics.calculate_plane_statistics

    def record(img_xds, *args, **options):
        sizes = img_xds.sizes
        n_planes.append(sizes["time"] * sizes["frequency"] * sizes["polarization"])
        return of_planes(img_xds, *args, **options)

    monkeypatch.setattr(plane_statistics, "calculate_plane_statistics", record)
    terms, primary_beam = noise_terms["flat"]
    image = _image(np.stack([terms, 3 * terms], axis=1), primary_beam)
    inside = primary_beam > LIMIT
    images = taylor_images(image, "mtmfs", LIMIT, "mvc")
    channels = _channels("mvc", "channel_psf")
    noise = TaylorNoise(images, channels, LIMIT)
    statistics = statistics_of_taylor_images(images, LIMIT, noise)
    assert set(statistics) == {"sky_restored", "sky_residual", "sky_model"}
    residual = statistics["sky_residual"]
    assert residual["max"].dims == ("time", "taylor_term", "polarization")
    assert residual["taylor_term"].values.tolist() == [0, 1]
    np.testing.assert_allclose(
        residual["max"][0],
        images["SKY_RESIDUAL"][0].values[..., inside].max(axis=-1),
        rtol=1e-6,
    )
    np.testing.assert_array_equal(residual["mad_sigma"], noise.levels)
    np.testing.assert_allclose(
        residual["sensitivity"][0, :, 1], np.sqrt(np.diagonal(noise.calculated[1]))
    )
    assert statistics_of_taylor_images(images.drop_vars(list(images)), LIMIT) == {}

    of_the_run = statistics_of_the_deconvolution(image, LIMIT, "mvc")
    assert n_planes == [1] * (2 * 2 + 2)
    assert set(of_the_run) == {"sky_residual"}
    smallest = of_the_run["sky_residual"]["min"]
    assert dict(smallest.sizes) == {"time": 1, "frequency": 1, "polarization": 2}
    assert float(smallest["frequency"][0]) == NU0
    np.testing.assert_allclose(
        smallest[0, 0], np.array([1, 3]) * terms[0][inside].min(), rtol=1e-6
    )


@pytest.mark.parametrize("size", [(200, 180), (120, 100)])
def test_known_sky_of_one_plane_with_other_pixels(tmp_path, size):
    """A true sky with one plane for all frequencies, and more or fewer pixels than the
    image: its term 0 is the sky, its term 1 is 0. The errors that are put into the image
    are found, both as parts of the peak of term 0, and nothing beside a pixel that is not
    finite."""
    beam, sources = 6 * CELL, {(0, 0): 1.0, (20, -30): 0.5, (-35, 10): 0.25}
    known = make_empty_sky_image(
        phase_center=np.array([1.0, 0.2]),
        image_size=list(size),
        cell_size=np.array([-CELL, CELL]),
        frequency_coords=np.array([NU0]),
        pol_coords=["I", "V"],
        time_coords=[0],
        do_sky_coords=False,
    )
    sky = np.zeros((1, 1, 2, *size))
    primary_beam = 0.5 ** ((L[:, None] ** 2 + M**2) / (45 * CELL) ** 2)
    terms = np.zeros((2, 2, N_L, N_M))
    for (east, north), flux in sources.items():
        sky[0, 0, 0, size[0] // 2 - east, size[1] // 2 + north] = flux
        pixel = (N_L // 2 - east, N_M // 2 + north)
        distance = np.hypot(L[:, None] - L[pixel[0]], M - M[pixel[1]]) / beam
        shape = np.exp(-4 * np.log(2) * distance**2)
        terms[0, 0] += flux * primary_beam[pixel] * shape
    # Beside the second source, whose own flux is known.
    unknown = np.array([-24, -30])
    sky[(0, 0, 1, *(np.array(size) // 2 + unknown))] = np.nan
    known["SKY"] = (("time", "frequency", *TERMS[2:]), sky)
    path = write_zarr_image_store(known, str(tmp_path / "sky.img.zarr"))
    terms[0, 0, 70, 60] += 0.01
    terms[1, 1, 75, 90] -= 0.03
    image = _image(np.zeros_like(terms), primary_beam)
    image["SKY_RESTORED_FLAT_NOISE"] = (TERMS, terms[None])
    image["BEAM_FIT_PARAMS_SKY_RESTORED"] = (
        ("time", "polarization", "beam_params_label"),
        np.broadcast_to([beam, beam, 0.0], (1, 2, 3)).copy(),
    )
    comparison = KnownTaylorTerms(
        taylor_images(image, "hogbom", LIMIT, "mvc"),
        path,
        _channels(),
        primary_beam_limit=LIMIT,
        fft_backend="scipy",
        processing_function_threads=1,
    )
    np.testing.assert_allclose(
        comparison.statistics["LARGEST_ERROR"].values,
        [[0.01, 0.0], [0.0, 0.03]],
        atol=1e-9,
    )
    compared = comparison.compare(0)["COMPARED"].values.sum()
    inside = primary_beam >= LIMIT
    l_pixel, m_pixel = np.indices(inside.shape)
    distance = np.hypot(
        l_pixel - N_L // 2 - unknown[0], m_pixel - N_M // 2 - unknown[1]
    )
    inside &= distance > beam / CELL * (1 + 1e-9)
    if size[0] < N_L:
        inside[: N_L // 2 - size[0] // 2] = inside[N_L // 2 + size[0] // 2 :] = False
        inside[:, : N_M // 2 - size[1] // 2] = False
        inside[:, N_M // 2 + size[1] // 2 :] = False
    assert compared == inside.sum()


@pytest.mark.parametrize("mode", ["mvc", "mfs"])
def test_known_point_sources_between_the_pixels(tmp_path, mode):
    """Their terms are fitted at their exact places, with the primary beams of the channels
    there: a perfect image of them has no error, and the note tells what two terms leave of
    a power law."""
    offsets = np.array([[0.5, 0.5], [31.4, -20.7], [-28.0, 40.2]])
    flux, beam = np.array([1.0, 0.5, 0.25]), 6 * CELL
    spectrum = (FREQUENCY / NU0) ** -0.7
    known = make_empty_sky_image(
        phase_center=np.array([1.0, 0.2]),
        image_size=[N_L, N_M],
        cell_size=np.array([-CELL, CELL]),
        frequency_coords=FREQUENCY,
        pol_coords=["I", "V"],
        time_coords=[0],
        do_sky_coords=False,
    )
    listed = np.zeros((len(FREQUENCY), 2, len(flux)))
    listed[:, 0] = np.outer(spectrum, flux)
    sky = np.zeros((1, len(FREQUENCY), 2, N_L, N_M))
    primary_beam = 0.5 ** ((L[:, None] ** 2 + M**2) / (45 * CELL) ** 2)
    terms, first_terms, left = np.zeros((2, 2, N_L, N_M)), [], []
    channels = _channels(mode)
    beams = channels.primary_beam(CELL * np.hypot(*offsets.T))
    for k, (east, north) in enumerate(offsets * CELL):
        pixel = np.array([N_L // 2 - east / CELL, N_M // 2 + north / CELL])
        # The first one of two pixels at the same distance.
        l_pixel, m_pixel = np.ceil(np.round(pixel, 6) - 0.5).astype(int)
        sky[0, :, :, l_pixel, m_pixel] = listed[..., k]
        # MVC fits the sky with the weights of the primary beams, and its image has one
        # primary beam; MFS fits the sky times the primary beams.
        weights, values, level = WEIGHTS * beams[:, k] ** 2, spectrum, 1.0
        if mode == "mfs":
            weights, values = WEIGHTS, spectrum * beams[:, k]
        else:
            level = 0.5 ** ((east**2 + north**2) / (45 * CELL) ** 2)
        of_source = np.polyfit(X, values, 1, w=np.sqrt(weights))[::-1]
        rest = values - of_source[0] - of_source[1] * X
        left.append(flux[k] * np.sqrt(np.average(rest**2, weights=weights)))
        shape = np.exp(
            -4 * np.log(2) * ((L[:, None] - east) ** 2 + (M - north) ** 2) / beam**2
        )
        terms[:, 0] += flux[k] * level * np.multiply.outer(of_source, shape)
        first_terms.append(flux[k] * of_source[0])
    known["SKY"] = (("time", "frequency", *TERMS[2:]), sky)
    known.attrs["data_groups"] = {"base": {"sky": "SKY"}}
    places = inverse_sin_project(np.array([1.0, 0.2]), offsets * CELL)
    add_simulated_point_sources(known, listed, places)
    image = _image(np.zeros_like(terms), primary_beam)
    image["SKY_RESTORED_FLAT_NOISE"] = (TERMS, terms[None])
    image["BEAM_FIT_PARAMS_SKY_RESTORED"] = (
        ("time", "polarization", "beam_params_label"),
        np.broadcast_to([beam, beam, 0.0], (1, 2, 3)).copy(),
    )

    def comparison_with(known, name):
        return KnownTaylorTerms(
            taylor_images(image, "hogbom", LIMIT, mode),
            write_zarr_image_store(known, str(tmp_path / name)),
            channels,
            primary_beam_limit=LIMIT,
            fft_backend="scipy",
            processing_function_threads=1,
        )

    comparison = comparison_with(known, "sky.img.zarr")
    assert comparison.statistics["LARGEST_ERROR"].max() < 1e-6
    part = max(left) / max(first_terms)
    (note,) = comparison.notes
    assert f"leave at most {part_text(part)} of its brightest pixel" in note
    known["POINT_SOURCE_RA_DEC"][0, 3, 1, 1] += CELL
    comparison = comparison_with(known, "moving.img.zarr")
    assert comparison.statistics is None
    (note,) = comparison.notes
    assert "sources of the true sky have other places in other channels" in note


def test_spectral_index_and_where_it_is_told(noise_terms):
    """The index and its error against the scatter of an image with one brightness and one
    index at all pixels. A faint source has no index, nor a source in channels that lie
    close together."""
    terms, primary_beam = noise_terms["flat"]
    channels = _channels("mvc", "channel_psf")
    noise = TaylorNoise(_dataset(terms, primary_beam), channels, LIMIT)
    level = float(noise.levels[0, 0, 0])
    inside = primary_beam > LIMIT

    def index_of(brightness, alpha, terms, noise, pixels=(slice(None),) * 2):
        both = [brightness + terms[0], alpha * brightness + terms[1]]
        return spectral_index(
            [plane[pixels] for plane in both], noise, "I", False, pixels
        )

    index = index_of(40 * level, -0.8, terms, noise)
    assert index.why_unknown == ""
    # The slope of a straight line through the brightness at the five channels.
    of_channels = np.stack(
        [
            40 * level + terms[0] + x * (terms[1] - 32 * level)
            for x in (FREQUENCY - NU0) / NU0
        ]
    )
    expected = np.polyfit(
        np.log(FREQUENCY), np.log(of_channels.reshape(len(FREQUENCY), -1)), 1
    )[0].reshape(terms[0].shape)
    np.testing.assert_allclose(index.value, expected)
    np.testing.assert_allclose(
        index.value[inside].std(), np.median(index.error[inside]), rtol=0.05
    )
    pixels = (slice(10, 20), slice(5, 30))
    part = index_of(40 * level, -0.8, terms, noise, pixels)
    np.testing.assert_array_equal(part.value, index.value[pixels])
    np.testing.assert_array_equal(part.error, index.error[pixels])
    value, error = (plane[N_L // 2, N_M // 2] for plane in (index.value, index.error))
    ((cell,),) = index_columns(index, [[N_L // 2, N_M // 2]]).values()
    found = [
        float(x)
        for x in cell.replace("\N{MINUS SIGN}", "-").split(" \N{PLUS-MINUS SIGN} ")
    ]
    np.testing.assert_allclose(found, [value, error], atol=0.1 * error)

    faint = index_of(0.5 * INDEX_TIMES_NOISE * level, 1.0, terms, noise)
    assert np.isnan(faint.value).all() and np.isnan(faint.error).all()
    assert faint.why_unknown == "No source is bright enough for a spectral index."

    # A band 1000 times narrower has a noise of term 1 that is 1000 times larger.
    narrow = terms * np.array([1.0, 1000.0])[:, None, None]
    channels = channels._replace(frequency=NU0 + 1e-3 * (FREQUENCY - NU0))
    noise = TaylorNoise(_dataset(narrow, primary_beam), channels, LIMIT)
    unknown = index_of(40 * level, -0.8, narrow, noise)
    assert 1000 * np.median(index.error) > LARGEST_INDEX_ERROR
    assert np.isnan(unknown.value).all()
    assert "too close together" in unknown.why_unknown
    assert "they cover 0.047\N{NO-BREAK SPACE}% of the reference" in unknown.why_unknown
    assert index_columns(unknown, [[3, 4]]) == {"spectral index": ["not known"]}


@pytest.mark.parametrize("has_polynomial", [True, False])
def test_spectral_index_of_an_mfs_image_away_from_the_centre(
    noise_terms, has_polynomial
):
    """The primary beam falls with the frequency, which steepens the spectrum of a source
    off the centre. In an image that is not corrected for the primary beam the index of the
    sky comes from the terms divided by those of the beam, that of the known sky, too;
    without these it is called what it is."""
    alpha = -0.7
    beams = _channels().primary_beam(np.hypot(L[:, None], M).ravel())
    powers = X[None, :] ** np.arange(2)[:, None]
    fit = np.linalg.solve((WEIGHTS * powers) @ powers.T, WEIGHTS * powers)
    of_beam, of_sky = (
        (fit @ planes).reshape(2, N_L, N_M)
        for planes in (beams, beams * (1.0 + alpha * X)[:, None])
    )
    residual, primary_beam = noise_terms["flat"]
    images = _dataset(1e-3 * residual, primary_beam)
    if has_polynomial:
        both = np.broadcast_to(of_beam[None, :, None], (1, 2, 2, N_L, N_M))
        images["PRIMARY_BEAM_TAYLOR"] = (TERMS, both.copy())
    noise = TaylorNoise(images, _channels("mfs"), LIMIT)
    index = spectral_index(list(of_sky), noise, "I", False)
    assert index.is_of_sky == has_polynomial
    pixel = np.unravel_index(np.argmin(np.abs(primary_beam - 0.79)), (N_L, N_M))
    true = true_spectral_index(of_sky[(..., *pixel)], noise, False, pixel)
    np.testing.assert_allclose(true, index.value[pixel], rtol=1e-12)

    def slope(brightness):
        return np.polyfit(np.log(FREQUENCY), np.log(brightness), 1)[0]

    in_the_sky = slope(1.0 + alpha * X)
    if has_polynomial:
        assert index.value[pixel] == pytest.approx(in_the_sky, abs=0.02)
        assert index.name == "spectral index"
    else:
        steeper = slope(beams.reshape(-1, N_L, N_M)[(slice(None), *pixel)])
        assert steeper < -0.4
        assert index.value[pixel] == pytest.approx(in_the_sky + steeper, abs=0.05)
        assert index.name == "spectral index of the sky times the primary beam"
