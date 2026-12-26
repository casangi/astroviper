"""Unit tests for astroviper.distributed_applications.imaging.reports_generation.restored_noise.

The noise at a larger beam is compared with an integral over the uv plane, and in the
reports of whole runs with the scatter of the pixels of the restored image."""

import dask
import numpy as np
import pytest
import xarray as xr
from xradio.measurement_set import open_processing_set

import astroviper.distributed_applications as distributed_applications
from astroviper.distributed_applications.imaging.reports_generation.known_sky_report import (
    KnownSkyComparison,
)
from astroviper.distributed_applications.imaging.reports_generation.restored_noise import (
    RestoredNoise,
    with_fitted_beams,
)
from astroviper.distributed_applications.imaging.reports_generation.run_images import (
    RunImages,
)
from astroviper.utils.io.image_store import write_zarr_image_store
from tests.utils.reports import html_tables

ARCSEC = np.pi / (180 * 3600)
CENTER = np.radians([150.0, 30.0])
DIMS = ("time", "frequency", "polarization", "l", "m")
FFT = {"fft_backend": "scipy", "processing_function_threads": 1}

# --------------------------------------------------------------------------------------
# Noise with a known spectrum
# --------------------------------------------------------------------------------------

SIZE = (600, 512)
NOISE = 2e-5
# [major, minor, position angle] in pixels and rad, of the residual and of the restored
# image.
FITTED = np.array([7.0, 4.5, 0.4])
TARGET = np.array([11.0, 7.5, 0.7])
# The factor of the noise of Stokes V.
OF_V = 3.0


def _in_radians(beam):
    return np.array([beam[0] * ARCSEC, beam[1] * ARCSEC, beam[2]])


def _covariance(beam):
    """That of a Gaussian beam in square pixels, for the axes l and m of an image, of
    which the first one runs to the west."""
    along = np.array([-np.sin(beam[2]), np.cos(beam[2])])
    across = np.array([np.cos(beam[2]), np.sin(beam[2])])
    major, minor = beam[:2] ** 2 / (8.0 * np.log(2.0))
    return major * np.outer(along, along) + minor * np.outer(across, across)


def _noise(random):
    """Noise as in the image of data with natural weights: its correlation is the point
    spread function, here the beam ``FITTED``."""
    frequency = np.meshgrid(*map(np.fft.fftfreq, SIZE), indexing="ij")
    exponent = np.einsum("i...,ij,j...", frequency, _covariance(FITTED), frequency)
    transfer = np.exp(-(np.pi**2) * exponent)
    white = np.fft.fft2(random.normal(size=SIZE))
    return NOISE * np.fft.ifft2(white * transfer).real / np.sqrt(np.mean(transfer**2))


def _noise_at_target():
    """The integral of the spectrum of this noise after the change of the beam. With the
    covariances F and T of both beams the spectrum is ``exp(-2 pi**2 f F f)``, and the
    change multiplies the amplitudes by ``(area T / area F) exp(-2 pi**2 f (T - F) f)``."""
    fitted, target = _covariance(FITTED), _covariance(TARGET)
    of_fitted, of_target, of_both = map(
        np.linalg.det, (fitted, target, 2 * target - fitted)
    )
    return NOISE * np.sqrt(of_target / of_fitted) * (of_fitted / of_both) ** 0.25


def _empty(n_channels):
    from xradio.image import make_empty_sky_image

    return make_empty_sky_image(
        phase_center=CENTER,
        image_size=list(SIZE),
        cell_size=np.array([-ARCSEC, ARCSEC]),
        frequency_coords=3e9 + 1e8 * np.arange(n_channels),
        pol_coords=["I", "V"],
        time_coords=[0],
        direction_reference="icrs",
        do_sky_coords=False,
    )


@pytest.fixture(scope="module")
def images_of_noise():
    """Channel 0 has the beam ``FITTED``. The others keep their residual in the restored
    image: channel 1 has the restoring beam itself, channel 2 a beam that is longer, and
    channel 3 has no fit."""
    longer = np.array([20.0, 5.0, 0.0])
    beams = [FITTED, TARGET, longer, np.full(3, np.nan)]
    random = np.random.default_rng(8)
    xds = _empty(len(beams))
    noise = [[_noise(random), OF_V * _noise(random)] for _ in beams]
    xds["SKY_RESIDUAL"] = (DIMS, np.array(noise)[None])
    xds["SKY_RESTORED"] = xds["SKY_RESIDUAL"]
    offset = [np.arange(n) - n // 2 for n in SIZE]
    level = 0.5 ** ((offset[0][:, None] ** 2 + offset[1][None, :] ** 2) / 200.0**2)
    shape = xds["SKY_RESIDUAL"].shape
    xds["PRIMARY_BEAM"] = (DIMS, np.broadcast_to(level, shape))
    for name, of_channel in (
        ("BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION", beams),
        ("BEAM_FIT_PARAMS_SKY_RESTORED", [TARGET] * len(beams)),
    ):
        values = np.array([_in_radians(beam) for beam in of_channel])[None, :, None]
        xds[name] = (
            (*DIMS[:3], "beam_params_label"),
            np.broadcast_to(values, (*shape[:3], 3)),
        )
    return xds


def _images(xds, known_sky=None):
    """The images as a report has them, with the noise that the run recorded."""
    levels = np.broadcast_to([NOISE, OF_V * NOISE], (1, xds.sizes["frequency"], 2))
    options = {
        "primary_beam_limit": 0.2,
        "noise": xr.DataArray(
            levels, dims=DIMS[:3], coords={"polarization": ["I", "V"]}
        ),
        "restored_noise": RestoredNoise(xds, _in_radians(TARGET), **FFT),
    }
    if known_sky is None:
        return RunImages(xds, **options)
    return KnownSkyComparison(xds, known_sky, **options, **FFT)


def test_noise_at_a_larger_beam(images_of_noise):
    """Against the integral of the spectrum of the noise; a channel that keeps its
    residual in the restored image has one noise."""
    before = images_of_noise["SKY_RESIDUAL"].copy(deep=True)
    images = _images(images_of_noise)
    expected = _noise_at_target()
    assert expected > 1.2 * NOISE
    assert images.noise_of_restored(0, ["I"]) == pytest.approx(expected, rel=0.03)
    assert images.noise_of_restored(0, ["V"]) == pytest.approx(
        OF_V * expected, rel=0.03
    )
    assert [images.has_own_noise(channel) for channel in range(4)] == [1, 0, 0, 0]
    for channel in (1, 2, 3):
        assert images.noise_of_restored(channel, ["V"]) == OF_V * NOISE
    # The noise of the residual is what the run recorded.
    assert images.noise_of_residual(0, ["V"]) == OF_V * NOISE
    assert not any(images.why_noise_is_unknown(channel) for channel in range(4))
    # On the sky at the half power of the primary beam, 200 pixels from the centre.
    (on_sky,) = images.noise_on_the_sky(0, "I", [(SIZE[0] // 2, SIZE[1] // 2 + 200)])
    assert on_sky == pytest.approx(2.0 * expected, rel=0.03)
    # The restoration got copies.
    xr.testing.assert_identical(images_of_noise["SKY_RESIDUAL"], before)


@pytest.mark.parametrize(
    "name, missing, channels",
    [
        ("SKY_RESIDUAL", "the residual (sky_residual)", [0]),
        (
            "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
            "the point spread function (point_spread_function) or its beam fits",
            [0, 1, 2, 3],
        ),
    ],
)
def test_noise_that_the_images_do_not_tell(images_of_noise, name, missing, channels):
    """Then the image has no errors, and a text tells why."""
    images = _images(images_of_noise.drop_vars(name))
    for channel in range(4):
        why = images.why_noise_is_unknown(channel)
        assert (channel in channels) == (missing in why)
        assert not images.has_own_noise(channel)
        noise = images.noise_of_restored(channel, ["I"])
        assert np.isnan(noise) if channel in channels else noise == NOISE
        # That of the residual tells what is faint.
        assert np.min(images.depth_of(channel, ["I"])) == NOISE
    # Without the noise of the residual there are no errors to tell of.
    images.noise = None
    assert not images.why_noise_is_unknown(0)


def test_noise_of_a_flux(images_of_noise, tmp_path):
    """The change of the beam keeps the flux, and so its noise: that of the residual times
    the root of the number of its beams in the region. The scatter of the flux in many
    regions is a little smaller, because beams at the edge lie only partly in a region."""
    xds = images_of_noise.isel(frequency=[0])
    noise = RestoredNoise(xds, _in_radians(TARGET), **FFT)
    at_target = np.stack([noise.residual(0, index) for index in range(2)])
    xds = xds.assign(SKY_RESTORED=(DIMS, at_target[None, None]))
    known = _empty(1)
    known["SKY"] = (DIMS, np.zeros((1, 1, 2, *SIZE)))
    known["SKY"][..., SIZE[0] // 2, SIZE[1] // 2] = 1.0
    path = str(tmp_path / "known.img.zarr")
    write_zarr_image_store(known, path)
    comparison = _images(xds, path)
    n = 50  # pixels of a side of a region
    region = {"l": slice(0, n), "m": slice(0, n)}
    compared = xr.DataArray(np.ones((n, n), bool), dims=("l", "m"))
    told = comparison._noise_of_flux(0, ["I"], region, compared)
    area_fitted, area_target = (
        np.pi / (4.0 * np.log(2.0)) * beam[0] * beam[1] for beam in (FITTED, TARGET)
    )
    assert told == pytest.approx(NOISE * n / np.sqrt(area_fitted))
    n_l, n_m = (length // n for length in SIZE)
    fluxes = at_target[0, : n_l * n, : n_m * n].reshape(n_l, n, n_m, n).sum((1, 3))
    assert told == pytest.approx(np.std(fluxes / area_target), rel=0.2)


# --------------------------------------------------------------------------------------
# Whole runs
# --------------------------------------------------------------------------------------

IMAGE_SIZE = (100, 90)
CELL = np.array([-10.0, 10.0]) * ARCSEC
FREQUENCY = 2.4e9 + 0.4e9 * np.arange(4)
# Pixels to the east and to the north of the centre, I at 3 GHz in Jy and the spectral
# index. The primary beam is 1 at the first source and about 0.6 at the other one.
SOURCES = (((0, 0), 1.0, 0.0), ((-30, 24), 0.6, -0.8))
RESTORING_BEAM = [50.0 * ARCSEC, 44.0 * ARCSEC, 0.0]


@pytest.fixture(scope="module")
def field(tmp_path_factory):
    """The path of the visibilities of two sources with noise, whose weights are
    1 / sigma**2."""
    from astroviper.processing_functions.antenna_beams.beam_models import (
        airy_disk_diameters,
        airy_disk_model,
    )
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        sin_pixel_to_celestial_coord,
    )
    from astroviper.processing_functions.simulation.telescope_layout import (
        read_telescope_layout,
    )

    path = str(tmp_path_factory.mktemp("restored_noise") / "field.ps.zarr")
    antenna_xds = read_telescope_layout("vla.d", polarization_type=["R", "L"])
    dish, blockage = airy_disk_diameters(antenna_xds)
    beam = airy_disk_model("vla_nvss")
    beam.update(dish_diameter=dish, blockage_diameter=blockage)
    components = []
    for place, flux, index in SOURCES:
        pixel = np.array(IMAGE_SIZE) // 2 + np.array([-place[0], place[1]])
        spectrum = flux * (FREQUENCY / 3e9) ** index
        components.append(
            {
                "kind": "point",
                "flux": np.outer(spectrum, [1.0, 0.0, 0.0, 1.0]),
                "ra_dec": sin_pixel_to_celestial_coord(
                    CENTER, IMAGE_SIZE, CELL, pixel[None]
                )[0],
            }
        )
    with dask.config.set(scheduler="synchronous"):
        distributed_applications.simulation.simulate_processing_set(
            ps_store=path,
            antenna_xds=antenna_xds,
            time_params={
                "time_start": "2026-03-01T03:30:00",
                "time_delta": 3600.0,
                "n_samples": 5,
            },
            frequency_params={
                "freq_start": FREQUENCY[0],
                "freq_delta": 0.4e9,
                "n_channels": len(FREQUENCY),
                "channel_width": 2e6,
            },
            polarization=["RR", "LL"],
            phase_center_ra_dec=CENTER[None],
            beam_models=[beam],
            beam_model_map=np.zeros(antenna_xds.sizes["antenna_name"], int),
            sky_components=components,
            noise_params={"t_receiver": 800.0, "random_seed": 5},
            n_time_chunks=1,
            n_frequency_chunks=1,
        )
    return path


def _image(application, field, image_store, frequency, image_params=None, **options):
    """A run with natural weights and the ``RESTORING_BEAM``, and the path of its
    report."""
    with dask.config.set(scheduler="synchronous"):
        result = application(
            ps_store=field,
            image_store=str(image_store),
            image_params={
                "image_size": list(IMAGE_SIZE),
                "cell_size": CELL,
                "phase_direction": CENTER,
                "frequency_coords": frequency,
                "polarization_coords": ["I", "V"],
                "time_coords": [0],
                "fft_padding": 1.2,
                "direction_reference": "icrs",
                **(image_params or {}),
            },
            imaging_weights_params={"weighting": "natural"},
            cycle_control_params={
                "max_iter": 2000,
                "max_cycles": 5,
                "threshold": 3e-3,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.5,
                "max_iter_per_cycle": -1,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
                "primary_beam_limit": 0.2,
            },
            instrument_polarization_basis="circular",
            processing_set_data_group_name="base",
            single_precision_image=False,
            restore=True,
            restoration_output="both",
            restoring_beam=RESTORING_BEAM,
            report="html",
            overwrite=True,
            **options,
        )
    return result, xr.open_zarr(image_store).isel(time=0)


def _errors(report, column):
    """The errors in a column of the tables of the sources."""
    table = next(
        table
        for table in html_tables(report)
        if "source" in table and any(name.startswith(column) for name in table)
    )
    (cells,) = (cells for name, cells in table.items() if name.startswith(column))
    (scale,) = (
        1e-3 if "mJy" in name else 1.0 for name in table if name.startswith(column)
    )
    return scale * np.array(
        [float(cell.split("\N{PLUS-MINUS SIGN}")[1]) for cell in cells]
    )


def _at_sources(plane):
    """The values of an image ``[..., n_l, n_m]`` at the places of the sources."""
    places = np.array([place for place, *_ in SOURCES])
    return plane[
        ..., IMAGE_SIZE[0] // 2 - places[:, 0], IMAGE_SIZE[1] // 2 + places[:, 1]
    ]


def _noise_of_image(plane):
    """The pixels of an image that hold nothing but noise: those farther from all sources
    than 2.2 beams, where a source of 1 Jy has 2 uJy per beam."""
    east = -(np.arange(IMAGE_SIZE[0]) - IMAGE_SIZE[0] // 2)[:, None]
    north = (np.arange(IMAGE_SIZE[1]) - IMAGE_SIZE[1] // 2)[None, :]
    nearest = 2.2 * RESTORING_BEAM[0] / CELL[1]
    is_far = [np.hypot(east - e, north - n) > nearest for (e, n), *_ in SOURCES]
    return plane[..., np.all(is_far, axis=0)]


def _noise_from_the_weights(field, channel, image):
    """The noise of the restored image of Stokes I. The point spread function of natural
    weights holds the density of the weights in the uv plane; the residual is multiplied
    there by ``(area T / area F) exp(-2 pi**2 f (T - F) f)`` with the covariances F of the
    fitted beam and T of the restoring beam."""
    xdt = next(iter(open_processing_set(field).values()))
    weight = xdt["WEIGHT"].where(~xdt["FLAG"]).isel(frequency=channel)
    in_pixels = [
        np.array([beam[0] / CELL[1], beam[1] / CELL[1], beam[2]])
        for beam in (
            image["BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"].values[0, 0],
            RESTORING_BEAM,
        )
    ]
    fitted, target = map(_covariance, in_pixels)
    psf = image["POINT_SPREAD_FUNCTION"].values[0, 0]
    density = np.fft.fft2(np.fft.ifftshift(psf)).real
    frequency = np.meshgrid(*map(np.fft.fftfreq, IMAGE_SIZE), indexing="ij")
    exponent = np.einsum("i...,ij,j...", frequency, target - fitted, frequency)
    change = np.sqrt(np.linalg.det(target) / np.linalg.det(fitted)) * np.exp(
        -2.0 * np.pi**2 * exponent
    )
    part = (density * change**2).sum() / density.sum()
    return np.sqrt(part / float(weight.sum()))


def test_errors_in_the_report_of_a_cube(field, tmp_path):
    """The errors of the sources are the scatter of the pixels of the restored image, and
    that which the weights give at the restoring beam."""
    result, image = _image(
        distributed_applications.imaging.image_cube_single_field,
        field,
        tmp_path / "cube.img.zarr",
        FREQUENCY[1:2],
        image_data_variables_keep=[
            "sky_residual",
            "point_spread_function",
            "primary_beam",
        ],
    )
    apparent = image["SKY_RESTORED"].values[0]
    on_sky = image["SKY_RESTORED_PRIMARY_BEAM_CORRECTED"].values[0]
    level = _at_sources(apparent[0]) / _at_sources(on_sky[0])
    assert level[0] == pytest.approx(1.0, abs=1e-4) and 0.5 < level[1] < 0.7
    noise = _noise_of_image(apparent).std(axis=1)
    of_residual = _noise_of_image(image["SKY_RESIDUAL"].values[0]).std(axis=1)
    assert (noise > 1.3 * of_residual).all()
    assert noise[0] == pytest.approx(_noise_from_the_weights(field, 1, image), rel=0.1)
    for told, of_plane in zip(
        (_errors(result["report"], "I ("), _errors(result["report"], "V (")),
        noise,
        strict=True,
    ):
        np.testing.assert_allclose(told, of_plane / level, rtol=0.12)
    # A run without a report does not keep the beams of the point spread function. The
    # report makes the same ones.
    beams = "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION"
    store = xr.open_zarr(tmp_path / "cube.img.zarr")
    fitted = with_fitted_beams(store.drop_vars(beams))
    np.testing.assert_allclose(fitted[beams].values, store[beams].values, rtol=1e-6)
    # The summary has both noises, and the dynamic range is that of the restored image.
    table = next(
        table for table in html_tables(result["report"]) if "quantity" in table
    )
    (values,) = (cells for name, cells in table.items() if name == "value")
    summary = dict(zip(table["quantity"], values, strict=True))
    for name, expected in (
        ("Noise of the residual", of_residual),
        ("Noise of the restored image", noise),
    ):
        _, of_i, _, of_v, unit, *_ = summary[name].replace(",", "").split()
        told = {"mJy": 1e-3, "\N{MICRO SIGN}Jy": 1e-6}[unit] * np.array(
            [of_i, of_v], float
        )
        np.testing.assert_allclose(told, expected, rtol=0.12, err_msg=name)
    ratio, text = summary["Dynamic range"].split(", ")
    assert float(ratio) == pytest.approx(apparent[0].max() / noise[0], rel=0.12)
    assert text.endswith("divided by the noise of the restored image")


def test_errors_in_the_report_of_taylor_terms(field, tmp_path):
    """The errors of the brightness and of the spectral index, which has the noise of both
    terms, are the scatter over the pixels of the restored terms."""
    result, image = _image(
        distributed_applications.imaging.image_continuum_single_field,
        field,
        tmp_path / "terms.img.zarr",
        FREQUENCY,
        {"n_taylor_terms": 2, "reference_frequency": 3e9},
        deconvolver="mtmfs",
        continuum_mode="mfs",
    )
    apparent = image["SKY_RESTORED_FLAT_NOISE"].sel(polarization="I").values
    on_sky = image["SKY_RESTORED_FLAT_SKY"].sel(polarization="I").values
    zero, one = _at_sources(apparent)
    level = zero / _at_sources(on_sky)[0]
    noise = _noise_of_image(apparent)
    np.testing.assert_allclose(
        _errors(result["report"], "I ("), noise[0].std() / level, rtol=0.12
    )
    # The report takes the correlation of both terms from the residual, which makes the
    # error up to 6 % too large here.
    scatter = [
        (noise[1] - b / a * noise[0]).std() / a for a, b in zip(zero, one, strict=True)
    ]
    np.testing.assert_allclose(
        _errors(result["report"], "spectral index"), scatter, rtol=0.2
    )
