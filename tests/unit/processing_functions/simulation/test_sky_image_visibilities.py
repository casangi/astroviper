"""Visibilities of a sky image against those of its pixels as point sources."""

import contextlib
import functools
import sys
import tracemalloc

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
    sin_project,
)
from astroviper.processing_functions.simulation.simulate_processing_set import (
    simulate_processing_set,
)
from astroviper.processing_functions.simulation.sky_image_visibilities import (
    check_uv_grid,
    resolve_sky_image_prediction,
    sky_image_point_sources,
    sky_image_visibilities,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    add_simulated_point_sources,
    point_sources_of_channel,
)
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

MODULE = sys.modules[resolve_sky_image_prediction.__module__]
SPEED_OF_LIGHT = 299792458.0
ARCSEC = np.pi / (180 * 3600)
N = 128
CELL = 0.05 * ARCSEC
PIXEL = (N // 2 + 37, N // 2 - 21)
CENTER = np.array([5.2337, 0.7109])
FINE_KERNEL = {
    "type": "prolate_spheroidal",
    "support": 13,
    "oversampling": 10000,
    "interpolation": "linear",
}


def _image(stokes=("I",), flux=1.0):
    l = -(np.arange(N) - N // 2) * CELL  # noqa: E741
    m = (np.arange(N) - N // 2) * CELL
    sky = np.zeros((1, 1, len(stokes), N, N))
    sky[0, 0, 0][PIXEL] = flux
    return xr.Dataset(
        {"SKY": (("time", "frequency", "polarization", "l", "m"), sky)},
        coords={
            "time": [0],
            "frequency": [8e9],
            "polarization": list(stokes),
            "l": l,
            "m": m,
        },
    )


def _point_visibilities(image, uvw, frequency):
    """``exp(+2 pi i (u l + v m + w (n - 1)))`` of the pixel: [time, baseline, frequency]."""
    l0, m0 = image.l.values[PIXEL[0]], image.m.values[PIXEL[1]]
    n0 = np.sqrt(1 - l0**2 - m0**2)
    k = frequency / SPEED_OF_LIGHT
    phase = (uvw[..., 0:1] * l0 + uvw[..., 1:2] * m0 + uvw[..., 2:3] * (n0 - 1)) * k
    return np.exp(2j * np.pi * phase)


@pytest.fixture
def baselines():
    rng = np.random.default_rng(0)
    return rng.normal(size=(3, 40, 3)) * np.array([3000.0, 3000.0, 300.0]), np.array(
        [7.9e9, 8.1e9]
    )


@pytest.mark.parametrize("w_term", [True, False])
@pytest.mark.parametrize(
    ("stokes", "polarization"),
    [
        (("I",), ["RR", "LL"]),
        (("I",), ["XX", "YY"]),
        (("I",), ["RR", "RL", "LR", "LL"]),
        (("I", "Q", "U", "V"), ["XX", "XY", "YX", "YY"]),
    ],
)
def test_dft_is_the_exact_point_source(baselines, w_term, stokes, polarization):
    uvw, frequency = baselines
    if not w_term:
        uvw = uvw * np.array([1.0, 1.0, 0.0])
    image = _image(stokes)
    vis = sky_image_visibilities(
        image, uvw, frequency, polarization, CENTER, predict="dft"
    )
    exact = _point_visibilities(image, uvw, frequency)
    expected = np.zeros_like(vis)
    expected[..., 0] = expected[..., -1] = exact  # Stokes I: both parallel hands
    np.testing.assert_allclose(vis, expected, rtol=0, atol=1e-10)


def test_gridded_is_the_point_source_to_the_kernel_error(baselines):
    uvw, frequency = baselines
    uvw = uvw * np.array([1.0, 1.0, 0.0])  # the gridded predict has no w term
    image = _image()
    vis = sky_image_visibilities(
        image,
        uvw,
        frequency,
        ["RR", "LL"],
        CENTER,
        predict="gridded",
        gridding_kernel_params=FINE_KERNEL,
        fft_padding=1.2,
    )
    exact = _point_visibilities(image, uvw, frequency)
    assert np.abs(vis[..., 0] - exact).max() < 1e-8


def test_primary_beam_scales_every_channel(baselines):
    uvw, frequency = baselines
    image = _image()
    beam = np.stack([np.full((N, N), 0.5), np.full((N, N), 0.25)])
    vis = sky_image_visibilities(
        image, uvw, frequency, ["RR", "LL"], CENTER,
        primary_beam=lambda channels: beam[np.isin(frequency, channels)],
    )  # fmt: skip
    exact = _point_visibilities(image, uvw, frequency)
    np.testing.assert_allclose(vis[..., 0], exact * np.array([0.5, 0.25]), atol=1e-10)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"predict": "fft"}, "predict must be one of"),
        ({"primary_beam": lambda _: np.ones((N, N))}, "must give the shape"),
        # the uv grid ends at 1 / (2 CELL), 77 km here
        (
            {"predict": "gridded", "frequency": np.array([8e9, 200e9])},
            "samples beyond the uv grid",
        ),
        (
            {"predict": "gridded", "gridding_kernel_params": {"support": 161}},
            "more than \\[128, 128\\] pixels",
        ),
        ({"predict": "gridded", "fft_padding": 1.0}, "requires fft_padding >= 1.05"),
    ],
)
def test_refusals(baselines, kwargs, message):
    uvw, frequency = baselines
    kwargs = {"frequency": frequency, **kwargs}
    with pytest.raises(ValueError, match=message):
        sky_image_visibilities(
            _image(),
            uvw,
            polarization=["RR", "LL"],
            reference_direction=CENTER,
            **kwargs,
        )


@pytest.mark.parametrize("support, fft_padding", [(7, 2.0), (13, 1.5)])
@pytest.mark.parametrize("axis", [0, 1])
def test_a_sample_and_its_kernel_lie_on_the_uv_grid(support, fft_padding, axis):
    """Up to half a kernel and half a cell from the edge of the padded grid. It has a
    cell more on the other side of zero, which is that of negative u and positive v."""
    frequency = np.array([8e9])
    n_grid = N * fft_padding
    edge = (n_grid // 2 - support // 2 - 0.5) * np.array([1, -1])[axis]
    for cells, fits in [
        (0.999 * edge, True),
        (1.001 * edge, False),
        (-0.999 * edge - np.sign(edge), True),
        (-1.001 * edge - np.sign(edge), False),
    ]:
        uvw = np.zeros((1, 2, 3))
        uvw[0, 1, axis] = cells / (n_grid * CELL) * SPEED_OF_LIGHT / frequency[0]
        outcome = (
            contextlib.nullcontext()
            if fits
            else pytest.raises(ValueError, match="samples beyond the uv grid")
        )
        with outcome:
            check_uv_grid(_image(), uvw, frequency, {"support": support}, fft_padding)


# ----------------------------------------------------------------------------
# images through the processing function
# ----------------------------------------------------------------------------
def _pf_kwargs():
    antenna_position = read_telescope_layout("vla.d").ANTENNA_POSITION.values[:8]
    return dict(
        time=np.array(["2019-10-03T19:00:00.000"]),
        frequency=np.array([7.9e9, 8.1e9]),
        polarization=["RR", "LL"],
        antenna_position=antenna_position,
        site_position=antenna_position.mean(axis=0),
        phase_center_ra_dec=CENTER[None],
        beam_models=[airy_disk_model("vla_nvss")],
        beam_model_map=np.zeros(len(antenna_position), dtype=int),
    )


def _wide_image(reference_direction=None, frame="icrs", frequency=(8e9,)):
    """A few polarized pixels of 0.1 degree, different in every channel, where the turn
    of north between the pixels and ``n`` matter."""
    grid = np.radians(0.1) * (np.arange(16) - 8)
    rng = np.random.default_rng(3)
    sky = np.zeros((1, len(frequency), 4, 16, 16))
    pixels = [2, 5, 8, 14], [13, 4, 8, 6]
    sky[0, :, :, *pixels] = rng.normal(size=(4, len(frequency), 4))
    image = xr.Dataset(
        {"SKY": (("time", "frequency", "polarization", "l", "m"), sky)},
        coords={
            "time": [0],
            "frequency": list(frequency),
            "polarization": ["I", "Q", "U", "V"],
            "l": -grid,
            "m": grid,
        },
    )
    if reference_direction is not None:
        image.attrs["coordinate_system_info"] = {
            "reference_direction": {
                "data": list(reference_direction),
                "attrs": {"frame": frame, "equinox": "J2000"},
            },
            "projection": "SIN",
        }
    return image


def _pixels_as_components(image, reference_direction, polarization):
    """Point sources with the Stokes parameters of the pixels in the first channel."""
    planes = image.SKY.isel(time=0).sel(polarization=["I", "Q", "U", "V"])
    planes = planes.transpose("frequency", "polarization", "l", "m").values
    i_l, i_m = np.nonzero(np.any(planes != 0, axis=(0, 1)))
    lm = np.stack([image.l.values[i_l], image.m.values[i_m]], axis=-1)
    i, q, u, v = planes[0][:, i_l, i_m]
    if polarization[0][0] in "XY":
        flux = np.stack([i + q, u + 1j * v, u - 1j * v, i - q], axis=-1)
    else:
        flux = np.stack([i + v, q + 1j * u, q - 1j * u, i - v], axis=-1)
    return {
        "point_source_flux": flux[:, None, None],
        "point_source_ra_dec": inverse_sin_project(reference_direction, lm)[None],
    }


NO_SOURCE = {"point_source_flux": None, "point_source_ra_dec": None}


@pytest.mark.parametrize(
    "polarization", [["XX", "XY", "YX", "YY"], ["RR", "RL", "LR", "LL"], ["YY", "XX"]]
)
@pytest.mark.parametrize(
    "beams",
    ["one symmetric beam", "its diagonal elements", "aperture models, offsets"],
)
def test_simulated_image_is_the_sum_of_its_pixels(polarization, beams, monkeypatch):
    """The same beams, polarization, w term and phase as the point sources, from the
    imager's prediction functions, one call for each channel, and from the kernel of
    the components, one call for each pixel."""
    monkeypatch.setattr(MODULE, "CHANNEL_BLOCK_BYTES", 1)
    monkeypatch.setattr(
        sys.modules[simulate_processing_set.__module__],
        "sky_image_point_sources",
        functools.partial(sky_image_point_sources, block_bytes=1),
    )
    kwargs = {**_pf_kwargs(), "polarization": polarization}
    image, center = _wide_image(), CENTER
    # The right ascension of a pixel is rounded by 4e-16 rad: a phase of 3e-11 rad on the
    # longest baseline (12600 wavelengths), for 7 Jy.
    tolerance = 3e-10
    n_antenna = len(kwargs["antenna_position"])
    kwargs["antenna_receptor_angle"] = np.full(n_antenna, 0.4)
    selection = np.arange(16)
    if beams != "aperture models, offsets":
        # a small dish sees the whole image, and no antenna has the first model
        kwargs["beam_models"].append(
            {"func": "airy", "dish_diameter": 0.5, "max_rad_1GHz": None}
        )
        kwargs["beam_model_map"] = np.ones(n_antenna, dtype=int)
        expected_function = "dft"
        if beams == "one symmetric beam":
            # A whole turn of the right ascension is no other centre. The rounding
            # of a header is one: its phase makes 7e-8 Jy here, and the turn of the
            # axes, which is left out, 2e-9 Jy.
            center, tolerance = CENTER + [7e-13, -5e-13], 2e-9
            image = _wide_image(center + [2.0 * np.pi, 0.0])
        else:
            selection = np.array([0, 5, 10, 15])
            kwargs["beam_params"] = {"mueller_selection": selection}
            if "RR" not in polarization:  # north at a pixel turns linear receptors
                expected_function = "point_sources"
    else:
        four = (
            ["RR", "RL", "LR", "LL"]
            if "RR" in polarization
            else ["XX", "XY", "YX", "YY"]
        )
        kwargs["frequency"] = np.array([1.1e9, 1.4e9])
        kwargs["beam_models"] = [as_dataset(aperture_model(i), four) for i in (1, 2)]
        kwargs["beam_model_map"] = np.arange(n_antenna) % 2
        center = CENTER + [0.004, -0.003]
        image = _wide_image(center)
        rng = np.random.default_rng(4)
        kwargs["pointing_ra_dec"] = CENTER + rng.normal(0, 1e-3, (1, n_antenna, 2))
        expected_function = "point_sources"
    # The labels say which plane and which axis is which.
    image = image.isel(polarization=[3, 0, 2, 1])
    image = image.transpose("m", "polarization", "time", "l", "frequency")
    prediction = resolve_sky_image_prediction(
        image, None, kwargs["frequency"], polarization, kwargs["phase_center_ra_dec"],
        kwargs.get("pointing_ra_dec"), pack_beam_models(kwargs["beam_models"], kwargs["frequency"]),
        kwargs["beam_model_map"], selection, "icrs", True,
    )  # fmt: skip
    assert prediction["function"] == expected_function
    points, _ = simulate_processing_set(
        **_pixels_as_components(image, center, polarization), **kwargs
    )
    pixels, timing = simulate_processing_set(
        **NO_SOURCE, sky_model_image=image, **kwargs
    )
    assert np.abs(points.VISIBILITY.values).min() > 1e-4
    np.testing.assert_allclose(
        pixels.VISIBILITY.values, points.VISIBILITY.values, rtol=0, atol=tolerance
    )
    assert timing["T_sky_image"] > 0


def test_gridded_image_with_the_rounding_of_a_header():
    """The kernel and the padding that are asked for, and the phase of the offset of
    each phase centre, up to 1e-6 rad here."""
    polarization = ["RR", "RL", "LR", "LL"]
    image = _image(("I", "Q", "U", "V"), flux=3.0)
    image.SKY[0, 0, 1:].values[:, 80, 30] = [1.0, -2.0, 0.5]
    image.attrs = _wide_image(CENTER).attrs
    offset = np.array([[9e-13, -7e-13], [-8e-13, 6e-13], [0.0, 0.0]])
    kwargs = {
        **_pf_kwargs(),
        "time": np.array([f"2019-10-03T19:{i}0:00.000" for i in range(3)]),
        "polarization": polarization,
        "phase_center_ra_dec": CENTER + offset,
        "uvw_params": {"w_term": False},
    }
    kwargs["antenna_position"] = read_telescope_layout("vla.b").ANTENNA_POSITION.values
    kwargs["beam_model_map"] = np.zeros(27, dtype=int)
    points, _ = simulate_processing_set(
        **_pixels_as_components(image, CENTER, polarization), **kwargs
    )
    pixels, _ = simulate_processing_set(
        **NO_SOURCE,
        sky_model_image=image,
        sky_model_image_predict={
            "predict": "gridded",
            "gridding_kernel_params": {**FINE_KERNEL, "support": 11},
            "fft_padding": 2.0,
        },
        **kwargs,
    )
    np.testing.assert_allclose(
        pixels.VISIBILITY.values, points.VISIBILITY.values, rtol=0, atol=1e-8
    )


@pytest.mark.parametrize(
    "predict, polarization, of_pixel, of_kernel",
    [
        ("dft", ["RR", "LL", "RL", "LR"], 24 + 4 * 32, 0),
        ("dft", ["XX", "YY"], 24 + 2 * 32, 0),
        ("dft", ["RL"], 24 + 32, 0),
        ("gridded", ["RR", "RL", "LR", "LL"], 4 * (32 + 16 * 1.2**2), 100 << 20),
        ("gridded", ["LL"], 32 + 16 * 1.2**2, 100 << 20),
    ],
)
def test_prediction_takes_the_memory_that_is_reserved_for_it(
    predict, polarization, of_pixel, of_kernel, monkeypatch
):
    """Six channels in blocks of three, with flux in every pixel. A channel takes
    ``of_pixel`` bytes for each pixel, and the gridding kernel ``of_kernel`` at the
    most."""
    monkeypatch.setattr(MODULE, "CHANNEL_BLOCK_BYTES", 3.5 * of_pixel * 256**2)
    grid = CELL * (np.arange(256) - 128)
    image = _image().reindex(l=-grid, m=grid, method="nearest") + 1.0
    kwargs = {
        **_pf_kwargs(),
        "frequency": 8e9 + 1e6 * np.arange(6),
        "polarization": polarization,
        "beam_models": [airy_disk_model("vla_nvss", func="casa_airy")],
        "uvw_params": {"w_term": False},
        "sky_model_image_predict": {"predict": predict},
    }
    prediction = resolve_sky_image_prediction(
        image, kwargs["sky_model_image_predict"], kwargs["frequency"],
        kwargs["polarization"], CENTER[None], None,
        pack_beam_models(kwargs["beam_models"], kwargs["frequency"]),
        kwargs["beam_model_map"], np.arange(16), "icrs", False,
    )  # fmt: skip
    assert prediction["channels_at_once"] == 3
    simulate_processing_set(**NO_SOURCE, sky_model_image=_image(), **kwargs)  # imports
    tracemalloc.start()
    simulate_processing_set(**NO_SOURCE, sky_model_image=image, **kwargs)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    if predict == "dft":
        # The list of pixels that the C++ kernel makes is not traced.
        peak += 3 * (24 + 16 * len(polarization)) * 256**2
    assert 0.4 * (prediction["memory"] - of_kernel) < peak < prediction["memory"]


def test_image_in_the_other_frame():
    """An fk5 image in an icrs simulation: its pixels are converted, 0.02 arcsec here."""
    from astropy.coordinates import SkyCoord

    polarization = ["XX", "XY", "YX", "YY"]
    image = _wide_image(CENTER, "fk5")
    arguments = (np.array([8e9]), polarization)
    sources = [
        next(iter(sky_image_point_sources(image, CENTER, "fk5", frame, *arguments)))
        for frame in ("fk5", "icrs")
    ]
    np.testing.assert_array_equal(sources[0][0], sources[1][0])
    fk5 = _pixels_as_components(image, CENTER, polarization)["point_source_ra_dec"]
    np.testing.assert_allclose(sources[0][1], fk5, rtol=0, atol=1e-15)
    icrs = SkyCoord(*fk5[0].T, unit="rad", frame="fk5").icrs
    np.testing.assert_allclose(
        sources[1][1][0], np.stack([icrs.ra.rad, icrs.dec.rad], axis=-1), atol=1e-15
    )
    assert np.abs(sources[1][1] - fk5).max() > 1e-8


def test_listed_point_sources_are_at_their_exact_places():
    """Other ones in each channel of an fk5 image, beside a pixel with flux, for a
    simulation in icrs whose channels lie in the second and the first one."""
    from astropy.coordinates import SkyCoord

    image = _wide_image(CENTER, "fk5", frequency=(7.0e9, 8.0e9))
    pixels = image.SKY.values.copy()
    image.attrs["data_groups"] = {"base": {"sky": "SKY"}}
    rng = np.random.default_rng(6)
    flux = rng.normal(size=(2, 4, 3))  # [channel, Stokes, source]
    places = np.radians(0.1) * np.array([[1.4, -2.3], [-3.5, 5.5], [2.2, 0.1]])
    add_simulated_point_sources(image, flux, inverse_sin_project(CENTER, places))
    # The second place is not used in the second channel, and the third one is another.
    image.POINT_SOURCE_FLUX.values[0, 1, :, 1] = np.nan
    image.POINT_SOURCE_RA_DEC.values[0, 1, 1] = np.nan
    image.POINT_SOURCE_RA_DEC.values[0, 1, 2] += 1e-3
    sources = [point_sources_of_channel(image, (0, i), "base") for i in (0, 1)]
    for i, (of_channel, ra_dec) in enumerate(sources):
        for stokes, (l, m) in zip(of_channel, sin_project(CENTER, ra_dec), strict=True):  # noqa: E741
            # The first one of two pixels at the same distance.
            pixel = 8.0 + np.array([-l, m]) / np.radians(0.1)
            pixel = np.ceil(np.round(pixel, 6) - 0.5).astype(int)
            image.SKY.values[(0, i, slice(None), *pixel)] += stokes
    before = image.copy(deep=True)
    polarization = ["XX", "XY", "YX", "YY"]
    kwargs = {
        **_pf_kwargs(),
        "frequency": np.array([8.1e9, 7.1e9]),
        "polarization": polarization,
    }
    found, _ = simulate_processing_set(**NO_SOURCE, sky_model_image=image, **kwargs)
    assert image.identical(before)

    alone = image.drop_vars(["POINT_SOURCE_FLUX", "POINT_SOURCE_RA_DEC"])
    alone["SKY"] = (image.SKY.dims, pixels)
    alone.attrs = {**image.attrs, "data_groups": {"base": {"sky": "SKY"}}}
    expected, _ = simulate_processing_set(**NO_SOURCE, sky_model_image=alone, **kwargs)
    expected = expected.VISIBILITY.values
    for i, (of_channel, ra_dec) in zip((1, 0), sources, strict=True):
        i_s, q, u, v = of_channel.T
        icrs = SkyCoord(*ra_dec.T, unit="rad", frame="fk5").icrs
        points, _ = simulate_processing_set(
            point_source_flux=np.stack([i_s + q, u + 1j * v, u - 1j * v, i_s - q], -1)[
                :, None, None
            ],
            point_source_ra_dec=np.stack([icrs.ra.rad, icrs.dec.rad], -1)[None],
            **kwargs,
        )
        expected[:, :, i] += points.VISIBILITY.values[:, :, i]
    assert np.abs(expected).max() > 1.0
    np.testing.assert_allclose(found.VISIBILITY.values, expected, rtol=0, atol=1e-10)


def test_every_channel_takes_the_image_channel_in_which_it_lies():
    image = _wide_image(frequency=(7.0e9, 8.0e9, 9.0e9))
    image.SKY[0, 0, :, 5, 4] = 0.0  # a pixel without flux in the first channel
    frequency = np.array([8.9e9, 7.1e9, 6.6e9])
    flux, _ = next(
        iter(sky_image_point_sources(image, CENTER, "icrs", "icrs", frequency, ["XX"]))
    )
    uvw = np.array([[[20.0, -10.0, 5.0]]])
    vis = sky_image_visibilities(
        image, uvw, frequency, ["XX"], CENTER, channels_at_once=2
    )
    for i, channel in enumerate((2, 0, 0)):
        first = image.roll(frequency=-channel, roll_coords=True)
        expected = _pixels_as_components(first, CENTER, ["XX"])["point_source_flux"]
        np.testing.assert_allclose(flux[:, :, i], expected[:, :, 0], atol=1e-15)
        expected = sky_image_visibilities(
            first.isel(frequency=[0]), uvw, frequency[i : i + 1], ["XX"], CENTER
        )
        np.testing.assert_allclose(vis[:, :, i], expected[:, :, 0], atol=1e-14)


@pytest.mark.parametrize("n_phase_center, sizes", [(1, [3, 1]), (4, [1] * 4)])
def test_blocks_of_pixels_are_all_the_pixels(n_phase_center, sizes):
    """Each pixel takes memory for its flux and for its place from every phase centre."""
    arguments = (_wide_image(), CENTER, "icrs", "icrs", np.array([8e9]), ["XX"])
    (whole,) = sky_image_point_sources(*arguments)
    blocks = list(
        sky_image_point_sources(*arguments, n_phase_center, block_bytes=3 * 400)
    )
    assert [flux.shape[0] for flux, _ in blocks] == sizes
    np.testing.assert_array_equal(
        np.concatenate([flux for flux, _ in blocks]), whole[0]
    )
    np.testing.assert_array_equal(
        np.concatenate([ra_dec for _, ra_dec in blocks], axis=1), whole[1]
    )


def _header(**changed):
    image = _wide_image(CENTER)
    image.attrs["coordinate_system_info"].update(changed)
    return image


@pytest.mark.parametrize(
    ("image", "error", "message"),
    [
        (_wide_image().rename(SKY="MODEL"), KeyError, "no SKY"),
        (
            _wide_image().assign_coords(polarization=["XX", "XY", "YX", "YY"]),
            ValueError,
            "must have planes of",
        ),
        (_header(projection="TAN"), ValueError, "SIN projection"),
        (_header(projection_parameters=[0.0, 0.1]), ValueError, "SIN projection"),
        (
            _header(pixel_coordinate_transformation_matrix=[[0.0, 1.0], [-1.0, 0.0]]),
            ValueError,
            "rotation",
        ),
        (
            _header(native_pole_direction={"data": [np.pi / 2, 0.0]}),
            ValueError,
            "native pole",
        ),
        (_wide_image().isel(time=[0, 0]), ValueError, "one time plane, got 2"),
        (_wide_image(CENTER, "galactic"), ValueError, "one of the frames"),
        (_wide_image() * np.nan, ValueError, "not finite"),
        (_wide_image().where(_wide_image() == 0.0, np.inf), ValueError, "not finite"),
        (
            -abs(_wide_image()).assign_coords(l=np.linspace(1.5, -1.5, 16)),
            ValueError,
            "outside the sky",
        ),
        (
            _wide_image().assign_coords(l=1.0 * (np.arange(16) == 8)),
            ValueError,
            "outside the sky",
        ),
    ],
)
def test_unusable_images_are_refused(image, error, message):
    with pytest.raises(error, match=message):
        simulate_processing_set(**NO_SOURCE, sky_model_image=image, **_pf_kwargs())


@pytest.mark.parametrize("index", [0.9, -1, 1])
def test_an_index_without_a_beam_model_is_refused(index):
    kwargs = {**_pf_kwargs(), "beam_model_map": np.full(8, index)}
    with pytest.raises(ValueError, match="must have an index 0 .. 0 of a beam model"):
        simulate_processing_set(**NO_SOURCE, sky_model_image=_image(), **kwargs)


def test_image_in_other_units_is_refused():
    image = _wide_image()
    image.SKY.attrs["units"] = "Jy/beam"
    with pytest.raises(ValueError, match="must be in Jy/pixel"):
        simulate_processing_set(**NO_SOURCE, sky_model_image=image, **_pf_kwargs())


def test_image_without_a_direction_needs_one_phase_centre():
    kwargs = _pf_kwargs()
    kwargs["time"] = np.array(["2019-10-03T19:00:00.000", "2019-10-03T19:10:00.000"])
    kwargs["phase_center_ra_dec"] = CENTER + [[0.0, 0.0], [0.0, 1e-3]]
    with pytest.raises(ValueError, match="more than one"):
        simulate_processing_set(**NO_SOURCE, sky_model_image=_wide_image(), **kwargs)


@pytest.mark.parametrize(
    "changed, reason",
    [
        ({"pointing_ra_dec": CENTER[None, None] + 1e-6}, "1.0e-06 rad from the centre"),
        (
            {"sky_model_image": _wide_image(CENTER + 1e-6)},
            "1.0e-06 rad from the centre",
        ),
        (
            {"sky_model_image": _wide_image(CENTER), "direction_frame": "fk5"},
            "frame icrs and the simulation in fk5",
        ),
        ({"beam_models": [airy_disk_model("vla_nvss")] * 2}, "several beam models"),
        (
            {"beam_models": [as_dataset(aperture_model(0), ["RR", "RL", "LR", "LL"])]},
            "not symmetric",
        ),
        ({"beam_params": {"mueller_selection": [0]}}, "leaves out an element"),
    ],
)
def test_gridded_needs_one_power_beam_at_the_centre(changed, reason):
    kwargs = {
        **_pf_kwargs(),
        "uvw_params": {"w_term": False},
        "sky_model_image": _image(),
    }
    if "beam_models" in changed:
        kwargs["beam_model_map"] = np.arange(8) % len(changed["beam_models"])
    with pytest.raises(NotImplementedError, match=f"but [^,]*{reason}[^,]*$"):
        simulate_processing_set(
            **NO_SOURCE,
            sky_model_image_predict={"predict": "gridded"},
            **{**kwargs, **changed},
        )


@pytest.mark.parametrize(
    "image, w_term, message",
    [
        (_image(), True, "no w term"),
        (_image().roll(m=1, roll_coords=True).isel(m=slice(1, None)), False, "m = 0"),
        (_image().isel(l=np.delete(np.arange(N), 10)), False, "equal steps"),
        (_image().isel(l=[N // 2]), False, "l = 0"),
    ],
)
def test_gridded_needs_a_grid_and_no_w_term(image, w_term, message):
    with pytest.raises(ValueError, match=message):
        simulate_processing_set(
            **NO_SOURCE,
            sky_model_image=image,
            sky_model_image_predict={"predict": "gridded"},
            uvw_params={"w_term": w_term},
            **_pf_kwargs(),
        )
