"""First-principles continuum imaging tests for AstroVIPER issue #295.

Shared helpers come first, followed by eight documented experiments:
1. Central point-source flux sweep.
2. Central point-source spectral-index sweep.
3. Exact three/four-term point-source spectra.
4. Central point-source thermal-noise sweep.
5. Off-axis point-source primary-beam sweep.
6. Multiple point sources with different fluxes and spectral indices.
7. Extended Gaussian sources, including the thermal-noise sweep.
8. Mixed point/Gaussian field, including the thermal-noise sweep.

The experiments cover MFS and both MVC approximations and check flat noise
(apparent sky) and flat sky. The off-axis sweep excludes the MVC channel-PSF
case at its largest offset. The two sky conventions coincide at the phase
centre. MFS flat noise fits the beam-attenuated spectrum directly; MVC flat
noise multiplies the intrinsic and chromatic beam polynomials, then truncates
to the image order.
The common beam used internally in MVC is not the flat-noise beam. Independent
polynomial fits separate finite-basis errors from imaging errors. Resolve the
two products by their public data groups and keep scientific failures visible.

Generated simulation directories are removed when their shared fixtures finish.
Per-test images and masks are removed at teardown, including after failures.

All cases use the full bundled ALMA Cycle 8 C-3 layout (43 twelve-metre antennas,
903 cross baselines), matching alma_sed_simulation.ipynb. Half-arcsecond pixels
sample its longest baselines through 120 GHz; 256/512-pixel central/field images
preserve the original angular fields.

Every case runs by default on both the five-channel and 21-channel grids
across 80–120 GHz. The denser 2 GHz grid retains the original five frequencies.
Both setups use 2 MHz channels, a 100 GHz reference, and the same noise RMS per
visibility component, so the total thermal sensitivity differs in noisy cases.
"""

import shutil

import dask
import numpy as np
import pytest
from scipy.signal import fftconvolve
from scipy.special import j1
from xradio.image import load_image, make_empty_sky_image, write_image
from xradio.measurement_set import load_processing_set

from astroviper.distributed_applications.imaging import image_continuum_single_field
from astroviper.distributed_applications.simulation import simulate_processing_set
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)

# Use every antenna in the SED notebook's Cycle 8 C-3 configuration.
ALMA_LAYOUT = "alma.cycle8.3"
ALMA_CELL_ARCSEC = 0.5
ALMA_CENTRE_IMAGE_SIZE = (256, 256)
ALMA_FIELD_IMAGE_SIZE = (512, 512)
ALMA_BAND_HZ = (80e9, 120e9)
ALMA_CHANNEL_WIDTH_HZ = 2e6

ALMA_OFF_AXIS_RADII_ARCSEC = tuple(range(0, 43, 6))
VISIBILITY_NOISE_RMS_JY = (0.0, 0.01, 0.1, 0.3, 1.0)
RESTORED_PRODUCTS = {
    "flat_noise": ("restored", "SKY_RESTORED"),
    "flat_sky": (
        "primary_beam_corrected_restored",
        "SKY_PRIMARY_BEAM_CORRECTED_RESTORED",
    ),
}


# -----------------------------------------------------------------------------
# Shared configurations
# -----------------------------------------------------------------------------
# The noise fixtures use the same five RMS levels and deterministic seed.


CONTINUUM_CONFIGURATIONS = {
    "mfs": {"continuum_mode": "mfs"},
    "mvc_channel_psf": {
        "continuum_mode": "mvc",
        "mvc_model_update_approximation": "channel_psf",
    },
    "mvc_local_beam_moments": {
        "continuum_mode": "mvc",
        "mvc_model_update_approximation": "local_beam_moments",
    },
}


@pytest.fixture(
    params=[
        pytest.param(configuration, id=mode)
        for mode, configuration in CONTINUUM_CONFIGURATIONS.items()
    ]
)
def continuum_configuration(request):
    """Return independent public imager arguments for each continuum method."""
    return dict(request.param)


@pytest.fixture(
    scope="module",
    params=VISIBILITY_NOISE_RMS_JY,
    ids=lambda sigma: f"visibility_rms_{sigma:g}Jy",
)
def visibility_noise_sigma_jy(request):
    """Reuse the seeded point-source noise sweep for resolved and mixed fields."""
    return request.param


@pytest.fixture(autouse=True)
def _cleanup_generated_images(tmp_path, alma_channel_count, record_property):
    """Record the frequency setup and remove per-test outputs even on failure."""
    record_property("n_channels", alma_channel_count)
    try:
        yield
    finally:
        shutil.rmtree(tmp_path)


@pytest.fixture(
    scope="session", params=[pytest.param(5, id="5ch"), pytest.param(21, id="21ch")]
)
def alma_channel_count(request):
    """Group cases by frequency grid so module-scoped simulations can be reused."""
    return request.param


# -----------------------------------------------------------------------------
# Shared simulation and imaging helpers
# -----------------------------------------------------------------------------
# Generate local, unpolarized ALMA skies and reconstruct them with natural
# weighting. Gaussian/mixed skies use DFT prediction with a spatially varying beam.


def _simulate_alma_point_source(
    tmp_path_factory,
    flux_jy,
    spectral_index=0.0,
    radius_arcsec=0,
    sources=None,
    gaussian=None,
    noise_sigma_jy=0.0,
    *,
    n_channels,
    request,
):
    """Simulate a sky and register its owned directory for fixture teardown.

    Register before simulation starts so partial datasets and Gaussian model
    images are also removed if fixture setup fails. The requesting fixture is
    module-scoped, keeping its data available across all three imaging modes.
    """
    store = tmp_path_factory.mktemp("alma_point_source") / "source.ps.zarr"
    request.addfinalizer(lambda: shutil.rmtree(store.parent))
    antenna = read_telescope_layout(ALMA_LAYOUT)
    assert antenna.sizes["antenna_name"] == 43
    assert np.all(antenna.ANTENNA_DISH_DIAMETER.values == 12.0)
    phase_center = np.array([4.267, np.deg2rad(-23.0)])
    source_direction = (
        phase_center
        if radius_arcsec == 0
        else inverse_sin_project(
            phase_center, np.array([radius_arcsec * np.pi / (180 * 3600), 0.0])
        )
    )
    frequencies = np.linspace(*ALMA_BAND_HZ, n_channels)
    spectrum_jy = flux_jy * (frequencies / 100e9) ** spectral_index
    correlation_flux = np.column_stack(
        [
            spectrum_jy,
            np.zeros_like(spectrum_jy),
            np.zeros_like(spectrum_jy),
            spectrum_jy,
        ]
    )
    beam = airy_disk_model("alma")
    sky_components = [
        {"kind": "point", "flux": correlation_flux, "ra_dec": source_direction}
    ]
    if sources is not None:
        sky_components = []
        for source in sources:
            spectrum = (
                source["flux_jy"] * (frequencies / 100e9) ** source["spectral_index"]
            )
            sky_components.append(
                {
                    "kind": "point",
                    "flux": np.column_stack(
                        [
                            spectrum,
                            np.zeros_like(spectrum),
                            np.zeros_like(spectrum),
                            spectrum,
                        ]
                    ),
                    "ra_dec": inverse_sin_project(
                        phase_center,
                        np.array(source["offset_arcsec"]) * np.pi / (180 * 3600),
                    ),
                }
            )
    sky_model = None
    mixed_extended = any(source.get("gaussian") for source in sources or [])
    if gaussian is not None or mixed_extended:
        # DFT prediction applies the beam at every emitting pixel, unlike an
        # analytic extended component's centre-sampled antenna response.
        sky = make_empty_sky_image(
            phase_center=phase_center,
            direction_reference="icrs",
            image_size=list(ALMA_FIELD_IMAGE_SIZE),
            cell_size=np.array([-ALMA_CELL_ARCSEC, ALMA_CELL_ARCSEC])
            * np.pi
            / (180 * 3600),
            frequency_coords=frequencies,
            pol_coords=["I"],
            time_coords=[0],
        )
        if mixed_extended:
            channel_images = sum(
                source["flux_jy"]
                * (frequencies[:, None, None] / 100e9) ** source["spectral_index"]
                * _catalogue_source_profile(sky, source)[None]
                for source in sources
            )
        else:
            profile = _gaussian_pixel_flux(sky, gaussian, radius_arcsec)
            channel_images = spectrum_jy[:, None, None] * profile[None]
        sky["SKY"] = (
            ("time", "frequency", "polarization", "l", "m"),
            channel_images[None, :, None],
        )
        sky_model = str(store.parent / "gaussian.img.zarr")
        write_image(sky, sky_model, out_format="zarr", overwrite=True)
        sky_components = None
    noise_params = None
    if noise_sigma_jy > 0:
        # Invert the radiometer equation to request an RMS per real/imaginary
        # visibility component. Physical 12 m apertures set the noise, whereas
        # the effective 10.7 m diameter above sets the primary beam.
        diameters = antenna.ANTENNA_DISH_DIAMETER.values
        assert np.all(diameters == diameters[0])
        area = np.pi * diameters[0] ** 2 / 4
        receiver_temperature = (
            noise_sigma_jy
            * area
            * np.sqrt(ALMA_CHANNEL_WIDTH_HZ * 600.0)
            / (np.sqrt(2) * 1.380649e-23 * 1e26)
        )
        noise_params = {
            "mode": "tsys-manual",
            "t_receiver": receiver_temperature,
            "t_atmos": 0.0,
            "t_cmb": 0.0,
            "ant_efficiency": 1.0,
            "corr_efficiency": 1.0,
            "quantization_efficiency": 1.0,
            "random_seed": 295,
        }
    with dask.config.set(scheduler="synchronous"):
        simulate_processing_set(
            ps_store=str(store),
            antenna_xds=antenna,
            time_params={
                "time_start": "2019-10-03T19:00:00.000",
                "time_delta": 600.0,
                "n_samples": 4,
            },
            frequency_params={
                "freq_start": frequencies[0],
                "freq_delta": frequencies[1] - frequencies[0],
                "n_channels": len(frequencies),
                "channel_width": ALMA_CHANNEL_WIDTH_HZ,
            },
            polarization=["XX", "YY"],
            sky_components=sky_components,
            sky_model_image=sky_model,
            phase_center_ra_dec=phase_center[None, :],
            beam_models=[beam],
            beam_model_map=np.zeros(antenna.sizes["antenna_name"], dtype=int),
            noise_params=noise_params,
            uvw_params={"w_term": False},
            n_time_chunks=1,
            n_frequency_chunks=1,
            overwrite=True,
        )
    return {
        "store": str(store),
        "flux_jy": flux_jy,
        "phase_center": phase_center,
        "frequencies": frequencies,
        "beam": beam,
        "spectral_index": spectral_index,
        "radius_arcsec": radius_arcsec,
        "spectrum_jy": spectrum_jy,
        "gaussian": gaussian,
        "sources": sources,
        "noise_sigma_jy": noise_sigma_jy,
    }


def _image_alma_point_source(
    tmp_path,
    case,
    continuum_configuration,
    n_taylor_terms=2,
    image_size=ALMA_CENTRE_IMAGE_SIZE,
    primary_beam_limit=0.2,
    clean_iteration_budget=None,
):
    """Reconstruct a point, Gaussian or mixed sky using its known source mask."""
    arcsec = np.pi / (180 * 3600)
    image_size = list(image_size)
    mask = np.zeros(image_size)
    centre = (image_size[0] // 2, image_size[1] // 2)
    source_pixel = (
        centre[0] - int(round(case["radius_arcsec"] / ALMA_CELL_ARCSEC)),
        centre[1],
    )
    mask[source_pixel] = 1
    if case.get("sources") is not None:
        mask[:] = 0
        for source in case["sources"]:
            east, north = source["offset_arcsec"]
            pixel = (
                centre[0] - int(round(east / ALMA_CELL_ARCSEC)),
                centre[1] + int(round(north / ALMA_CELL_ARCSEC)),
            )
            mask[pixel] = 1
            if source.get("gaussian"):
                di = np.arange(image_size[0])[:, None] - pixel[0]
                dj = np.arange(image_size[1])[None, :] - pixel[1]
                mask[
                    (di**2 + dj**2) * ALMA_CELL_ARCSEC**2
                    <= (2 * source["gaussian"]["major_arcsec"]) ** 2
                ] = 1
    if case.get("gaussian") is not None:
        di = np.arange(image_size[0])[:, None] - source_pixel[0]
        dj = np.arange(image_size[1])[None, :] - source_pixel[1]
        mask = (
            (di**2 + dj**2) * ALMA_CELL_ARCSEC**2
            <= (2 * case["gaussian"]["major_arcsec"]) ** 2
        ).astype(float)
    mask_file = tmp_path / "point_mask.npy"
    np.save(mask_file, mask)
    output = tmp_path / "centre.img.zarr"
    extended = bool(case.get("gaussian")) or any(
        source.get("gaussian") for source in case.get("sources") or []
    )
    if clean_iteration_budget is None:
        clean_iteration_budget = 10_000 if extended else 1_000
    iterations_per_cycle = 500 if extended else 100
    # Preserve ten spare major cycles while allowing a larger minor-iteration budget.
    max_cycles = (
        clean_iteration_budget + iterations_per_cycle - 1
    ) // iterations_per_cycle + 10
    with dask.config.set(scheduler="synchronous"):
        image_continuum_single_field(
            ps_store=case["store"],
            image_store=str(output),
            image_params={
                "image_size": image_size,
                "cell_size": np.array([-ALMA_CELL_ARCSEC, ALMA_CELL_ARCSEC]) * arcsec,
                "phase_direction": case["phase_center"],
                "frequency_coords": case["frequencies"],
                "polarization_coords": ["I", "Q"],
                "time_coords": [0],
                "fft_padding": 1.2,
                "n_taylor_terms": n_taylor_terms,
                "reference_frequency": 100e9,
            },
            primary_beam_params={"beam_model": case["beam"]},
            imaging_weights_params={"weighting": "natural"},
            cycle_control_params={
                "primary_beam_limit": primary_beam_limit,
                "max_iter": clean_iteration_budget,
                "max_cycles": max_cycles,
                "threshold": case["flux_jy"] * 1e-8,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.5,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
                "max_iter_per_cycle": iterations_per_cycle,
            },
            deconvolver="mtmfs",
            clean_mask=str(mask_file),
            processing_set_data_group_name="base",
            single_precision_image=False,
            processing_function_threads=1,
            fft_backend="scipy",
            n_mapping_parallelism={"frequency": 2},
            restore=True,
            restoration_output="both",
            overwrite=True,
            **continuum_configuration,
        )
    image = load_image(str(output))
    for convention in RESTORED_PRODUCTS:
        restored = _restored_image(image, convention)
        np.testing.assert_array_equal(
            restored.frequency_polynomial.values, np.arange(n_taylor_terms)
        )
    return image, source_pixel


def _restored_group(image, convention):
    """Resolve one of the two registered groups when both restores were requested."""
    group_name, product_name = RESTORED_PRODUCTS[convention]
    group = image.attrs["data_groups"][group_name]
    assert group["sky"] == product_name
    return group


def _restored_image(image, convention):
    """Verify the public convention before measuring the restored coefficients."""
    restored = image[_restored_group(image, convention)["sky"]]
    assert restored.attrs["sky_convention"] == convention
    assert restored.dims == ("time", "frequency_polynomial", "polarization", "l", "m")
    return restored


# -----------------------------------------------------------------------------
# Shared analytical expectations
# -----------------------------------------------------------------------------
# Independent Airy/Gaussian formulae and channel-spectrum polynomial fits
# define the expected source fluxes, Taylor coefficients and restored profiles.


def _analytic_alma_beam(case):
    """Compute the annular-aperture power pattern without the production beam code."""
    radius = case["radius_arcsec"] * np.pi / (180 * 3600)
    x = (
        np.pi
        * case["beam"]["dish_diameter"]
        * radius
        * case["frequencies"]
        / 299792458.0
    )
    epsilon = case["beam"]["blockage_diameter"] / case["beam"]["dish_diameter"]
    safe = np.where(x == 0, 1.0, x)
    voltage = (2 * j1(safe) - 2 * epsilon * j1(epsilon * safe)) / (
        safe * (1 - epsilon**2)
    )
    return np.where(x == 0, 1.0, voltage) ** 2


def _gaussian_pixel_flux(image, shape, radius_arcsec, north_arcsec=0.0):
    """Sample the analytic unit-integrated-flux Gaussian in Jy/pixel.

    Position angle is measured north through east. Truncate at eight sigma to
    avoid predicting negligible pixels. The chosen sizes are well sampled by
    the 0.5 arcsec grid; verify its flux integral independently of imaging.
    """
    arcsec = np.pi / (180 * 3600)
    east = image.l.values[:, None] / arcsec - radius_arcsec
    north = image.m.values[None, :] / arcsec - north_arcsec
    pa = shape["pa"]
    major = east * np.sin(pa) + north * np.cos(pa)
    minor = east * np.cos(pa) - north * np.sin(pa)
    exponent = (
        4
        * np.log(2)
        * ((major / shape["major_arcsec"]) ** 2 + (minor / shape["minor_arcsec"]) ** 2)
    )
    pixel_area = (
        abs(float((image.l[1] - image.l[0]) * (image.m[1] - image.m[0]))) / arcsec**2
    )
    profile = np.where(exponent <= 32, np.exp(-exponent), 0.0)
    profile *= (
        pixel_area
        * 4
        * np.log(2)
        / (np.pi * shape["major_arcsec"] * shape["minor_arcsec"])
    )
    assert profile.sum() == pytest.approx(1.0, abs=1e-8)
    return profile


def _catalogue_source_profile(image, source):
    """Return a unit-flux point or sampled Gaussian at its catalogue position."""
    east, north = source["offset_arcsec"]
    if source.get("gaussian"):
        return _gaussian_pixel_flux(image, source["gaussian"], east, north)
    profile = np.zeros((image.sizes["l"], image.sizes["m"]))
    arcsec = np.pi / (180 * 3600)
    pixel = (
        np.argmin(abs(image.l.values / arcsec - east)),
        np.argmin(abs(image.m.values / arcsec - north)),
    )
    assert image.l.values[pixel[0]] / arcsec == pytest.approx(east, abs=1e-6)
    assert image.m.values[pixel[1]] / arcsec == pytest.approx(north, abs=1e-6)
    profile[pixel] = 1.0
    return profile


def _expected_sky_coefficients(design, intrinsic, beam, configuration):
    """Fit analytic channel data with equal weights, independently of the imager."""
    n_channel, nterms = design.shape

    def fit(spectrum):
        return np.linalg.lstsq(design, spectrum.reshape(n_channel, -1), rcond=None)[
            0
        ].reshape(nterms, *spectrum.shape[1:])

    flat_sky = fit(intrinsic)
    if configuration["continuum_mode"] == "mvc":
        # Coefficient q of A(x) I(x) uses only A_p I_(q-p), for p <= q.
        chromatic_beam = fit(beam)
        flat_noise = np.stack(
            [
                sum(chromatic_beam[p] * flat_sky[q - p] for p in range(q + 1))
                for q in range(nterms)
            ]
        )
    else:
        flat_noise = fit(intrinsic * beam)
    return {"flat_noise": flat_noise, "flat_sky": flat_sky}


def _expected_source_coefficients(case, configuration, nterms):
    """Return the exact model-basis expectations for an unresolved source."""
    design = np.vander((case["frequencies"] - 100e9) / 100e9, nterms, increasing=True)
    return _expected_sky_coefficients(
        design, case["spectrum_jy"], _analytic_alma_beam(case), configuration
    )


def _gaussian_restored_truth(image, case, configuration):
    """Fit analytic channel images and convolve with the fitted restoring beam.

    The DFT input is a sampled Gaussian in Jy/pixel, with an Airy beam evaluated
    at every pixel. MFS fits those attenuated spectra; MVC remultiplies the
    intrinsic polynomial by the chromatic beam polynomial for flat noise.
    Flat-sky truth is the intrinsic Gaussian. Convolving these coefficient images
    with a unit-peak Gaussian gives the peak expectation in Jy/beam. Total flux
    is conserved by restoration, so its truth comes from the preconvolution sum.
    """
    profile = _gaussian_pixel_flux(image, case["gaussian"], case["radius_arcsec"])
    intrinsic = case["spectrum_jy"][:, None, None] * profile[None]
    return _restored_channel_image_truth(image, case, configuration, intrinsic)


def _restored_channel_image_truth(image, case, configuration, intrinsic):
    """Independent four-term channel-image fits and Gaussian restoration oracle."""

    arcsec = np.pi / (180 * 3600)
    radius = np.hypot(image.l.values[:, None], image.m.values[None, :]) / arcsec
    beam = _analytic_alma_beam({**case, "radius_arcsec": radius[..., None]})
    beam = np.moveaxis(beam, -1, 0)
    design = np.vander((case["frequencies"] - 100e9) / 100e9, 4, increasing=True)
    fit = image[_restored_group(image, "flat_sky")["beam_fit_params_sky"]]
    fit = fit.isel({dim: 0 for dim in fit.dims if dim != "beam_params_label"})
    major, minor, pa = (
        float(fit.sel(beam_params_label=key)) for key in ("major", "minor", "pa")
    )
    assert fit.attrs["units"] == "rad"
    # Odd-sized kernel centred at zero: fftconvolve(..., mode="same") then
    # preserves the source pixel, with no even-kernel half-pixel displacement.
    di = (np.arange(2 * image.sizes["l"] - 1) - image.sizes["l"] + 1)[:, None]
    dj = (np.arange(2 * image.sizes["m"] - 1) - image.sizes["m"] + 1)[None, :]
    cell = abs(float(image.l[1] - image.l[0]))
    u = (di * np.sin(pa) - dj * np.cos(pa)) * cell
    v = (di * np.cos(pa) + dj * np.sin(pa)) * cell
    kernel = np.exp(-4 * np.log(2) * ((u / major) ** 2 + (v / minor) ** 2))
    truth = {}
    for convention, coefficients in _expected_sky_coefficients(
        design, intrinsic, beam, configuration
    ).items():
        restored = np.stack(
            [fftconvolve(plane, kernel, mode="same") for plane in coefficients]
        )
        truth[convention] = (restored, coefficients.sum(axis=(1, 2)))
    return truth


# -----------------------------------------------------------------------------
# Shared photometry and noise estimates
# -----------------------------------------------------------------------------
# Convert Jy/beam to Jy, account for aperture losses, and derive thermal
# uncertainty bounds from visibility weights and primary-beam amplification.


def _restored_peak_and_integrated_flux(image, convention):
    """Measure peak (Jy/beam) and integrated flux (Jy) of Taylor term zero.

    A Gaussian restoring beam has solid angle pi * major * minor / (4 ln 2).
    Divide the pixel sum in Jy/beam by its area in pixels to obtain Jy.
    Both restored sky and beam are selected via the registered restored group.
    """
    restored = _restored_image(image, convention).isel(
        time=0, polarization=0, frequency_polynomial=0
    )
    assert restored.dims == ("l", "m")
    beam = image[_restored_group(image, convention)["beam_fit_params_sky"]]
    beam = beam.isel({dim: 0 for dim in beam.dims if dim != "beam_params_label"})
    assert beam.attrs["units"] == "rad"
    major = float(beam.sel(beam_params_label="major"))
    minor = float(beam.sel(beam_params_label="minor"))
    assert np.isfinite([major, minor]).all() and major > 0 and minor > 0
    pixel_solid_angle = abs(
        float(
            (restored.l.values[1] - restored.l.values[0])
            * (restored.m.values[1] - restored.m.values[0])
        )
    )
    beam_solid_angle = np.pi * major * minor / (4 * np.log(2))
    peak_flux = float(restored.max(skipna=True))
    integrated_flux = (
        float(restored.sum(skipna=True)) * pixel_solid_angle / beam_solid_angle
    )
    return peak_flux, integrated_flux, restored


def _source_pixel(image, east_arcsec, north_arcsec=0.0):
    """Locate a catalogue position using image coordinates rather than grid size."""
    arcsec = np.pi / (180 * 3600)
    pixel = (
        int(np.argmin(abs(image.l.values / arcsec - east_arcsec))),
        int(np.argmin(abs(image.m.values / arcsec - north_arcsec))),
    )
    assert image.l.values[pixel[0]] / arcsec == pytest.approx(east_arcsec, abs=1e-6)
    assert image.m.values[pixel[1]] / arcsec == pytest.approx(north_arcsec, abs=1e-6)
    return pixel


def _source_aperture(image, pixel, radius_arcsec=12.0):
    """Return a 12 arcsec aperture and its Gaussian enclosed-beam area in pixels.

    Aperture correction uses the measured restoring beam, never recovered source
    flux. This permits per-source integrated flux checks without summing unrelated
    sources. The test separately verifies negligible Gaussian neighbour leakage.
    """
    group = _restored_group(image, "flat_sky")
    beam = image[group["beam_fit_params_sky"]]
    beam = beam.isel({dim: 0 for dim in beam.dims if dim != "beam_params_label"})
    major, minor, pa = (
        float(beam.sel(beam_params_label=label)) for label in ("major", "minor", "pa")
    )
    cell = abs(float(image.l.values[1] - image.l.values[0]))
    di = np.arange(image.sizes["l"])[:, None] - pixel[0]
    dj = np.arange(image.sizes["m"])[None, :] - pixel[1]
    u = di * np.sin(pa) - dj * np.cos(pa)
    v = di * np.cos(pa) + dj * np.sin(pa)
    gaussian = np.exp(
        -4 * np.log(2) * ((u * cell / major) ** 2 + (v * cell / minor) ** 2)
    )
    aperture = (di**2 + dj**2) * cell**2 <= (radius_arcsec * np.pi / (180 * 3600)) ** 2
    return aperture, gaussian[aperture].sum(), gaussian


def _thermal_image_noise(image, case, configuration):
    """Predict Taylor noise covariance from weights and beam amplification.

    This is the natural-weight dirty-image thermal covariance, not a guarantee
    of nonlinear deconvolution accuracy. Aperture bounds below allow fully
    correlated pixels. They deliberately do not estimate errors from recovered
    fluxes, inflate limits after a failure, or hide low-S/N failures.
    """
    covariance = np.zeros((4, 4))
    if case["noise_sigma_jy"] > 0:
        ps = load_processing_set(case["store"])
        data = ps[next(iter(ps))].dataset
        group = data.attrs["data_groups"]["base"]
        weights = data[group["weight"]].where(~data[group["flag"]], 0.0)
        np.testing.assert_allclose(
            weights.values, 1 / case["noise_sigma_jy"] ** 2, rtol=1e-12
        )
        channel_weights = weights.sum(
            dim=("time", "baseline_id", "polarization")
        ).values
        design = np.vander((case["frequencies"] - 100e9) / 100e9, 4, increasing=True)
        covariance = np.linalg.inv(design.T @ (channel_weights[:, None] * design))
    radius = np.hypot(image.l.values[:, None], image.m.values[None, :])
    beam = _analytic_alma_beam(
        {**case, "radius_arcsec": (radius * 180 * 3600 / np.pi)[..., None]}
    )
    # These bounds are used only inside source apertures, away from beam nulls.
    minimum_beam = np.maximum(beam.min(axis=-1), np.finfo(float).tiny)
    flat_noise = np.ones_like(minimum_beam)
    if configuration["continuum_mode"] == "mvc":
        # MVC's zeroth apparent coefficient gets the fitted zeroth beam factor
        # after undoing attenuation. Keep the same conservative noise bound.
        design = np.vander((case["frequencies"] - 100e9) / 100e9, 4, increasing=True)
        beam_zero = beam @ np.linalg.pinv(design)[0]
        flat_noise = np.maximum(1.0, np.abs(beam_zero) / minimum_beam)
    return covariance, {"flat_noise": flat_noise, "flat_sky": 1 / minimum_beam}


def _spectral_index_sigma(coefficients, covariance):
    """Propagate covariance through alpha=a1/a0 at the analytical expectation."""
    gradient = np.array(
        [
            -coefficients[1] / coefficients[0] ** 2,
            1 / coefficients[0],
            0.0,
            0.0,
        ]
    )
    return np.sqrt(gradient @ covariance @ gradient)


# -----------------------------------------------------------------------------
# 1. Central point source: total-flux sweep
# -----------------------------------------------------------------------------
# No noise, flat spectrum, 1 mJy to 10 Jy. Check peak and integrated flux in both
# skies against the injected flux, plus the peak position. Two Taylor terms.


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(1e-3, id="1mJy"),
        pytest.param(0.1, id="100mJy"),
        pytest.param(1.0, id="1Jy"),
        pytest.param(10.0, id="10Jy"),
    ],
)
def alma_centre_source(request, tmp_path_factory, alma_channel_count):
    """Simulate a flat, unpolarized phase-centre source once per total flux."""
    return _simulate_alma_point_source(
        tmp_path_factory, request.param, n_channels=alma_channel_count, request=request
    )


def test_alma_centre_point_source_flux_recovery(
    tmp_path, alma_centre_source, continuum_configuration
):
    """Check apparent/flat-sky peak and total flux over four decades."""
    case = alma_centre_source
    image, centre = _image_alma_point_source(tmp_path, case, continuum_configuration)
    for role in RESTORED_PRODUCTS:
        peak, integrated, restored = _restored_peak_and_integrated_flux(image, role)
        assert (
            np.unravel_index(np.nanargmax(restored.values), restored.shape) == centre
        ), role
        assert peak == pytest.approx(case["flux_jy"], rel=1e-4), f"{role} peak flux"
        assert integrated == pytest.approx(case["flux_jy"], rel=1e-3), (
            f"{role} integrated flux"
        )


# -----------------------------------------------------------------------------
# 2. Central point source: spectral-index sweep
# -----------------------------------------------------------------------------
# No noise, fixed 1 Jy reference flux, alpha=-2 to +2. Check Taylor coefficients,
# peak/aperture flux and alpha in both skies against cubic-fit and physical truth.


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(-2.0, id="alpha_minus2"),
        pytest.param(-1.0, id="alpha_minus1"),
        pytest.param(0.0, id="alpha0"),
        pytest.param(1.0, id="alpha1"),
        pytest.param(2.0, id="alpha2"),
    ],
)
def alma_spectral_source(request, tmp_path_factory, alma_channel_count):
    """Keep S(100 GHz) = 1 Jy while changing a noiseless power-law spectrum."""
    return _simulate_alma_point_source(
        tmp_path_factory,
        flux_jy=1.0,
        spectral_index=request.param,
        n_channels=alma_channel_count,
        request=request,
    )


def test_alma_centre_point_source_spectral_index_sweep(
    tmp_path, alma_spectral_source, continuum_configuration, record_property
):
    """Recover peak/aperture flux and slope in both skies as spectral index varies.

    Negative indices have a small, unavoidable cubic-fit bias. Check the imager
    against an independent least-squares oracle as well as the physical 1 Jy
    reference flux. Equal sampling and unit noiseless weights give equal channel
    weights. The nonnegative indices in this sweep are exactly representable.
    Use the noise sweep's 12 arcsec aperture and enclosed restoring-beam area
    so beam-corrected residuals far from the source do not enter its flux.
    """
    case = alma_spectral_source
    image, centre = _image_alma_point_source(
        tmp_path,
        case,
        continuum_configuration,
        n_taylor_terms=4,
    )
    x_frequency = (case["frequencies"] - 100e9) / 100e9
    design = np.vander(x_frequency, 4, increasing=True)
    expected_coefficients = np.linalg.lstsq(design, case["spectrum_jy"], rcond=None)[0]
    aperture, enclosed_beam_pixels, _ = _source_aperture(image, centre)
    for role in RESTORED_PRODUCTS:
        sky = _restored_image(image, role).isel(time=0, polarization=0)
        coefficients = sky.isel(l=centre[0], m=centre[1]).values
        np.testing.assert_allclose(
            coefficients,
            expected_coefficients,
            rtol=1e-4,
            atol=1e-6,
            err_msg=f"{role} Taylor coefficients",
        )
        recovered_index = coefficients[1] / coefficients[0]
        assert recovered_index == pytest.approx(case["spectral_index"], abs=0.005), (
            f"{role} spectral index"
        )

        restored = sky.isel(frequency_polynomial=0)
        peak = float(restored.max(skipna=True))
        integrated = np.nansum(restored.values[aperture]) / enclosed_beam_pixels
        record_property(f"{role}_peak_flux_jy", peak)
        record_property(f"{role}_integrated_flux_jy", integrated)
        record_property(f"{role}_fit_flux_jy", expected_coefficients[0])
        record_property(f"{role}_spectral_index", recovered_index)
        assert (
            np.unravel_index(np.nanargmax(restored.values), restored.shape) == centre
        ), role
        assert peak == pytest.approx(expected_coefficients[0], rel=1e-4), (
            f"{role} fitted peak flux"
        )
        assert integrated == pytest.approx(expected_coefficients[0], rel=1e-3), (
            f"{role} fitted integrated flux"
        )
        # At alpha=-2 the five-channel cubic fit biases the reference flux by
        # 0.111%. Allow that basis error while still checking the injected truth.
        assert peak == pytest.approx(case["flux_jy"], rel=0.002), (
            f"{role} physical peak flux"
        )
        assert integrated == pytest.approx(case["flux_jy"], rel=0.003), (
            f"{role} physical integrated flux"
        )


# -----------------------------------------------------------------------------
# 3. Central point source: three and four Taylor terms
# -----------------------------------------------------------------------------
# Exact quadratic/cubic spectra exercise every coefficient of three/four terms.
# Check coefficients, peak/total flux and alpha in both sky products, without noise.


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(3, id="nterms3_quadratic"),
        pytest.param(4, id="nterms4_cubic"),
    ],
)
def alma_taylor_source(request, tmp_path_factory, alma_channel_count):
    """Use nu**2/nu**3 so the highest fitted coefficient is nonzero and exact."""
    case = _simulate_alma_point_source(
        tmp_path_factory,
        1.0,
        spectral_index=request.param - 1,
        n_channels=alma_channel_count,
        request=request,
    )
    return {**case, "nterms": request.param}


def test_alma_point_source_taylor_terms(
    tmp_path, alma_taylor_source, continuum_configuration
):
    """Check every coefficient, peak, total flux and slope in both sky products."""
    case = alma_taylor_source
    image, pixel = _image_alma_point_source(
        tmp_path,
        case,
        continuum_configuration,
        n_taylor_terms=case["nterms"],
    )
    # (nu/nu0)**p = (1+x)**p: independent exact binomial coefficients.
    expected = np.array(
        [1.0, 2.0, 1.0] if case["nterms"] == 3 else [1.0, 3.0, 3.0, 1.0]
    )
    failures = []
    for role in RESTORED_PRODUCTS:
        measured = (
            _restored_image(image, role)
            .isel(time=0, polarization=0, l=pixel[0], m=pixel[1])
            .values
        )
        peak, total, _ = _restored_peak_and_integrated_flux(image, role)
        if not np.allclose(measured, expected, rtol=1e-4, atol=1e-6):
            failures.append(
                f"{role} coefficients: recovered={measured}, expected={expected}"
            )
        for quantity, actual, truth, tolerance in (
            ("peak flux", peak, 1.0, 1e-4),
            ("integrated flux", total, 1.0, 1e-3),
            (
                "spectral index",
                measured[1] / measured[0],
                case["spectral_index"],
                0.005,
            ),
        ):
            if not np.isfinite(actual) or abs(actual - truth) > tolerance:
                failures.append(
                    f"{role} {quantity}: recovered={actual:.8g}, expected={truth:.8g}"
                )
    assert not failures, "\n".join(failures)


# -----------------------------------------------------------------------------
# 4. Central point source: thermal-noise sweep
# -----------------------------------------------------------------------------
# Fixed 1 Jy and alpha=-1; RMS=0, 0.01, 0.1, 0.3 and 1 Jy per visibility
# real/imaginary component. Check both skies against truth and a noisy visibility
# fit, with weight-based uncertainty bounds. Four Taylor terms.


@pytest.fixture(
    scope="module",
    params=VISIBILITY_NOISE_RMS_JY,
    ids=lambda sigma: f"visibility_rms_{sigma:g}Jy",
)
def alma_noisy_centre_source(request, tmp_path_factory, alma_channel_count):
    """Increase thermal noise at fixed 1 Jy reference flux and alpha=-1."""
    return _simulate_alma_point_source(
        tmp_path_factory,
        1.0,
        spectral_index=-1.0,
        noise_sigma_jy=request.param,
        n_channels=alma_channel_count,
        request=request,
    )


def test_alma_centre_point_source_noise_sweep(
    tmp_path, alma_noisy_centre_source, continuum_configuration, record_property
):
    """Check flux and spectral recovery against truth as thermal noise increases.

    Four Taylor terms, natural weighting and a known central source mask. Each
    noisy simulation uses the same seeded unit noise scaled to its requested
    real/imaginary visibility RMS. Infer coefficient covariance from the actual
    visibility weights, not from the recovered errors. Use five-sigma bounds
    about the noiseless polynomial fit, retaining a separate strict comparison
    with the weighted channel means of this particular noise realization.

    Measure peak at the known position to avoid noise-selection bias. Measure
    total flux in a 12 arcsec aperture corrected for the restoring beam. Its
    noise bound conservatively allows fully correlated pixel errors, including
    the primary-beam amplification across the aperture for flat sky. Do not sum
    the entire noisy image to estimate a single source's flux. Record recovery
    and uncertainties in pytest's JUnit properties for comparisons across RMS.
    """
    case = alma_noisy_centre_source
    ps = load_processing_set(case["store"])
    visibility = ps[next(iter(ps))].dataset
    group = visibility.attrs["data_groups"]["base"]
    data = (
        visibility[group["correlated_data"]]
        .transpose("time", "baseline_id", "frequency", "polarization")
        .values
    )
    weights = (
        visibility[group["weight"]]
        .transpose("time", "baseline_id", "frequency", "polarization")
        .values
    )
    flags = (
        visibility[group["flag"]]
        .transpose("time", "baseline_id", "frequency", "polarization")
        .values
    )
    weights = np.where(flags, 0.0, weights)
    channel_weights = weights.sum(axis=(0, 1, 3))
    assert np.all(channel_weights > 0)
    if case["noise_sigma_jy"] > 0:
        np.testing.assert_allclose(weights, 1 / case["noise_sigma_jy"] ** 2, rtol=1e-12)
    channel_means = (data.real * weights).sum(axis=(0, 1, 3)) / channel_weights
    design = np.vander((case["frequencies"] - 100e9) / 100e9, 4, increasing=True)
    root_weights = np.sqrt(channel_weights)
    noisy_coefficients = np.linalg.lstsq(
        design * root_weights[:, None], channel_means * root_weights, rcond=None
    )[0]
    expected = np.linalg.lstsq(design, case["spectrum_jy"], rcond=None)[0]
    covariance = (
        np.linalg.inv(design.T @ (channel_weights[:, None] * design))
        if case["noise_sigma_jy"] > 0
        else np.zeros((4, 4))
    )
    flux_sigma = np.sqrt(covariance[0, 0])
    gradient = np.array([-expected[1] / expected[0] ** 2, 1 / expected[0], 0, 0])
    alpha_sigma = np.sqrt(gradient @ covariance @ gradient)
    record_property("visibility_rms_jy", case["noise_sigma_jy"])
    record_property("reference_flux_sigma_jy", flux_sigma)
    record_property("spectral_index_sigma", alpha_sigma)
    image, pixel = _image_alma_point_source(
        tmp_path,
        case,
        continuum_configuration,
        n_taylor_terms=4,
        primary_beam_limit=0.1,
    )
    aperture, enclosed_beam_pixels, _ = _source_aperture(image, pixel)
    radius = np.hypot(image.l.values[:, None], image.m.values[None, :])
    channel_beam = _analytic_alma_beam(
        {**case, "radius_arcsec": (radius * 180 * 3600 / np.pi)[..., None]}
    )
    flat_sky_amplification = 1 / np.min(channel_beam[aperture])
    failures = []
    for role in RESTORED_PRODUCTS:
        planes = _restored_image(image, role).isel(time=0, polarization=0).values
        coefficients = planes[:, pixel[0], pixel[1]]
        peak = coefficients[0]
        total = np.nansum(planes[0][aperture]) / enclosed_beam_pixels
        alpha = coefficients[1] / coefficients[0]
        amplification = flat_sky_amplification if role == "flat_sky" else 1.0
        total_sigma_bound = (
            flux_sigma * aperture.sum() / enclosed_beam_pixels * amplification
        )
        for name, value in (
            ("peak_flux_jy", peak),
            ("total_flux_jy", total),
            ("spectral_index", alpha),
        ):
            record_property(f"{role}_{name}", value)
        if not np.allclose(coefficients, noisy_coefficients, rtol=1e-3, atol=1e-5):
            failures.append(
                f"{role} coefficients: recovered={coefficients}, visibility-fit={noisy_coefficients}"
            )
        for name, actual, truth, tolerance in (
            ("peak flux", peak, expected[0], 1e-4 + 5 * flux_sigma),
            ("integrated flux", total, expected[0], 1e-3 + 5 * total_sigma_bound),
            (
                "spectral index",
                alpha,
                expected[1] / expected[0],
                0.005 + 5 * alpha_sigma,
            ),
        ):
            if not np.isfinite(actual) or abs(actual - truth) > tolerance:
                failures.append(
                    f"{role} {name}: recovered={actual:.8g}, expected={truth:.8g}, tolerance={tolerance:.3g}"
                )
    assert not failures, "\n".join(failures)


# -----------------------------------------------------------------------------
# 5. Off-axis point source: primary-beam sweep
# -----------------------------------------------------------------------------
# Flat, noiseless 1 Jy source at offsets 0 to 42 arcsec. Check peak/total flux,
# alpha in both skies and beam-support blanking in flat sky. Four Taylor terms; both
# methods' flat-noise spectra include chromatic primary-beam attenuation.
# Stop at 42 arcsec to avoid testing total flux from a clipped restoring beam.
#
# Exclude channel_psf at 42 arcsec. In this 80–120 GHz C-3 setup,
# the channel beams differ too much from the common beam at that offset
# for the minor-cycle approximation A_nu / A_common ≈ 1 to be reliable.
# Keep 42 arcsec in MFS and local_beam_moments, and keep channel_psf at the
# smaller offsets. This radius is specific to this setup, not a general cutoff.


@pytest.fixture(scope="module")
def alma_offset_arcsec(request):
    """Return one source offset from the existing ALMA primary-beam sweep."""
    return request.param


@pytest.fixture(scope="module")
def alma_off_axis_source(
    request, alma_offset_arcsec, tmp_path_factory, alma_channel_count
):
    """Share one noiseless, flat 1 Jy simulation per offset across the three modes."""
    return _simulate_alma_point_source(
        tmp_path_factory,
        flux_jy=1.0,
        radius_arcsec=alma_offset_arcsec,
        n_channels=alma_channel_count,
        request=request,
    )


@pytest.mark.parametrize(
    ("alma_offset_arcsec", "continuum_configuration"),
    [
        pytest.param(radius, configuration, id=f"offset_{radius:02d}arcsec-{mode}")
        for radius in ALMA_OFF_AXIS_RADII_ARCSEC
        for mode, configuration in CONTINUUM_CONFIGURATIONS.items()
        if (radius, mode) != (42, "mvc_channel_psf")
    ],
    indirect=True,
    scope="module",
)
def test_alma_flat_spectrum_off_axis_sweep(
    tmp_path, alma_off_axis_source, continuum_configuration, record_property
):
    """Check peak, total flux and spectral index for apparent and flat sky.

    Flat sky has the intrinsic slope of zero. Flat noise has a chromatic slope:
    MFS fits the attenuated spectrum directly, and MVC applies the fitted
    chromatic beam to the intrinsic Taylor coefficients for restoration.
    """
    case = alma_off_axis_source
    beam_limit = 0.1
    image, pixel = _image_alma_point_source(
        tmp_path,
        case,
        continuum_configuration,
        n_taylor_terms=4,
        image_size=ALMA_FIELD_IMAGE_SIZE,
        primary_beam_limit=beam_limit,
    )
    expectations = _expected_source_coefficients(case, continuum_configuration, 4)
    failures = []
    for convention, expected in expectations.items():
        peak, total, plane = _restored_peak_and_integrated_flux(image, convention)
        coefficients = (
            _restored_image(image, convention)
            .isel(time=0, polarization=0, l=pixel[0], m=pixel[1])
            .values
        )
        recovered_index = coefficients[1] / coefficients[0]
        expected_index = expected[1] / expected[0]
        for name, value in (
            ("peak_flux_jy", peak),
            ("integrated_flux_jy", total),
            ("fit_flux_jy", expected[0]),
            ("spectral_index", recovered_index),
            ("fit_spectral_index", expected_index),
        ):
            record_property(f"{convention}_{name}", value)
        for quantity, actual, truth, tolerance in (
            ("peak flux", peak, expected[0], 0.01 * abs(expected[0])),
            ("integrated flux", total, expected[0], 0.01 * abs(expected[0])),
            ("spectral index", recovered_index, expected_index, 0.05),
        ):
            if not np.isfinite(actual) or abs(actual - truth) > tolerance:
                failures.append(
                    f"{convention} {quantity}: recovered={actual:.8g}, "
                    f"expected={truth:.8g}, tolerance={tolerance:.3g}"
                )
        if np.unravel_index(np.nanargmax(plane.values), plane.shape) != pixel:
            failures.append(
                f"{convention} peak is not at the simulated source pixel {pixel}"
            )
    flat = _restored_image(image, "flat_sky")
    # Follow a diameter through the beam, including the pixels on either
    # side of the cutoff. The simulated channels have equal imaging weights.
    radius_arcsec = np.abs(np.rad2deg(flat.l.values)) * 3600
    channel_beams = _analytic_alma_beam(
        {**case, "radius_arcsec": radius_arcsec[:, None]}
    )
    if continuum_configuration["continuum_mode"] == "mfs":
        # Flat-sky division uses the fitted zeroth-order physical beam.
        design = np.vander((case["frequencies"] - 100e9) / 100e9, 4, increasing=True)
        beam = np.linalg.lstsq(design, channel_beams.T, rcond=None)[0][0]
    else:
        # MVC averages the clipped channel beams over all channel weights.
        beam = np.where(channel_beams > beam_limit, channel_beams, 0.0).mean(axis=1)
    supported = beam > beam_limit
    diameter = flat.isel(time=0, polarization=0, m=flat.sizes["m"] // 2).values
    assert np.isfinite(diameter[:, supported]).all()
    assert np.isnan(diameter[:, ~supported]).all()
    assert flat.isel(time=0, polarization=0, l=0, m=0).isnull().all()
    assert not failures, "\n".join(failures)


# -----------------------------------------------------------------------------
# 6. Multiple point sources: different fluxes and spectra
# -----------------------------------------------------------------------------
# Five separated noiseless points. Check each peak, aperture-corrected total
# flux and alpha in both skies, including a neighbour-leakage check. Four terms.


@pytest.fixture(scope="module")
def alma_multiple_sources(request, tmp_path_factory, alma_channel_count):
    """Place five different power laws across a noiseless ALMA field."""
    sources = [
        {"offset_arcsec": offset, "flux_jy": flux, "spectral_index": alpha}
        for offset, flux, alpha in (
            ((0, 0), 1.0, 0.0),
            ((-30, -24), 0.1, -1.0),
            ((30, 24), 0.5, -0.7),
            ((-24, 30), 0.05, 1.0),
            ((24, -30), 2.0, 2.0),
        )
    ]
    case = _simulate_alma_point_source(
        tmp_path_factory,
        flux_jy=min(s["flux_jy"] for s in sources),
        sources=sources,
        n_channels=alma_channel_count,
        request=request,
    )
    return {**case, "sources": sources}


def test_alma_multiple_point_sources(
    tmp_path, alma_multiple_sources, continuum_configuration
):
    """Recover each source's peak, aperture-integrated flux and spectral index.

    Both sky conventions use independent channel-spectrum fits as truth. Flat
    noise includes the chromatic beam; flat sky uses the intrinsic spectrum.
    Noninteger power laws
    also have a small, explicitly modelled polynomial approximation error.
    """
    case = alma_multiple_sources
    image, _ = _image_alma_point_source(
        tmp_path,
        case,
        continuum_configuration,
        n_taylor_terms=4,
        image_size=ALMA_FIELD_IMAGE_SIZE,
        primary_beam_limit=0.1,
    )
    truths = []
    for source in case["sources"]:
        east, north = source["offset_arcsec"]
        pixel = _source_pixel(image, east, north)
        source_case = {
            **case,
            **source,
            "radius_arcsec": np.hypot(east, north),
            "spectrum_jy": source["flux_jy"]
            * (case["frequencies"] / 100e9) ** source["spectral_index"],
        }
        truths.append(
            (
                pixel,
                _expected_source_coefficients(source_case, continuum_configuration, 4),
            )
        )
    apertures = [_source_aperture(image, pixel) for pixel, _ in truths]
    failures = []
    for index, ((pixel, expected), (aperture, area, _)) in enumerate(
        zip(truths, apertures, strict=True)
    ):
        for role, coefficients in expected.items():
            plane = _restored_image(image, role).isel(time=0, polarization=0)
            measured = plane.isel(l=pixel[0], m=pixel[1]).values
            peak = measured[0]
            total = (
                np.nansum(plane.isel(frequency_polynomial=0).values[aperture]) / area
            )
            alpha = measured[1] / peak
            leakage = sum(
                other_expected[role][0] * other_gaussian[aperture].sum() / area
                for other_index, (
                    (_, other_expected),
                    (_, _, other_gaussian),
                ) in enumerate(zip(truths, apertures, strict=True))
                if other_index != index
            )
            if leakage > 0.001 * abs(coefficients[0]):
                failures.append(
                    f"source {index} {role}: aperture neighbour leakage {leakage:.6g}"
                )
            for quantity, actual, truth, tolerance in (
                ("peak flux", peak, coefficients[0], 0.01 * abs(coefficients[0])),
                (
                    "integrated flux",
                    total,
                    coefficients[0],
                    0.01 * abs(coefficients[0]),
                ),
                ("spectral index", alpha, coefficients[1] / coefficients[0], 0.05),
            ):
                if not np.isfinite(actual) or abs(actual - truth) > tolerance:
                    failures.append(
                        f"source {index} {role} {quantity}: recovered={actual:.8g}, expected={truth:.8g}"
                    )
    assert not failures, "\n".join(failures)


# -----------------------------------------------------------------------------
# 7. Extended Gaussians: shapes, positions, spectra and noise
# -----------------------------------------------------------------------------
# Circular/elliptical Gaussians, centre/off-axis, different fluxes and alpha,
# and all five noise levels. Check both skies for beam-convolved peak, total flux
# and peak/integrated alpha. Four terms; noisy photometry uses fixed apertures.


@pytest.fixture(
    scope="module",
    params=[
        pytest.param((8.0, 8.0, 0.0, 1.0, 0.0, 0), id="circular_flat_centre"),
        pytest.param((12.0, 6.0, 0.6, 0.5, -1.0, 0), id="elliptical_falling_centre"),
        pytest.param((8.0, 8.0, 0.0, 2.0, 2.0, 24), id="circular_rising_off_axis"),
        pytest.param((12.0, 6.0, 0.6, 1.0, -1.0, 24), id="elliptical_falling_off_axis"),
    ],
)
def alma_gaussian_source(
    request, tmp_path_factory, visibility_noise_sigma_jy, alma_channel_count
):
    """Circular/elliptical Gaussians, several fluxes/slopes, centre and off-axis."""
    major, minor, pa, flux, alpha, radius = request.param
    return _simulate_alma_point_source(
        tmp_path_factory,
        flux,
        spectral_index=alpha,
        radius_arcsec=radius,
        gaussian={"major_arcsec": major, "minor_arcsec": minor, "pa": pa},
        noise_sigma_jy=visibility_noise_sigma_jy,
        n_channels=alma_channel_count,
        request=request,
    )


def test_alma_extended_gaussian_source(
    tmp_path, alma_gaussian_source, continuum_configuration, record_property
):
    """Check total/peak flux and peak/integrated spectral index in both skies.

    Natural weighting, four Taylor terms, the shared five-level noise sweep.
    Analytical channel-image fits separate spectral approximation from imaging
    errors. Noisy cases use fixed peak positions, aperture photometry, and
    weight-based five-sigma bounds; zero noise retains the original checks.
    Noiseless elliptical sources need a deeper CLEAN budget to recover the
    integrated spectrum in their weak wings. The extended peak expectation
    includes the restoring beam and differs from total source flux.
    """
    case = alma_gaussian_source
    profile = case["gaussian"]
    noiseless_ellipse = (
        case["noise_sigma_jy"] == 0
        and profile["major_arcsec"] != profile["minor_arcsec"]
    )
    image, _ = _image_alma_point_source(
        tmp_path,
        case,
        continuum_configuration,
        n_taylor_terms=4,
        image_size=ALMA_FIELD_IMAGE_SIZE,
        primary_beam_limit=0.1,
        clean_iteration_budget=30_000 if noiseless_ellipse else None,
    )
    truth = _gaussian_restored_truth(image, case, continuum_configuration)
    covariance, amplification = _thermal_image_noise(
        image, case, continuum_configuration
    )
    record_property("visibility_rms_jy", case["noise_sigma_jy"])
    failures = []
    for role, (expected, expected_totals) in truth.items():
        peak, total, _ = _restored_peak_and_integrated_flux(image, role)
        planes = _restored_image(image, role).isel(time=0, polarization=0).values
        pixel = np.unravel_index(np.argmax(expected[0]), expected[0].shape)
        alpha = planes[1][pixel] / planes[0][pixel]
        integrated_alpha = np.nansum(planes[1]) / np.nansum(planes[0])
        flux_sigma = np.sqrt(covariance[0, 0]) * amplification[role][pixel]
        alpha_sigma = (
            _spectral_index_sigma(expected[:, pixel[0], pixel[1]], covariance)
            * amplification[role][pixel]
        )
        total_sigma = integrated_alpha_sigma = 0.0
        if case["noise_sigma_jy"] > 0:
            source_pixel = _source_pixel(image, case["radius_arcsec"])
            aperture, _, _ = _source_aperture(image, source_pixel)
            expected_aperture = expected[:, aperture].sum(axis=1)
            effective_area = expected_aperture[0] / expected_totals[0]
            measured_aperture = np.nansum(planes[:, aperture], axis=1)
            # Keep the original whole-image, noiseless checks. In noisy images
            # use a fixed source aperture and an analytical enclosed-flux correction.
            peak = planes[0][pixel]
            total = measured_aperture[0] / effective_area
            integrated_alpha = measured_aperture[1] / measured_aperture[0]
            noise_sum = amplification[role][aperture].sum()
            total_sigma = np.sqrt(covariance[0, 0]) * noise_sum / effective_area
            integrated_alpha_sigma = (
                _spectral_index_sigma(expected_aperture, covariance) * noise_sum
            )
            expected_integrated_alpha = expected_aperture[1] / expected_aperture[0]
        else:
            expected_integrated_alpha = expected_totals[1] / expected_totals[0]
        for name, value in (
            ("peak_flux_jy", peak),
            ("total_flux_jy", total),
            ("spectral_index", alpha),
            ("integrated_spectral_index", integrated_alpha),
            ("peak_flux_sigma_jy", flux_sigma),
            ("total_flux_sigma_bound_jy", total_sigma),
            ("spectral_index_sigma", alpha_sigma),
        ):
            record_property(f"{role}_{name}", value)
        for quantity, actual, target, tolerance in (
            (
                "peak flux",
                peak,
                expected[0].max(),
                0.02 * expected[0].max() + 5 * flux_sigma,
            ),
            (
                "integrated flux",
                total,
                expected_totals[0],
                0.02 * abs(expected_totals[0]) + 5 * total_sigma,
            ),
            (
                "peak spectral index",
                alpha,
                expected[1][pixel] / expected[0][pixel],
                0.05 + 5 * alpha_sigma,
            ),
            (
                "integrated spectral index",
                integrated_alpha,
                expected_integrated_alpha,
                0.05 + 5 * integrated_alpha_sigma,
            ),
        ):
            if not np.isfinite(actual) or abs(actual - target) > tolerance:
                failures.append(
                    f"{role} {quantity}: recovered={actual:.8g}, expected={target:.8g}, tolerance={tolerance:.3g}"
                )
    assert not failures, "\n".join(failures)


# -----------------------------------------------------------------------------
# 8. Mixed point/Gaussian field: component and field recovery
# -----------------------------------------------------------------------------
# Two points and two Gaussians with different fluxes and alpha, at all five
# noise levels. Check each component and the summed field in both skies, using
# analytical restoration/aperture corrections and four Taylor terms.

MIN_MIXED_FIELD_SPECTRAL_SNR = 5.0


@pytest.fixture(scope="module")
def alma_mixed_sources(
    request, tmp_path_factory, visibility_noise_sigma_jy, alma_channel_count
):
    """Two points and two resolved Gaussians with distinct fluxes and slopes."""
    sources = [
        {
            "name": "flat_point",
            "offset_arcsec": (-24, -24),
            "flux_jy": 1.0,
            "spectral_index": 0.0,
        },
        {
            "name": "falling_point",
            "offset_arcsec": (24, 24),
            "flux_jy": 0.15,
            "spectral_index": -1.5,
        },
        {
            "name": "rising_circular_gaussian",
            "offset_arcsec": (-24, 24),
            "flux_jy": 0.6,
            "spectral_index": 2.0,
            "gaussian": {"major_arcsec": 8.0, "minor_arcsec": 8.0, "pa": 0.0},
        },
        {
            "name": "falling_elliptical_gaussian",
            "offset_arcsec": (24, -24),
            "flux_jy": 0.3,
            "spectral_index": -0.7,
            "gaussian": {"major_arcsec": 10.0, "minor_arcsec": 6.0, "pa": 0.6},
        },
    ]
    return _simulate_alma_point_source(
        tmp_path_factory,
        flux_jy=min(s["flux_jy"] for s in sources),
        sources=sources,
        noise_sigma_jy=visibility_noise_sigma_jy,
        n_channels=alma_channel_count,
        request=request,
    )


def test_alma_mixed_point_and_gaussian_sources(
    tmp_path, alma_mixed_sources, continuum_configuration, record_property
):
    """Recover component photometry/spectra and the summed field in both skies.

    Predict the complete mixed sky by DFT with spatially varying primary beam.
    Independently fit each component's channel images and restore analytically.
    Per-source integrated flux uses a 12 arcsec aperture with the enclosed-flux
    correction predicted by its known shape and the measured restoring beam.
    Verify negligible neighbour contamination before interpreting that aperture
    as a single source. No recovered flux is used in the aperture correction.
    Sweep the same five seeded noise levels as the central point source. In
    noisy fields measure peak at its analytical location and derive uncertainty
    bounds from weights. Sum aperture-corrected component fluxes for the noisy
    field total, retaining whole-image checks at zero noise. The noiseless
    field uses 30,000 CLEAN iterations to recover the aperture spectrum of
    the faint elliptical component. Only check a component's spectral index
    when its expected Taylor-0 signal-to-noise is at least five, evaluated
    separately at the peak and in the aperture. Use the analytical truth and
    visibility-derived noise, not the recovered flux, for this decision.
    All component flux and field-level checks remain active.
    """
    case = alma_mixed_sources
    record_property("visibility_rms_jy", case["noise_sigma_jy"])
    image, _ = _image_alma_point_source(
        tmp_path,
        case,
        continuum_configuration,
        n_taylor_terms=4,
        image_size=ALMA_FIELD_IMAGE_SIZE,
        primary_beam_limit=0.1,
        clean_iteration_budget=30_000 if case["noise_sigma_jy"] == 0 else None,
    )
    covariance, amplification = _thermal_image_noise(
        image, case, continuum_configuration
    )
    truths = []
    for source in case["sources"]:
        profile = _catalogue_source_profile(image, source)
        intrinsic = (
            source["flux_jy"]
            * (case["frequencies"][:, None, None] / 100e9) ** source["spectral_index"]
            * profile[None]
        )
        truths.append(
            _restored_channel_image_truth(
                image, case, continuum_configuration, intrinsic
            )
        )
    fit = image[_restored_group(image, "flat_sky")["beam_fit_params_sky"]]
    fit = fit.isel({dim: 0 for dim in fit.dims if dim != "beam_params_label"})
    cell_area = abs(float((image.l[1] - image.l[0]) * (image.m[1] - image.m[0])))
    beam_area_pixels = (
        np.pi
        * float(fit.sel(beam_params_label="major"))
        * float(fit.sel(beam_params_label="minor"))
        / (4 * np.log(2) * cell_area)
    )
    failures = []
    taylor_zero_sigma = np.sqrt(covariance[0, 0])

    def check(label, actual, target, tolerance):
        if not np.isfinite(actual) or abs(actual - target) > tolerance:
            failures.append(
                f"{label}: recovered={actual:.8g}, expected={target:.8g}, "
                f"tolerance={tolerance:.3g}"
            )

    def check_source_spectral_index(label, measured, expected, noise_scale):
        expected_flux = abs(expected[0])
        noise = taylor_zero_sigma * noise_scale
        assert np.isfinite([expected_flux, noise]).all()
        if noise == 0:
            expected_snr = np.inf if expected_flux > 0 else 0.0
        else:
            expected_snr = expected_flux / noise
        if expected_snr < MIN_MIXED_FIELD_SPECTRAL_SNR:
            return np.nan, np.nan, expected_snr

        # A detected source with a zero recovered denominator still fails.
        alpha = measured[1] / measured[0] if measured[0] != 0 else np.nan
        alpha_sigma = _spectral_index_sigma(expected, covariance) * noise_scale
        check(label, alpha, expected[1] / expected[0], 0.05 + 5 * alpha_sigma)
        return alpha, alpha_sigma, expected_snr

    for role in RESTORED_PRODUCTS:
        planes = _restored_image(image, role).isel(time=0, polarization=0).values
        field_coefficients = np.zeros(4)
        field_noise_scale = 0.0
        for index, source in enumerate(case["sources"]):
            expected, totals = truths[index][role]
            east, north = source["offset_arcsec"]
            source_pixel = _source_pixel(image, east, north)
            aperture, _, _ = _source_aperture(image, source_pixel)
            expected_aperture = expected[:, aperture].sum(axis=1)
            enclosed_fraction = expected_aperture[0] / beam_area_pixels / totals[0]
            assert 0 < enclosed_fraction <= 1.001
            neighbour_flux = sum(
                truth[role][0][0][aperture].sum()
                for other_index, truth in enumerate(truths)
                if other_index != index
            )
            check(
                f"{source['name']} {role} neighbour leakage fraction",
                neighbour_flux / expected_aperture[0],
                0.0,
                0.001,
            )
            pixel = np.unravel_index(np.argmax(expected[0]), expected[0].shape)
            measured_aperture = np.nansum(planes[:, aperture], axis=1)
            label = f"{source['name']} {role}"
            effective_area = beam_area_pixels * enclosed_fraction
            measured_coefficients = measured_aperture / effective_area
            field_coefficients += measured_coefficients
            noise_sum = amplification[role][aperture].sum()
            field_noise_scale += noise_sum / effective_area
            peak = (
                planes[0][pixel]
                if case["noise_sigma_jy"] > 0
                else np.nanmax(planes[0][aperture])
            )
            peak_sigma = taylor_zero_sigma * amplification[role][pixel]
            total_sigma = taylor_zero_sigma * noise_sum / effective_area
            alpha, alpha_sigma, peak_snr = check_source_spectral_index(
                f"{label} peak spectral index",
                planes[:, pixel[0], pixel[1]],
                expected[:, pixel[0], pixel[1]],
                amplification[role][pixel],
            )
            aperture_alpha, _, aperture_snr = check_source_spectral_index(
                f"{label} aperture spectral index",
                measured_aperture,
                expected_aperture,
                noise_sum,
            )
            for name, value in (
                ("peak_flux_jy", peak),
                ("total_flux_jy", measured_coefficients[0]),
                ("spectral_index", alpha),
                ("aperture_spectral_index", aperture_alpha),
                ("peak_expected_taylor0_snr", peak_snr),
                ("aperture_expected_taylor0_snr", aperture_snr),
                ("peak_sigma_jy", peak_sigma),
                ("total_sigma_bound_jy", total_sigma),
                ("spectral_index_sigma", alpha_sigma),
            ):
                record_property(f"{source['name']}_{role}_{name}", value)
            check(
                f"{label} peak flux",
                peak,
                expected[0].max(),
                0.02 * expected[0].max() + 5 * peak_sigma,
            )
            check(
                f"{label} integrated flux",
                measured_aperture[0] / beam_area_pixels / enclosed_fraction,
                totals[0],
                0.02 * abs(totals[0]) + 5 * total_sigma,
            )
        expected_totals = sum(truth[role][1] for truth in truths)
        _, field_flux, _ = _restored_peak_and_integrated_flux(image, role)
        field_alpha = np.nansum(planes[1]) / np.nansum(planes[0])
        if case["noise_sigma_jy"] > 0:
            field_flux = field_coefficients[0]
            field_alpha = field_coefficients[1] / field_coefficients[0]
        field_flux_sigma = np.sqrt(covariance[0, 0]) * field_noise_scale
        field_alpha_sigma = (
            _spectral_index_sigma(expected_totals, covariance) * field_noise_scale
        )
        record_property(f"field_{role}_total_flux_jy", field_flux)
        record_property(f"field_{role}_spectral_index", field_alpha)
        check(
            f"field {role} integrated flux",
            field_flux,
            expected_totals[0],
            0.02 * abs(expected_totals[0]) + 5 * field_flux_sigma,
        )
        check(
            f"field {role} integrated spectral index",
            field_alpha,
            expected_totals[1] / expected_totals[0],
            0.05 + 5 * field_alpha_sigma,
        )
    assert not failures, "\n".join(failures)
