"""Component test: simulate an MSv4 with the simulator and image it with AstroVIPER.

Checks that the simulated visibilities / uvw are self-consistent with AstroVIPER's
imaging convention (the point source lands on the expected pixel with the
beam-attenuated flux) and that the thermal-noise level matches theory.
"""

import numpy as np
from astropy.coordinates import SkyCoord
from xradio.image import load_image
from xradio.measurement_set import load_processing_set, open_processing_set
from xradio.schema.check import check_datatree

import astroviper.distributed_applications as distributed_applications
from astroviper.distributed_applications.imaging import image_cube_single_field
from astroviper.processing_functions.antenna_beams.airy_disk import airy_disk_response
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    celestial_coord_to_sin_pixel,
    sin_project,
)
from astroviper.processing_functions.image_analysis.primary_beam_annulus_statistics import (
    calculate_primary_beam_annulus_statistics,
)
from astroviper.processing_functions.image_analysis.statistics.chauvenet import (
    chauvenet_sample,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)
from tests.utils.continuum_images import apparent_model_and_residual_for_numerics

PHASE_CENTER = SkyCoord(ra="19h59m28.5s", dec="+40d44m01.5s", frame="fk5")
SOURCE = SkyCoord(ra="19h59m50.51793355s", dec="+40d48m11.3694551s", frame="fk5")
PC = np.array([PHASE_CENTER.ra.rad, PHASE_CENTER.dec.rad])
SRC = np.array([SOURCE.ra.rad, SOURCE.dec.rad])
IMAGE_SIZE = [200, 200]
PRIMARY_BEAM_LIMIT = 0.2
CELL_SIZE = np.array([-8.0, 8.0]) * np.pi / (180 * 3600)


def simulate(tmp_path, name, flux, noise_params=None, sky_image_params=None):
    ant = read_telescope_layout("vla.d")
    result = distributed_applications.simulation.simulate_processing_set(
        ps_store=str(tmp_path / f"{name}.ps.zarr"),
        antenna_xds=ant,
        time_params={
            "time_start": "2019-10-03T19:00:00.000",
            "time_delta": 1800.0,
            "n_samples": 6,
        },
        frequency_params={
            "freq_start": 3e9,
            "freq_delta": 0.4e9,
            "n_channels": 2,
            "channel_width": 1e7,
        },
        polarization=["RR", "LL"],
        point_source_flux=np.array([flux, 0, 0, flux])[None, None, None, :],
        point_source_ra_dec=SRC[None, None, :],
        phase_center_ra_dec=PC[None, :],
        beam_models=[airy_disk_model("vla_nvss")],
        beam_model_map=np.zeros(27, int),
        noise_params=noise_params,
        sky_image_params=sky_image_params,
        n_time_chunks=2,
        n_frequency_chunks=2,
        overwrite=True,
    )
    # the written processing set must be a valid MSv4 (XRADIO schema checker)
    issues = check_datatree(open_processing_set(result["ps_store"]))
    assert str(issues) == "No schema issues found", str(issues)
    return result


def image(tmp_path, ps_store, name, **restoration_options):
    ps_xdt = open_processing_set(ps_store)
    combined = ps_xdt.xr_ps.get_combined_field_and_source_xds()
    phase_direction = combined.FIELD_PHASE_CENTER_DIRECTION.sel(
        field_name=combined.attrs["center_field_name"]
    ).values
    image_params = {
        "image_size": IMAGE_SIZE,
        "cell_size": CELL_SIZE,
        "phase_direction": phase_direction,
        "frequency_coords": ps_xdt.xr_ps.get_freq_axis().values,
        "polarization_coords": ["I", "V"],
        "time_coords": [0],
        "fft_padding": 1.2,
        "cpp_gridder": True,
    }
    image_store = str(tmp_path / f"{name}.img.zarr")
    image_cube_single_field(
        ps_store=ps_store,
        image_store=image_store,
        image_params=image_params,
        instrument_polarization_basis="circular",
        imaging_weights_params={
            "weighting": "natural",
            "robust": 0.5,
            "casa_weighting_implementation": True,
        },
        cycle_control_params={
            "max_iter": 0,
            "max_cycles": 0,
            "threshold": 0.0,
            "primary_beam_limit": PRIMARY_BEAM_LIMIT,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.5,
            "max_iter_per_cycle": -1,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },  # fmt: skip
        gridder="anti_alias",
        deconvolver="hogbom_many_threads",
        scan_intents="OBSERVE_TARGET#ON_SOURCE",
        image_data_variables_keep=[
            "sky_residual",
            "point_spread_function",
            "primary_beam",
        ],
        processing_set_data_group_name="base",
        single_precision_image=False,
        processing_function_threads=1,
        n_mapping_parallelism={"frequency": 2},
        overwrite=True,
        **restoration_options,
    )
    return load_image(image_store)


def apparent_residual(img):
    """Select the published beam support before measuring apparent flux or noise."""
    beam = img.PRIMARY_BEAM.values[0]
    assert img.attrs["public_image_convention"] == "flat_sky"
    support = np.isfinite(beam) & (beam > PRIMARY_BEAM_LIMIT)
    public = img.SKY_RESIDUAL.values[0]
    np.testing.assert_array_equal(np.isfinite(public), support)
    assert np.isnan(public[~support]).all()
    apparent = apparent_model_and_residual_for_numerics(img).SKY_RESIDUAL.values[0]
    return np.ma.array(apparent, mask=~support)


def test_point_source_lands_on_expected_pixel(tmp_path):
    truth_store = str(tmp_path / "point_truth.img.zarr")
    result = simulate(
        tmp_path,
        "point",
        flux=2.0,
        sky_image_params={
            "image_store": truth_store,
            "image_size": IMAGE_SIZE,
            "cell_size": CELL_SIZE,
            "polarization_coords": ["I"],
        },
    )
    img = image(tmp_path, result["ps_store"], "point")
    sky = apparent_residual(img)  # [frequency, polarization, l, m]
    assert list(img.polarization.values) == ["I", "V"]
    # the source is unpolarised (RR = LL): Stokes V holds nothing
    assert np.abs(sky[:, 1]).max() < 1e-12 * np.abs(sky[:, 0]).max()
    expected_pixel = celestial_coord_to_sin_pixel(PC, IMAGE_SIZE, CELL_SIZE, SRC)
    # the simulator's own image of the sky uses the imager's grid: same axes, same pixel
    truth = load_image(truth_store)
    np.testing.assert_allclose(truth.l.values, img.l.values)
    np.testing.assert_allclose(truth.m.values, img.m.values)
    truth_sky = truth.SKY.values[0]
    for i_chan in range(truth_sky.shape[0]):
        i_t, j_t = np.unravel_index(
            np.argmax(truth_sky[i_chan, 0]), truth_sky.shape[2:]
        )
        np.testing.assert_allclose([i_t, j_t], expected_pixel, atol=0.5)
        assert (
            truth_sky[i_chan, 0, i_t, j_t] == 2.0 and truth_sky[i_chan, 0].sum() == 2.0
        )
    lm = sin_project(PC, SRC)
    frequency = img.frequency.values
    for i_chan in range(sky.shape[0]):
        plane = sky[i_chan, 0]
        i, j = np.unravel_index(np.argmax(plane), plane.shape)
        np.testing.assert_allclose([i, j], expected_pixel, atol=0.5)
        # natural-weighted dirty peak = mean visibility amplitude = flux * power beam (airy VLA)
        voltage = airy_disk_response(lm[0], lm[1], frequency[i_chan], 24.5, 0.0)
        # (gridding-correction / pixelisation errors of a few % at this offset)
        np.testing.assert_allclose(plane[i, j], 2.0 * voltage**2, rtol=0.05)


def test_noise_level_matches_theory(tmp_path):
    """Zero-flux sky with thermal noise: the image RMS follows 1/sqrt(sum of weights) (Stokes I)."""
    result = simulate(
        tmp_path, "noise", flux=0.0, noise_params={"t_receiver": 50.0, "random_seed": 5}
    )
    ms = load_processing_set(result["ps_store"])[result["ms_name"]].dataset
    # natural weighting: image RMS = 1 / sqrt(sum of the weights that enter the image)
    weight_sum_per_pol = ms.WEIGHT.values.sum(axis=(0, 1, 2))  # [polarization]
    expected_rms = np.sqrt(
        1.0 / weight_sum_per_pol.sum()
    )  # both hands combine into Stokes I
    img = image(tmp_path, result["ps_store"], "noise")
    residual = apparent_residual(img)
    sky = residual[:, 0]
    measured = sky.std(axis=(1, 2))
    # Stokes V = (RR - LL) / 2 has the same noise as Stokes I = (RR + LL) / 2,
    # and the two are independent
    stokes_v = residual[:, 1]
    np.testing.assert_allclose(stokes_v.std(axis=(1, 2)), measured, rtol=0.2)
    common = ~(sky.mask | stokes_v.mask)
    correlation = np.corrcoef(sky.data[common], stokes_v.data[common])[0, 1]
    assert abs(correlation) < 0.2
    # per-channel images use only that channel's visibilities
    n_chan = sky.shape[0]
    expected_per_chan = expected_rms * np.sqrt(n_chan)
    np.testing.assert_allclose(measured, expected_per_chan, rtol=0.35)
    assert (
        np.abs(sky.mean())
        < 3 * expected_per_chan.mean() / np.sqrt(sky.count(axis=(1, 2)).mean()) * 10
    )


def test_annulus_rms_for_saved_restoration_outputs(tmp_path):
    result = simulate(
        tmp_path, "noise", flux=0.0, noise_params={"t_receiver": 50.0, "random_seed": 5}
    )
    limits = (0.2, 0.3)
    # With no clean components, each restoration contains the same thermal noise.
    for output in ("apparent", "primary_beam_corrected", "both"):
        options = {"restore": True}
        if output != "primary_beam_corrected":
            options["restoration_output"] = output
        cube = image(tmp_path, result["ps_store"], output, **options).load()
        if output == "apparent":
            sky = cube.SKY_RESTORED.values
            reference_rms = np.empty(sky.shape[:3])
            for index in np.ndindex(reference_rms.shape):
                beam = cube.PRIMARY_BEAM.values[index]
                annulus = (beam > limits[0]) & (beam < limits[1])
                kept = chauvenet_sample(sky[index][annulus])
                assert kept.size > 0
                reference_rms[index] = np.sqrt(np.mean(kept**2))
            assert (reference_rms > 0).all()
        if output == "primary_beam_corrected":
            assert cube.attrs["data_groups"]["restored"]["sky"] == (
                "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"
            )
        groups = ["restored"]
        if output == "both":
            groups.append("primary_beam_corrected_restored")
        for group in groups:
            statistics = calculate_primary_beam_annulus_statistics(
                cube, limits, image_data_group_in_name=group
            )
            np.testing.assert_allclose(
                statistics.rms,
                reference_rms,
                rtol=1e-12,
                atol=0,
                err_msg=f"{output}/{group}",
            )
