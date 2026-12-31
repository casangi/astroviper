"""Component test: continuum imaging with the Asp deconvolver on simulated data.

No downloads: the simulator writes the input processing set. A 6 x 30 min
VLA D configuration observation with the EVLA polynomial primary beam and
circular feeds (``RR``, ``LL`` in that order), two channels at 3.0 and 3.4 GHz
and thermal noise sees a 2 Jy point source 4.2 arcmin from the phase centre
and a 1 Jy Gaussian of 60 x 40 arcsec. The simulator also writes the true
sky on the imaging grid.

The public continuum application images it with ``deconvolver="asp"`` and one
Taylor term (128 x 128 pixels of 8 arcsec), in MFS and in MVC, with the Asp
options of the imager on (``asp_residual_components`` and
``asp_scale_significance``, the default) and off (Asp as in CASA), and with
restoration and primary-beam correction. Every run images its own copy of the
processing set, with ``weight_memory_mode="in_memory"`` so that the input is
not written. Without a clean mask the significance test of
``asp_scale_significance`` cannot act in MVC: Asp measures the noise outside
its mask, the pixels outside the primary-beam support, where MVC sets the
residual to 0. The application warns about it in MVC with the options on, and
only there.

The public flat-sky CLEAN model of each source (a box around it) must hold
the true flux within 5 percent (largest measured error: 3.34 percent).
The apparent Stokes I residual must stay below 3 percent of the point
source's apparent flux (largest measured ratio: 1.45 percent), and the
cycle controller must have booked every model update.
A second test gives the application an explicit ``clean_mask`` around the
point source only.
"""

import multiprocessing
import os
import shutil
from concurrent.futures import ProcessPoolExecutor

import dask
import numpy as np
import pytest
import toolviper.utils.logger
import xarray as xr
from astropy.coordinates import SkyCoord
from xradio.image import load_image
from xradio.measurement_set import open_processing_set

import astroviper.distributed_applications as distributed_applications
from astroviper.distributed_applications.imaging import image_continuum_single_field
from astroviper.processing_functions.antenna_beams.beam_models import (
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    celestial_coord_to_sin_pixel,
)
from astroviper.processing_functions.imaging.utils.cycle_control import (
    MODEL_UPDATE_STOP_DESCRIPTIONS,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)

PHASE_CENTER = SkyCoord(ra="19h59m28.5s", dec="+40d44m01.5s", frame="fk5")
POINT = SkyCoord(ra="19h59m50.51793355s", dec="+40d48m11.3694551s", frame="fk5")
GAUSSIAN = SkyCoord(ra="19h59m20.0s", dec="+40d42m30.0s", frame="fk5")
PC = np.array([PHASE_CENTER.ra.rad, PHASE_CENTER.dec.rad])
SOURCES = {
    "point": (np.array([POINT.ra.rad, POINT.dec.rad]), 2.0, 4),
    "gaussian": (np.array([GAUSSIAN.ra.rad, GAUSSIAN.dec.rad]), 1.0, 12),
}
IMAGE_SIZE = [128, 128]
CELL_SIZE = np.array([-8.0, 8.0]) * np.pi / (180 * 3600)
ARCSEC = np.pi / (180 * 3600)
OPTIONS = {
    "asp_options_on": {"asp_residual_components": True, "asp_scale_significance": True},
    "asp_options_off": {
        "asp_residual_components": False,
        "asp_scale_significance": False,
    },
}


def simulate_input(directory):
    """Simulate the processing set and the true sky on the imaging grid."""
    point, point_flux, _ = SOURCES["point"]
    gaussian, gaussian_flux, _ = SOURCES["gaussian"]
    truth_store = str(directory / "truth.img.zarr")
    result = distributed_applications.simulation.simulate_processing_set(
        ps_store=str(directory / "input.ps.zarr"),
        antenna_xds=read_telescope_layout("vla.d"),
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
        point_source_flux=np.array([point_flux, 0, 0, point_flux])[None, None, None],
        point_source_ra_dec=point[None, None, :],
        gaussian_source_flux=np.array([gaussian_flux, 0, 0, gaussian_flux])[
            None, None, None
        ],
        gaussian_source_ra_dec=gaussian[None, None, :],
        gaussian_source_shape=np.array([[60.0 * ARCSEC, 40.0 * ARCSEC, 0.5]]),
        phase_center_ra_dec=PC[None, :],
        beam_models=[read_beam_polynomial_coefficients("EVLA_")],
        beam_model_map=np.zeros(27, int),
        noise_params={"t_receiver": 50.0, "random_seed": 5},
        sky_image_params={
            "image_store": truth_store,
            "image_size": IMAGE_SIZE,
            "cell_size": CELL_SIZE,
            "polarization_coords": ["I"],
        },
        n_time_chunks=2,
        n_frequency_chunks=2,
        overwrite=True,
    )
    truth = load_image(truth_store).SKY.values[0, :, 0]  # [frequency, l, m]
    return result["ps_store"], truth.mean(axis=0)


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    """The simulated processing set and the true sky on the imaging grid."""
    return simulate_input(tmp_path_factory.mktemp("continuum_asp"))


def run_continuum_asp(
    simulated, directory, continuum_mode, options, clean_mask=None, *, deconvolver="asp"
):
    """Image a copy of the simulated processing set with continuum Asp
    (``clean_mask``: the path of an explicit clean mask, or ``None``)."""
    source_store, _ = simulated
    ps_store = str(directory / "input.ps.zarr")
    shutil.copytree(source_store, ps_store)
    processing_set = open_processing_set(ps_store)
    fields = processing_set.xr_ps.get_combined_field_and_source_xds()
    frequency = processing_set.xr_ps.get_freq_axis().values
    reference_frequency = float(np.mean(frequency))
    image_store = str(directory / "asp.img.zarr")
    with dask.config.set(scheduler="synchronous"):
        result = image_continuum_single_field(
            ps_store=ps_store,
            image_store=image_store,
            primary_beam_params={"telescope": "vla"},
            image_params={
                "image_size": IMAGE_SIZE,
                "cell_size": CELL_SIZE,
                "phase_direction": fields.FIELD_PHASE_CENTER_DIRECTION.sel(
                    field_name=fields.attrs["center_field_name"]
                ).values,
                "frequency_coords": frequency,
                "polarization_coords": ["I", "V"],
                "time_coords": [0],
                "fft_padding": 1.2,
                "n_taylor_terms": 2 if deconvolver == "mtmfs" else 1,
                "reference_frequency": reference_frequency,
            },
            imaging_weights_params={
                "weighting": "natural",
                "robust": 0.5,
                "casa_weighting_implementation": True,
            },
            cycle_control_params={
                "primary_beam_limit": 0.2,
                "max_iter": 300,
                "max_cycles": 5,
                "max_iter_per_cycle": 100,
                "threshold": 0.0,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.5,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
                **options,
            },
            gridder="anti_alias",
            deconvolver=deconvolver,
            clean_mask=clean_mask,
            continuum_mode=continuum_mode,
            instrument_polarization_basis="circular",
            restore=True,
            scan_intents=["OBSERVE_TARGET#ON_SOURCE"],
            processing_set_data_group_name="base",
            image_data_variables_keep=[
                "sky_model",
                "sky_residual",
                "point_spread_function",
                "primary_beam",
                "beam_fit_params_point_spread_function",
            ],
            single_precision_image=False,
            processing_function_threads=1,
            n_mapping_parallelism={"frequency": 2},
            memory_mode="in_memory",
            weight_memory_mode="in_memory",
            visibility_memory_mode="recompute",
            wideband_primary_beam_memory_mode="recompute",
            overwrite=True,
            compute_backend="dask",
        )
    with xr.open_zarr(image_store) as stored:
        image = stored.load()
    return result, image


def source_boxes():
    """Pixel box (slices) around every source."""
    boxes = {}
    for name, (position, _, half_width) in SOURCES.items():
        i, j = np.rint(
            celestial_coord_to_sin_pixel(PC, IMAGE_SIZE, CELL_SIZE, position)
        ).astype(int)
        boxes[name] = (
            slice(i - half_width, i + half_width + 1),
            slice(j - half_width, j + half_width + 1),
        )
    return boxes


def significance_warnings(monkeypatch):
    """Collect the application's warnings about ``asp_scale_significance``."""
    messages = []

    def warning(message, *args, **kwargs):
        if "asp_scale_significance" in message:
            messages.append(message)

    monkeypatch.setattr(toolviper.utils.logger, "warning", warning)
    return messages


@pytest.mark.parametrize("options", list(OPTIONS), ids=list(OPTIONS))
@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_continuum_asp_recovers_simulated_sources(
    tmp_path, simulated, monkeypatch, continuum_mode, options
):
    warnings = significance_warnings(monkeypatch)
    result, image = run_continuum_asp(
        simulated, tmp_path, continuum_mode, OPTIONS[options]
    )
    _, truth = simulated
    controller = result["cycle_control_state"]

    # MVC without a clean mask leaves the significance test no noise to measure.
    assert len(warnings) == int(continuum_mode == "mvc" and options == "asp_options_on")

    assert image.sizes["frequency_polynomial"] == 1
    assert image.sizes["frequency"] == 1
    assert list(image.polarization.values) == ["I", "V"]
    assert controller["cycles_done"] >= 2
    # Every model update is booked: the iterations of the per-plane records
    # add up to the controller's total, and every plane has a known stop code.
    planes = result["deconvolution"].values()
    assert (
        sum(int(np.sum(fields["iter_done"])) for fields in planes)
        == controller["total_iter_done"]
    )
    assert 0 < controller["total_iter_done"] <= 300 * image.sizes["polarization"]
    assert set(np.unique(controller["stop_code_model_update"])) <= set(
        MODEL_UPDATE_STOP_DESCRIPTIONS
    )

    model = image.SKY_MODEL.values[0, 0, 0]  # Stokes I, Taylor term 0
    residual = image.SKY_RESIDUAL.values[0, 0, 0]
    primary_beam = image.PRIMARY_BEAM.isel(frequency_polynomial=0).values[0, 0]
    apparent = {}
    for name, box in source_boxes().items():
        apparent[name] = float(np.sum(truth[box] * primary_beam[box]))
        np.testing.assert_allclose(
            model[box].sum(),
            float(truth[box].sum()),
            rtol=0.05,
            err_msg=f"{continuum_mode} {name}",
        )
    assert np.isfinite(model).all()
    support_beam = (
        image.COMMON_PRIMARY_BEAM.values[0, 0, 0]
        if continuum_mode == "mvc"
        else primary_beam
    )
    np.testing.assert_array_equal(
        np.isfinite(residual), np.isfinite(support_beam) & (support_beam > 0.2)
    )
    assert np.nanmax(np.abs(residual * primary_beam)) < 0.03 * apparent["point"]

    # Asp writes the same sole, intrinsic restored product as Hogbom.
    beam = (
        image.COMMON_PRIMARY_BEAM.isel(frequency=0, drop=True)
        if continuum_mode == "mvc"
        else image.PRIMARY_BEAM.isel(frequency_polynomial=0, drop=True)
    )
    assert "SKY_PRIMARY_BEAM_CORRECTED_RESTORED" in image
    assert "SKY_RESTORED" not in image
    np.testing.assert_array_equal(
        np.isfinite(
            image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.isel(
                frequency_polynomial=0, drop=True
            )
        ),
        np.isfinite(beam) & (beam > 0.2),
    )


@pytest.mark.parametrize("options", list(OPTIONS), ids=list(OPTIONS))
@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_continuum_asp_with_an_explicit_clean_mask(
    tmp_path, simulated, monkeypatch, continuum_mode, options
):
    """An explicit ``clean_mask`` (a ``.npy`` file) of 17 x 17 pixels around
    the point source only: Asp cleans the point source and leaves the Gaussian
    in the residual. The flat-sky model holds the point source's intrinsic
    flux within 8 percent (largest measured error: 4.39 percent), and
    contains less than 3 percent of the Gaussian's intrinsic flux (measured:
    zero; Asp components can extend past the mask). The apparent residual
    in the mask stays below 3 percent of the point source's apparent flux
    (largest measured ratio: 0.79 percent). The Gaussian's residual peak is
    more than 10 times the largest residual in the mask (smallest measured
    ratio: 17.45). With the Asp options on, the noise of the significance
    test per scale is measured on
    the pixels outside the mask (in MVC these include the pixels outside the
    primary-beam support, where the residual is 0), and the application logs
    no warning about it."""
    warnings = significance_warnings(monkeypatch)
    point_box = source_boxes()["point"]
    i, j = (box.start + 4 for box in point_box)  # the point source's pixel
    mask = np.zeros(IMAGE_SIZE, dtype=bool)
    mask[i - 8 : i + 9, j - 8 : j + 9] = True
    mask_file = tmp_path / "point_source_mask.npy"
    np.save(mask_file, mask)

    result, image = run_continuum_asp(
        simulated,
        tmp_path,
        continuum_mode,
        OPTIONS[options],
        clean_mask=str(mask_file),
    )
    _, truth = simulated
    controller = result["cycle_control_state"]

    assert warnings == []
    assert controller["cycles_done"] >= 2
    planes = result["deconvolution"].values()
    assert (
        sum(int(np.sum(fields["iter_done"])) for fields in planes)
        == controller["total_iter_done"]
    )
    model = image.SKY_MODEL.values[0, 0, 0]  # Stokes I, Taylor term 0
    residual = image.SKY_RESIDUAL.values[0, 0, 0]
    primary_beam = image.PRIMARY_BEAM.isel(frequency_polynomial=0).values[0, 0]
    apparent = {
        name: float(np.sum(truth[box] * primary_beam[box]))
        for name, box in source_boxes().items()
    }
    gaussian_box = source_boxes()["gaussian"]
    assert mask[np.unravel_index(np.argmax(model), model.shape)]
    np.testing.assert_allclose(
        model[point_box].sum(), float(truth[point_box].sum()), rtol=0.08
    )
    assert abs(model[gaussian_box].sum()) < 0.03 * float(truth[gaussian_box].sum())
    assert np.abs((residual * primary_beam)[mask]).max() < 0.03 * apparent["point"]
    assert residual[gaussian_box].max() > 10 * np.abs(residual[mask]).max()


def _worker_append(input_data, input_params, step, input_checked=False):
    """Execute the actual append; invalidate one spectrum only on worker cycle 3."""
    from astroviper.node_tasks.imaging.image_continuum_single_field import (
        continuum_cycle_append_node,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolvers.aspclean.static_setup import (
        ASP_SETUP_VARIABLES,
    )
    from astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.static_setup import (
        SETUP_VARIABLES,
    )

    algorithm = input_params["deconvolver"]
    names = ASP_SETUP_VARIABLES if algorithm == "asp" else SETUP_VARIABLES
    marker = names[0]
    carrier = input_params.get("static_xds")
    generation = None
    if carrier is not None and marker in carrier:
        generation = carrier[marker].attrs.get("test_generation", 0)
        for key in names:
            carrier[key].data.flags.writeable = False
        if step == 2:
            input_params["static_xds"] = carrier.drop_vars(names[-1])

    result = continuum_cycle_append_node(
        input_data, input_params, input_checked=input_checked
    )
    delta = result.get(f"{algorithm}_setup_update")
    if delta is not None:
        assert set(delta.data_vars) == set(names)
        delta[marker].attrs["test_generation"] = step
    if step == 0 and algorithm == "asp":
        assert result["static_xds"].sizes["asp_frequency"] == 1
        assert (result["static_xds"].ASP_SCALE_COUNT > 0).all()
    return result, (os.getpid(), generation, delta is not None)


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("deconvolver", ["asp", "mtmfs"])
def test_static_setup_moves_between_workers(
    tmp_path, simulated, monkeypatch, continuum_mode, deconvolver
):
    """Alternate append workers; compare rebuild and reuse to uncached imaging."""
    import astroviper.node_tasks.imaging as nodes

    original = nodes.continuum_cycle_append_node
    history = []
    ctx = multiprocessing.get_context("spawn")
    options = {"max_iter_per_cycle": 3}
    with (
        ProcessPoolExecutor(1, mp_context=ctx) as a,
        ProcessPoolExecutor(1, mp_context=ctx) as b,
    ):

        def routed(input_data, input_params, **kwargs):
            step = len(history)
            result, record = (
                (a, b)[step % 2]
                .submit(_worker_append, input_data, input_params, step, **kwargs)
                .result()
            )
            history.append(record)
            return result

        monkeypatch.setattr(nodes, "continuum_cycle_append_node", routed)
        cached, image = run_continuum_asp(
            simulated,
            tmp_path / "cached",
            continuum_mode,
            options,
            deconvolver=deconvolver,
        )

    assert len(history) >= 4
    assert history[0][0] != history[1][0]
    assert [record[1:] for record in history[:4]] == [
        (None, False),
        (0, False),
        (0, True),
        (2, False),
    ]

    def recompute(input_data, input_params, **kwargs):
        result = original(
            input_data,
            {**input_params, f"persist_{deconvolver}_setup": False},
            **kwargs,
        )
        assert f"{deconvolver}_setup_update" not in result
        assert not any(
            k.startswith(("MTMFS_", "ASP_")) for k in result.get("static_xds", {})
        )
        return result

    monkeypatch.setattr(nodes, "continuum_cycle_append_node", recompute)
    uncached, reference = run_continuum_asp(
        simulated,
        tmp_path / "uncached",
        continuum_mode,
        options,
        deconvolver=deconvolver,
    )
    assert (
        cached["cycle_control_state"]["total_iter_done"]
        == uncached["cycle_control_state"]["total_iter_done"]
    )
    assert set(image.data_vars) == set(reference.data_vars)
    assert not any(key.startswith(("ASP_", "MTMFS_")) for key in image.data_vars)
    for key in image.data_vars:
        np.testing.assert_array_equal(
            image[key].values, reference[key].values, err_msg=key
        )
