"""Cube imaging with an explicit ``clean_mask`` on the simulated VLA D input
of :mod:`tests.component.test_continuum_asp_simulated` (a 2 Jy point source
and a 1 Jy Gaussian, flat spectra, two channels).

The mask selects 17 x 17 pixels around the point source and one corner
outside the primary-beam cutoff. In every
channel the deconvolver must clean the point source and leave the Gaussian in
the residual. In the apparent-sky comparison, the model of the point source
holds its flux within 8 percent (largest measured error: 3.77 percent), the
model of the Gaussian contains less than 3 percent of its flux (measured:
zero for both deconvolvers), and the largest model pixel lies in the mask.
The Gaussian's residual peak is more than 10 times the largest residual in
the mask (smallest measured ratio: 121.49). The written mask selects the requested
pixels inside each plane's primary-beam support.
"""

import shutil

import dask
import numpy as np
import pytest
import xarray as xr
from xradio.measurement_set import open_processing_set

from astroviper.distributed_applications.imaging import image_cube_single_field
from tests.component.test_continuum_asp_simulated import (
    CELL_SIZE,
    IMAGE_SIZE,
    simulate_input,
    source_boxes,
)
from tests.utils.continuum_images import apparent_model_and_residual_for_numerics


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    """The simulated processing set and the true sky on the imaging grid."""
    return simulate_input(tmp_path_factory.mktemp("cube_clean_mask"))


@pytest.fixture(scope="module")
def point_source_mask(tmp_path_factory):
    """Select the point source and one unsupported corner pixel."""
    i, j = (box.start + 4 for box in source_boxes()["point"])
    mask = np.zeros(IMAGE_SIZE, dtype=bool)
    mask[i - 8 : i + 9, j - 8 : j + 9] = True
    mask[0, 0] = True
    mask_file = tmp_path_factory.mktemp("cube_clean_mask_file") / "mask.npy"
    np.save(mask_file, mask)
    return mask, str(mask_file)


def run_cube(
    simulated, directory, deconvolver, clean_mask, *, with_history=False, **options
):
    """Image a copy of the simulated processing set as a cube."""
    source_store, _ = simulated
    ps_store = str(directory / "input.ps.zarr")
    shutil.copytree(source_store, ps_store)
    processing_set = open_processing_set(ps_store)
    fields = processing_set.xr_ps.get_combined_field_and_source_xds()
    image_store = str(directory / "cube.img.zarr")
    with dask.config.set(scheduler="synchronous"):
        result = image_cube_single_field(
            ps_store=ps_store,
            image_store=image_store,
            image_params={
                "image_size": IMAGE_SIZE,
                "cell_size": CELL_SIZE,
                "phase_direction": fields.FIELD_PHASE_CENTER_DIRECTION.sel(
                    field_name=fields.attrs["center_field_name"]
                ).values,
                "frequency_coords": processing_set.xr_ps.get_freq_axis().values,
                "polarization_coords": ["I", "V"],
                "time_coords": [0],
                "fft_padding": 1.2,
            },
            imaging_weights_params={"weighting": "natural"},
            cycle_control_params={
                "max_iter": options.pop("max_iter", 1000),
                "max_cycles": 20,
                "max_iter_per_cycle": options.pop("max_iter_per_cycle", 200),
                "threshold": options.pop("threshold", 0.0),
                "gain": 0.1,
                "psf_sidelobe_factor": 1.0,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
            deconvolver=deconvolver,
            clean_mask=clean_mask,
            instrument_polarization_basis="circular",
            primary_beam_params={"telescope": "vla"},
            processing_set_data_group_name="base",
            image_data_variables_keep=[
                "sky_model",
                "sky_residual",
                "primary_beam",
                "mask",
            ],
            single_precision_image=options.pop("single_precision_image", False),
            n_mapping_parallelism=options.pop(
                "n_mapping_parallelism", {"frequency": 2}
            ),
            overwrite=True,
            **options,
        )
    with xr.open_zarr(image_store) as stored:
        image = stored.load()
    return (image, result["deconvolution"]) if with_history else image


@pytest.mark.parametrize("single", [False, True], ids=["double", "single"])
def test_observed_grid_replaces_cube_visibilities(
    tmp_path, simulated, point_source_mask, monkeypatch, single
):
    """Two channels in one task: release observed samples, retain flags, and recover the same CLEAN solution."""
    import weakref

    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    base = IMAGERS["cube_single_field"]
    cached_passes = []

    class CheckedCube(base):
        @staticmethod
        def residual_update(ps, img, params, model_exists, **kwargs):
            cache = kwargs.get("observed_grid_cache")
            buffers = []
            for ms in ps.values():
                name = ms.attrs["data_groups"]["base"]["correlated_data"]
                if not model_exists:
                    # Include both a valid zero and a missing value with unflagged weight.
                    values = ms[name].values
                    if single:
                        # Constant RR and LL give an on-pixel Stokes I point
                        # source at phase centre, with no competing CLEAN peak.
                        values.fill(1.0)
                    values[0, 0, 0, 0] = 0
                    values[0, 1, 0, 0] = np.nan
                    while isinstance(values.base, np.ndarray):
                        values = values.base
                    buffers.append(weakref.ref(values))
                    del values
                elif cache is not None:
                    assert name not in ms and "VISIBILITY_RESIDUAL" not in ms
            result = base.residual_update(ps, img, params, model_exists, **kwargs)
            if cache is not None:
                assert all(ref() is None for ref in buffers)
                cached_passes.append(model_exists)
            return result

    monkeypatch.setitem(IMAGERS, "cube_single_field", CheckedCube)
    options = dict(
        with_history=True,
        single_precision_image=single,
        threshold=0.002 if single else 0.0,
        n_mapping_parallelism={"frequency": 1},
    )
    args = ("hogbom", point_source_mask[1])
    if single:
        centre = np.asarray(IMAGE_SIZE) // 2
        mask = np.zeros(IMAGE_SIZE, dtype=bool)
        mask[tuple(slice(i - 8, i + 9) for i in centre)] = True
        mask_file = tmp_path / "centre_mask.npy"
        np.save(mask_file, mask)
        args = ("hogbom", str(mask_file))
        options.update(max_iter=12, max_iter_per_cycle=4)
    ref, history = run_cube(simulated, tmp_path / "recompute", *args, **options)
    actual, cached = run_cube(
        simulated,
        tmp_path / "cached",
        *args,
        visibility_memory_mode="in_memory",
        **options,
    )
    assert cached_passes.count(False) == 2 and cached_passes.count(True) >= 2
    if single:
        assert cached_passes.count(True) >= 6  # Three model predictions per channel.
        for plane in actual.SKY_MODEL.sel(polarization="I").values.reshape(
            -1, *IMAGE_SIZE
        ):
            assert np.unravel_index(np.nanargmax(plane), plane.shape) == tuple(centre)
    assert set(actual.data_vars) == set(ref.data_vars)
    for name in ref.data_vars:
        np.testing.assert_allclose(
            actual[name],
            ref[name],
            rtol=0,
            # Subtracting two independently accumulated complex64 grids can
            # lose a few tens of microJy after flat-sky scaling near the PB cutoff.
            atol=3e-5 if single else 1e-11,
            err_msg=name,
        )
    assert set(history) == set(cached)
    for key in history:
        np.testing.assert_array_equal(
            history[key]["iter_done"], cached[key]["iter_done"]
        )


def test_single_precision_residual_grid_for_fixed_model(
    tmp_path, simulated, point_source_mask, monkeypatch
):
    """Compare G W (Vobs - Vmodel) to the cached subtraction before the inverse FFT."""
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )
    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    cube = IMAGERS["cube_single_field"]
    gridder = GRIDDERS["anti_alias"]
    snapshots = {}

    class FixedModelCube(cube):
        @staticmethod
        def residual_update(ps, img, params, model_exists, **kwargs):
            if model_exists:
                model = img[img.attrs["data_groups"]["model"]["sky"]]
                model.values.fill(0)
                # An off-centre component exercises the complex phase of the model grid.
                model.loc[dict(polarization="I")].values[..., 34, 94] = 0.75
            return cube.residual_update(ps, img, params, model_exists, **kwargs)

    class CaptureGrid(gridder):
        @staticmethod
        def uv_to_image(img, **kwargs):
            if kwargs["image_data_group_out_modified"].get("sky") == "SKY_RESIDUAL":
                group = img.attrs["data_groups"][kwargs["image_data_group_in_name"]]
                frequency = img.frequency.item()
                snapshots.setdefault(frequency, []).append(
                    (
                        img[group["visibility"]].values.copy(),
                        img[group["visibility_normalization"]].values.copy(),
                    )
                )
            return gridder.uv_to_image(img, **kwargs)

    monkeypatch.setitem(IMAGERS, "cube_single_field", FixedModelCube)
    monkeypatch.setitem(GRIDDERS, "anti_alias", CaptureGrid)
    runs = {}
    for mode in ("recompute", "in_memory"):
        snapshots = {}
        run_cube(
            simulated,
            tmp_path / mode,
            "hogbom",
            point_source_mask[1],
            single_precision_image=True,
            max_iter=1,
            visibility_memory_mode=mode,
        )
        runs[mode] = snapshots

    direct, cached = runs["recompute"], runs["in_memory"]
    assert direct.keys() == cached.keys() and len(direct) == 2
    for frequency, ((dirty, _), (reference, norm)) in direct.items():
        (cached_dirty, _), (result, cached_norm) = cached[frequency]
        np.testing.assert_array_equal(cached_dirty, dirty)
        # Express grid errors relative to each correlation plane's observed peak.
        peak = np.max(np.abs(dirty), axis=(-2, -1), keepdims=True)
        assert np.all(peak > 0)
        assert not np.allclose(reference, dirty)
        np.testing.assert_array_equal(cached_norm, norm)
        np.testing.assert_allclose(result / peak, reference / peak, rtol=0, atol=3e-5)


@pytest.mark.parametrize("deconvolver", ["hogbom", "asp"])
def test_cube_cleans_only_inside_an_explicit_clean_mask(
    tmp_path, simulated, point_source_mask, deconvolver
):
    mask, mask_file = point_source_mask
    image = run_cube(simulated, tmp_path, deconvolver, mask_file)
    _, truth = simulated
    boxes = source_boxes()

    beam = image.PRIMARY_BEAM.values
    effective_mask = mask & np.isfinite(beam) & (beam > 0.2)
    assert not effective_mask[..., 0, 0].any()
    np.testing.assert_array_equal(image.MASK.values, effective_mask)
    image = apparent_model_and_residual_for_numerics(image)
    for frequency in range(image.sizes["frequency"]):
        model = image.SKY_MODEL.values[0, frequency, 0]  # Stokes I
        residual = image.SKY_RESIDUAL.values[0, frequency, 0]
        primary_beam = image.PRIMARY_BEAM.values[0, frequency, 0]
        apparent = {
            name: float(np.sum(truth[box] * primary_beam[box]))
            for name, box in boxes.items()
        }
        clean = effective_mask[0, frequency, 0]
        assert clean[np.unravel_index(np.argmax(model), model.shape)]
        np.testing.assert_allclose(
            model[boxes["point"]].sum(), apparent["point"], rtol=0.08
        )
        assert abs(model[boxes["gaussian"]].sum()) < 0.03 * apparent["gaussian"]
        assert residual[boxes["gaussian"]].max() > 10 * np.abs(residual[clean]).max()


def test_cube_asp_reuses_scale_setup_across_imaging_cycles(
    tmp_path, simulated, point_source_mask, monkeypatch
):
    """Each cube task reuses its own setup and writes the same science products as recomputing."""
    from astroviper.processing_functions.imaging.model_update.deconvolvers import (
        aspclean,
    )

    clean = aspclean.clean_cube
    reused = []

    def observe(**kwargs):
        static_xds = kwargs["_static_xds"]
        prior = static_xds.get("ASP_SCALE_SPECTRUM_X")
        result = clean(**kwargs)
        if prior is not None:
            reused.append(prior.data is static_xds["ASP_SCALE_SPECTRUM_X"].data)
        return result

    monkeypatch.setattr(aspclean, "clean_cube", observe)
    _, mask_file = point_source_mask
    cached = run_cube(simulated, tmp_path / "cached", "asp", mask_file)
    assert reused and all(reused), "later model updates must reuse their PSF setup"

    from astroviper.processing_functions.imaging.imager_registry import IMAGERS

    base = IMAGERS["cube_single_field"]

    class RecomputingCube(base):
        @staticmethod
        def imaging_setup(*args, **kwargs):
            timings, setup = base.imaging_setup(*args, **kwargs)
            setup["static_xds"] = None
            return timings, setup

    monkeypatch.setitem(IMAGERS, "cube_single_field", RecomputingCube)

    def recompute(**kwargs):
        assert kwargs.get("_static_xds") is None
        return clean(**kwargs)

    monkeypatch.setattr(aspclean, "clean_cube", recompute)
    fresh = run_cube(simulated, tmp_path / "fresh", "asp", mask_file)
    for name in ("SKY_MODEL", "SKY_RESIDUAL", "PRIMARY_BEAM", "MASK"):
        np.testing.assert_array_equal(
            cached[name].values, fresh[name].values, err_msg=name
        )


def test_cube_refuses_an_invalid_clean_mask_before_writing(tmp_path, simulated):
    mask_file = tmp_path / "wrong_shape.npy"
    np.save(mask_file, np.ones((IMAGE_SIZE[0] + 1, IMAGE_SIZE[1]), dtype=bool))
    image_store = tmp_path / "cube.img.zarr"
    with pytest.raises(ValueError, match="clean_mask must contain one 2-D image plane"):
        image_cube_single_field(
            ps_store=simulated[0],
            image_store=str(image_store),
            image_params={
                "image_size": IMAGE_SIZE,
                "cell_size": CELL_SIZE,
                "phase_direction": np.zeros(2),
                "frequency_coords": np.array([3e9]),
                "polarization_coords": ["I", "V"],
                "time_coords": [0],
                "fft_padding": 1.2,
            },
            imaging_weights_params={"weighting": "natural"},
            # Keep the cycle configuration valid so this test isolates the
            # malformed mask and still verifies rejection before output creation.
            cycle_control_params={
                "max_iter": 0,
                "max_cycles": 0,
                "threshold": 0.0,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.0,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
                "max_iter_per_cycle": -1,
            },
            clean_mask=str(mask_file),
            instrument_polarization_basis="circular",
        )
    assert not image_store.exists()
