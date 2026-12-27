"""Generated off-axis data exercise the PDF workflow through the real drivers."""

import dask
import numpy as np
import pytest
from xradio.image import check_image, load_image
from xradio.measurement_set import open_processing_set

import astroviper.distributed_applications as applications
from astroviper.processing_functions.antenna_beams.beam_models import airy_disk_model
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)

ARCSEC = np.pi / (180 * 3600)
CENTER = np.array([5.2336866, 0.7109449])


@pytest.fixture(scope="module")
def observation(tmp_path_factory):
    return _simulate_observation(tmp_path_factory, ["R", "L"])


@pytest.fixture(scope="module")
def linear_observation(tmp_path_factory):
    return _simulate_observation(tmp_path_factory, ["X", "Y"])


def _simulate_observation(tmp_path_factory, receptors):
    store = str(tmp_path_factory.mktemp("public_workflow") / "input.ps.zarr")
    antennas = read_telescope_layout("vla.d", polarization_type=receptors)
    with dask.config.set(scheduler="synchronous"):
        applications.simulation.simulate_processing_set(
            ps_store=store,
            antenna_xds=antennas,
            time_params={
                "time_start": "2019-10-03T19:00:00.000",
                "time_delta": 1800.0,
                "n_samples": 6,
            },
            frequency_params={
                "freq_start": 2e9,
                "freq_delta": 5e8,
                "n_channels": 4,
                "channel_width": 5e8,
            },
            polarization=[label * 2 for label in receptors],
            sky_components=[
                {
                    "kind": "point",
                    "flux": 1.0,
                    "ra_dec": CENTER
                    + np.array([120.0, -90.0])
                    * ARCSEC
                    / np.array([np.cos(CENTER[1]), 1.0]),
                }
            ],
            phase_center_ra_dec=CENTER[None, :],
            beam_models=[airy_disk_model("vla_nvss")],
            beam_model_map=np.zeros(antennas.sizes["antenna_name"], int),
            n_time_chunks=1,
            n_frequency_chunks=1,
            overwrite=True,
        )
    return store


def workflow_arguments(tmp_path, observation, mode, restore):
    params = {
        "image_size": [64, 64],
        "cell_size": np.array([-15.0, 15.0]) * ARCSEC,
        "phase_direction": CENTER,
        "frequency_coords": open_processing_set(observation)
        .xr_ps.get_freq_axis()
        .values,
        "polarization_coords": ["I", "V"],
        "time_coords": [0],
        "fft_padding": 1.2,
    }
    if mode != "cube":
        params.update(n_taylor_terms=2, reference_frequency=2.75e9)
    arguments = dict(
        ps_store=observation,
        image_store=str(tmp_path / "output.img.zarr"),
        image_params=params,
        instrument_polarization_basis="circular",
        processing_set_data_group_name="base",
        imaging_weights_params={"weighting": "natural"},
        cycle_control_params={
            "max_iter": 80,
            "max_cycles": 2,
            "max_iter_per_cycle": 40,
            "threshold": 1e-3,
            "gain": 0.1,
            "psf_sidelobe_factor": 1.0,
            "min_psf_fraction": 0.05,
            "max_psf_fraction": 0.8,
        },
        image_data_variables_keep=[
            "primary_beam",
            "point_spread_function",
            "beam_fit_params_point_spread_function",
        ],
        single_precision_image=False,
        n_mapping_parallelism={"frequency": 4},
        processing_function_threads=1,
        overwrite=True,
        restore=restore,
        restoration_output="both",
    )
    return arguments


@pytest.mark.parametrize(
    "limit,user_mask,max_iter",
    [(None, False, 80), (0.0, False, 80), (0.95, True, 80), (0.95, True, 0)],
)
def test_cube_clean_and_saved_products_share_beam_limit(
    tmp_path, observation, limit, user_mask, max_iter, monkeypatch
):
    arguments = workflow_arguments(tmp_path, observation, "cube", restore=False)
    arguments["cycle_control_params"]["max_iter"] = max_iter
    arguments["image_data_variables_keep"] += ["mask", "sky_model", "sky_residual"]
    if limit is not None:
        arguments["cycle_control_params"]["primary_beam_limit"] = limit
    selected = np.ones(arguments["image_params"]["image_size"], dtype=bool)
    if user_mask:
        selected[:32] = False
        mask_path = tmp_path / "mask.npy"
        np.save(mask_path, selected)
        arguments["clean_mask"] = str(mask_path)
    from astroviper.processing_functions.imaging.imaging_conclude import finalize_image

    expected_limit = 0.2 if limit is None else limit
    finalize = finalize_image.finalize_image_products
    finalized_limits = []

    def check_working_model(img_xds, **kwargs):
        finalized_limits.append(kwargs["primary_beam_limit"])
        beam = img_xds.PRIMARY_BEAM.values
        eligible = np.isfinite(beam) & (beam > 0) & (beam > expected_limit) & selected
        np.testing.assert_array_equal(img_xds.MASK.values, eligible)
        assert np.all(img_xds.SKY_MODEL.values[~eligible] == 0)
        return finalize(img_xds, **kwargs)

    monkeypatch.setattr(finalize_image, "finalize_image_products", check_working_model)
    with dask.config.set(scheduler="synchronous"):
        result = applications.imaging.image_cube_single_field(
            deconvolver="hogbom", **arguments
        )
    recorded = result["report_arguments"]["parameters"]
    assert "primary_beam_limit" not in recorded
    assert recorded["cycle_control_params"].get("primary_beam_limit") == limit
    assert arguments["cycle_control_params"].get("primary_beam_limit") == limit
    assert finalized_limits and all(
        value == expected_limit for value in finalized_limits
    )
    image = load_image(arguments["image_store"])
    beam = image.PRIMARY_BEAM.values
    assert np.any((beam > 0) & (beam < 0.2))
    inside = np.isfinite(beam) & (beam > 0) & (beam > expected_limit)
    np.testing.assert_array_equal(image.MASK.values, inside & selected)
    np.testing.assert_array_equal(np.isfinite(image.SKY_RESIDUAL.values), inside)
    assert np.all(image.SKY_MODEL.values[~(inside & selected)] == 0)
    assert np.any(image.SKY_MODEL.values != 0) == (max_iter > 0)


@pytest.mark.parametrize("mode", ["mfs", "mvc"])
@pytest.mark.parametrize("limit", [None, 0.0, 0.65])
def test_continuum_finalizer_receives_cycle_control_beam_limit(
    tmp_path, observation, mode, limit, monkeypatch
):
    from astroviper import processing_functions

    arguments = workflow_arguments(tmp_path, observation, mode, restore=False)
    controls = arguments["cycle_control_params"]
    if limit is not None:
        controls["primary_beam_limit"] = limit
    original_controls = controls.copy()
    expected_limit = 0.2 if limit is None else limit
    update = processing_functions.imaging.residual_update_continuum_single_field
    map_limits = []

    def record_map_limit(*args, **kwargs):
        map_limits.append(kwargs["primary_beam_limit"])
        return update(*args, **kwargs)

    monkeypatch.setattr(
        processing_functions.imaging,
        "residual_update_continuum_single_field",
        record_map_limit,
    )
    with dask.config.set(scheduler="synchronous"):
        applications.imaging.image_continuum_single_field(
            **arguments, continuum_mode=mode, deconvolver="mtmfs"
        )
    assert map_limits and all(value == expected_limit for value in map_limits)
    image = load_image(arguments["image_store"])
    assert image.attrs["primary_beam_limit"] == expected_limit
    assert controls == original_controls


@pytest.mark.parametrize("mode", ["cube", "mfs", "mvc"])
@pytest.mark.parametrize("checked", [False, True])
@pytest.mark.parametrize("controls", [{}, {"primary_beam_limit": 0.2}])
def test_driver_rejects_top_level_beam_limit_before_io(
    tmp_path, mode, checked, controls
):
    output = tmp_path / "image.zarr"
    driver = (
        applications.imaging.image_cube_single_field
        if mode == "cube"
        else applications.imaging.image_continuum_single_field
    )
    with pytest.raises(TypeError, match="primary_beam_limit"):
        driver(
            ps_store=str(tmp_path / "missing.ps.zarr"),
            image_store=str(output),
            image_params={"n_taylor_terms": 1},
            imaging_weights_params={},
            primary_beam_limit=0.2,
            cycle_control_params=controls,
            input_checked=checked,
            **({} if mode == "cube" else {"continuum_mode": mode}),
        )
    assert not output.exists()


@pytest.mark.parametrize(
    "gridder,n_terms", [("anti_alias", 2), ("direct_fourier_transform", 3)]
)
def test_mfs_writes_visibility_normalization_moments(
    tmp_path, observation, gridder, n_terms
):
    """The reduced MFS moments equal the weighted sums of the cube channels."""
    keep = ["sky_residual", "visibility_normalization"]
    cube_args = workflow_arguments(tmp_path, observation, "cube", restore=False)
    cube_args["image_store"] = str(tmp_path / "channels.img.zarr")
    cube_args["image_data_variables_keep"] = keep
    cube_args["cycle_control_params"].update(max_cycles=0, max_iter=0)
    mfs_args = workflow_arguments(tmp_path, observation, "mfs", restore=False)
    mfs_args["image_data_variables_keep"] = keep
    # An off-centre reference makes the signed first moment measurable.
    reference = 3.1e9
    mfs_args["image_params"].update(
        n_taylor_terms=n_terms, reference_frequency=reference
    )
    with dask.config.set(scheduler="synchronous"):
        applications.imaging.image_cube_single_field(gridder=gridder, **cube_args)
        applications.imaging.image_continuum_single_field(
            continuum_mode="mfs", deconvolver="mtmfs", gridder=gridder, **mfs_args
        )

    image = load_image(mfs_args["image_store"])
    issues = check_image(image)
    assert not issues, str(issues)
    moments = image.VISIBILITY_NORMALIZATION
    axis = "frequency_polynomial_moment"
    assert moments.dims == ("time", axis, "polarization")
    assert moments.attrs["type"] == "visibility_normalization_polynomial"
    orders = np.arange(2 * n_terms - 1)
    np.testing.assert_array_equal(moments[axis], orders)

    channels = load_image(cube_args["image_store"]).VISIBILITY_NORMALIZATION
    offsets = (channels.frequency - reference) / reference
    for order in orders:
        expected = (channels * offsets**order).sum("frequency")
        np.testing.assert_allclose(
            moments.isel({axis: order}), expected, rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("mode", ["cube", "mfs", "mvc"])
@pytest.mark.parametrize(
    "restore,target,output",
    [
        (False, None, "both"),
        (True, None, "apparent"),
        (True, None, "primary_beam_corrected"),
        (True, None, "both"),
        (True, [300 * ARCSEC, 300 * ARCSEC, 0.0], "both"),
    ],
)
def test_off_axis_workflow_public_outputs(
    tmp_path, observation, mode, restore, target, output, monkeypatch
):
    import importlib

    finalizer = importlib.import_module(
        "astroviper.processing_functions.imaging.imaging_conclude.finalize_image"
    )
    finalize = finalizer.finalize_image_products
    captured = []
    restored_groups = []
    restore_image = finalizer.restore_finalized_image

    def record_restoration(*args, **kwargs):
        result, timing = restore_image(*args, **kwargs)
        restored_groups.append(
            {
                name: {
                    role: value
                    for role, value in group.items()
                    if role not in ("date", "description")
                }
                for name, group in result.attrs["data_groups"].items()
                if name in ("restored", "primary_beam_corrected_restored")
            }
        )
        return result, timing

    monkeypatch.setattr(finalizer, "restore_finalized_image", record_restoration)

    def record(*args, **kwargs):
        captured.append(kwargs["apparent_inputs"])
        return finalize(*args, **kwargs)

    monkeypatch.setattr(finalizer, "finalize_image_products", record)
    arguments = workflow_arguments(tmp_path, observation, mode, restore)
    arguments["restoring_beam"] = target
    if target is not None:
        arguments["image_data_variables_keep"].append("beam_fit_params_sky_residual")
    arguments["restoration_output"] = output
    with dask.config.set(scheduler="synchronous"):
        if mode == "cube":
            applications.imaging.image_cube_single_field(
                deconvolver="hogbom", **arguments
            )
        else:
            applications.imaging.image_continuum_single_field(
                deconvolver="mtmfs", continuum_mode=mode, **arguments
            )
    assert captured
    assert all(
        value == {} if restore and output in ("apparent", "both") else value is None
        for value in captured
    )
    image = load_image(arguments["image_store"])
    assert not check_image(image), str(check_image(image))
    assert image.SKY_MODEL.attrs["sky_convention"] == "flat_sky"
    assert image.SKY_RESIDUAL.attrs["residual_representation"] == "coefficient_space"
    assert all(name not in image for name in ("ALPHA", "ALPHA_ERROR", "BETA"))
    saved_groups = {
        name: {
            role: value
            for role, value in group.items()
            if role not in ("date", "description")
        }
        for name, group in image.attrs["data_groups"].items()
        if name in ("restored", "primary_beam_corrected_restored")
    }
    if restore:
        assert restored_groups
        retained_groups = [
            {
                name: {role: value for role, value in group.items() if value in image}
                for name, group in groups.items()
            }
            for groups in restored_groups
        ]
        assert all(groups == saved_groups for groups in retained_groups)
        from astroviper.processing_functions.image_analysis.image_statistics import (
            get_image_masksum,
        )

        expected = {}
        if output in ("apparent", "both"):
            expected["restored"] = ("SKY_RESTORED", "flat_noise")
        if output in ("primary_beam_corrected", "both"):
            expected["primary_beam_corrected_restored"] = (
                "SKY_PRIMARY_BEAM_CORRECTED_RESTORED",
                "flat_sky",
            )
        assert saved_groups.keys() == expected.keys()
        for name, (sky, convention) in expected.items():
            assert saved_groups[name]["sky"] == sky
            assert (
                saved_groups[name]["beam_fit_params_sky"]
                == "BEAM_FIT_PARAMS_SKY_RESTORED"
            )
            assert image[sky].attrs["sky_convention"] == convention
            assert get_image_masksum(image, name).shape == image[sky].shape[:3]
    else:
        assert not saved_groups
        assert not restored_groups
    for name in ("SKY_RESTORED", "SKY_PRIMARY_BEAM_CORRECTED_RESTORED"):
        requested = output == "both" or output == (
            "apparent" if name == "SKY_RESTORED" else "primary_beam_corrected"
        )
        assert (name in image) == (restore and requested)
    if mode == "cube":
        assert "frequency" in image.PRIMARY_BEAM.dims
    else:
        assert image.SKY_MODEL.sizes["frequency_polynomial"] == 2
        assert image.POINT_SPREAD_FUNCTION.sizes["frequency_polynomial_moment"] == 3
        assert image.PRIMARY_BEAM.dims == image.SKY_MODEL.dims
        assert image.frequency_polynomial.attrs["channel_width"]["data"] == 2e9
        assert image.frequency.attrs["reference_frequency"]["data"] == 2.75e9
        assert image.frequency_polynomial.attrs["reference_frequency"]["data"] == 2.75e9
        if mode == "mvc":
            assert "COMMON_PRIMARY_BEAM" in image
    if target is not None:
        assert (
            image.attrs["data_groups"]["residual"]["beam_fit_params_sky"]
            == "BEAM_FIT_PARAMS_SKY_RESIDUAL"
        )
        if mode == "cube":
            from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
                _beam_areas,
            )

            areas = _beam_areas(
                arguments["image_store"],
                "zarr",
                {key.lower() for key in image.data_vars},
            )
            pixels_per_beam = (
                np.pi * target[0] * target[1] / (4 * np.log(2) * (15 * ARCSEC) ** 2)
            )
            np.testing.assert_allclose(areas["sky_residual"], pixels_per_beam)
    if restore and output in ("primary_beam_corrected", "both"):
        from astroviper.processing_functions.imaging.imaging_conclude.restore import (
            clean_beam_kernel_ft,
            convolve_with_clean_beam,
        )

        beam = image.BEAM_FIT_PARAMS_SKY_RESTORED.values
        for ti, fi, pi in np.ndindex(image.SKY_MODEL.shape[:3]):
            fit = beam[ti, fi if mode == "cube" else 0, pi]
            kernel = clean_beam_kernel_ft(fit, 64, 64, 15 * ARCSEC, np.float64, 1)
            expected = (
                convolve_with_clean_beam(image.SKY_MODEL.values[ti, fi, pi], kernel, 1)
                + image.SKY_RESIDUAL.values[ti, fi, pi]
            )
            np.testing.assert_allclose(
                image.SKY_PRIMARY_BEAM_CORRECTED_RESTORED.values[ti, fi, pi],
                expected,
                rtol=1e-11,
                atol=1e-13,
            )


@pytest.mark.parametrize("mode", ["mfs", "mvc"])
@pytest.mark.parametrize("input_checked", [False, True])
def test_unavailable_weight_persistence_fails_before_input_or_output_io(
    tmp_path, observation, mode, input_checked, monkeypatch
):
    """Neither a checked caller nor overwrite may bypass the XRADIO capability guard."""
    from pathlib import Path

    import xradio
    import xradio.measurement_set

    arguments = workflow_arguments(tmp_path, observation, mode, False)
    output = Path(arguments["image_store"])
    if input_checked:
        output.mkdir()
        (output / "existing-output").touch()

    def unexpected_input_read(*args, **kwargs):
        pytest.fail("An unsupported persistence request must not open input")

    monkeypatch.delattr(xradio, "create_data_variable", raising=False)
    monkeypatch.setattr(
        xradio.measurement_set, "open_processing_set", unexpected_input_read
    )
    with pytest.raises(
        NotImplementedError,
        match=r"in_processing_set.*casangi/xradio#661.*create_data_variable",
    ):
        applications.imaging.image_continuum_single_field(
            deconvolver="mtmfs",
            continuum_mode=mode,
            weight_memory_mode="in_processing_set",
            input_checked=input_checked,
            **arguments,
        )

    if input_checked:
        assert list(output.iterdir()) == [output / "existing-output"]
    else:
        assert not output.exists()


@pytest.mark.usefixtures("requires_xradio_staged_weight_io")
@pytest.mark.parametrize("mode", ["mfs", "mvc"])
@pytest.mark.parametrize("weighting", ["natural", "uniform", "briggs"])
@pytest.mark.parametrize("reference_mode", ["in_memory", "in_place"])
def test_persisted_weights_are_written_directly_to_the_processing_set(
    tmp_path, observation, mode, weighting, reference_mode
):
    import shutil

    import zarr

    store = str(tmp_path / "persistent.ps.zarr")
    shutil.copytree(observation, store)
    arguments = workflow_arguments(tmp_path, store, mode, False)
    weight_params = {"weighting": weighting}
    if weighting != "natural":
        weight_params["weighting_scope"] = "global"
    if weighting == "briggs":
        weight_params["robust"] = 0.5
    arguments["imaging_weights_params"] = weight_params
    with dask.config.set(scheduler="synchronous"):
        applications.imaging.image_continuum_single_field(
            deconvolver="mtmfs",
            continuum_mode=mode,
            weight_memory_mode="in_processing_set",
            **arguments,
        )
    reopened = open_processing_set(store)
    for name, child in reopened.items():
        assert (
            child.dataset.attrs["data_groups"]["base"]["weight_imaging"]
            == "WEIGHT_IMAGING"
        )
        assert np.isfinite(child.dataset.WEIGHT_IMAGING.values).any()
        disk = zarr.open_group(store, path=name, mode="r", use_consolidated=False)
        assert not disk["WEIGHT_IMAGING"].attrs["xradio_incomplete"]
        assert (
            disk["WEIGHT_IMAGING"].attrs["provenance"]["imaging_weights_params"][
                "weighting"
            ]
            == weighting
        )
        assert disk["WEIGHT_IMAGING"].attrs["provenance"]["data_selection"]
        assert not any(key.startswith("_WEIGHT_IMAGING_") for key in disk.array_keys())
    image = zarr.open_group(arguments["image_store"], mode="r", use_consolidated=False)
    assert "_CONTINUUM_WEIGHT_CACHE" not in image

    # The persistent cache must feed the same imaging weights back into each
    # cycle as the independent RAM or disposable-cache path.
    baseline = dict(
        arguments,
        image_store=str(tmp_path / "baseline.img.zarr"),
        ps_store=observation,
        weight_memory_mode=reference_mode,
    )
    with dask.config.set(scheduler="synchronous"):
        applications.imaging.image_continuum_single_field(
            deconvolver="mtmfs", continuum_mode=mode, **baseline
        )
    persisted_image = load_image(arguments["image_store"])
    reference_image = load_image(baseline["image_store"])
    for variable in ("SKY_MODEL", "SKY_RESIDUAL"):
        np.testing.assert_allclose(
            persisted_image[variable],
            reference_image[variable],
            rtol=1e-12,
            atol=1e-14,
            equal_nan=True,
        )


@pytest.mark.usefixtures("requires_xradio_staged_weight_io")
def test_failed_imaging_graph_does_not_publish_weights(
    tmp_path, observation, monkeypatch
):
    import importlib
    import shutil

    import zarr

    driver = importlib.import_module(
        "astroviper.distributed_applications.imaging.image_continuum_single_field"
    )

    def failed_graph(**kwargs):
        raise RuntimeError("injected graph failure")

    monkeypatch.setattr(driver, "compute_continuum_graph", failed_graph)
    store = str(tmp_path / "failed.ps.zarr")
    shutil.copytree(observation, store)
    arguments = workflow_arguments(tmp_path, store, "mfs", False)
    with (
        dask.config.set(scheduler="synchronous"),
        pytest.raises(RuntimeError, match="injected"),
    ):
        applications.imaging.image_continuum_single_field(
            deconvolver="mtmfs",
            continuum_mode="mfs",
            weight_memory_mode="in_processing_set",
            **arguments,
        )
    for name, child in open_processing_set(store).items():
        assert "weight_imaging" not in child.dataset.attrs["data_groups"]["base"]
        disk = zarr.open_group(store, path=name, mode="r", use_consolidated=False)
        assert "WEIGHT_IMAGING" not in disk
        assert not any(key.startswith("_WEIGHT_IMAGING_") for key in disk.array_keys())


@pytest.mark.parametrize("mode", ["cube", "mfs", "mvc"])
@pytest.mark.parametrize(
    "kept",
    [
        None,
        [],
        ["primary_beam"],
        ["point_spread_function"],
        ["primary_beam", "point_spread_function"],
    ],
)
def test_beam_and_psf_retention_is_default_but_optional(
    tmp_path, observation, mode, kept
):
    """Discard optional products only after restoration has used them."""
    arguments = workflow_arguments(tmp_path, observation, mode, restore=True)
    arguments["cycle_control_params"].update(
        max_iter=1, max_cycles=1, max_iter_per_cycle=1
    )
    if kept is None:
        arguments.pop("image_data_variables_keep")
    else:
        arguments["image_data_variables_keep"] = kept
    original = None if kept is None else list(kept)
    with dask.config.set(scheduler="synchronous"):
        if mode == "cube":
            applications.imaging.image_cube_single_field(
                deconvolver="hogbom", **arguments
            )
        else:
            applications.imaging.image_continuum_single_field(
                deconvolver="mtmfs", continuum_mode=mode, **arguments
            )
    image = load_image(arguments["image_store"])
    assert {
        "SKY_MODEL",
        "SKY_RESIDUAL",
        "SKY_RESTORED",
        "SKY_PRIMARY_BEAM_CORRECTED_RESTORED",
    } <= set(image.data_vars)
    for key, name in [
        ("primary_beam", "PRIMARY_BEAM"),
        ("point_spread_function", "POINT_SPREAD_FUNCTION"),
    ]:
        requested = kept is None or key in kept
        assert (name in image) == requested
        assert (key in image.attrs["data_groups"]["residual"]) == requested
    if mode == "mvc":
        assert ("COMMON_PRIMARY_BEAM" in image) == (
            kept is None or "primary_beam" in kept
        )
    if "POINT_SPREAD_FUNCTION" in image and mode != "cube":
        assert image.POINT_SPREAD_FUNCTION.sizes["frequency_polynomial_moment"] == 3
    assert kept == original


@pytest.mark.parametrize("mode", ["cube", "mfs", "mvc"])
def test_impossible_target_is_rejected_after_psf_fits_before_cleaning(
    tmp_path, observation, mode, monkeypatch
):
    import importlib

    from tests.utils.recording_imager import record_imager_method

    if mode == "cube":
        fit_module = importlib.import_module(
            "astroviper.processing_functions.image_analysis.point_spread_function_gaussian_fit"
        )
    else:
        fit_module = importlib.import_module(
            "astroviper.processing_functions.imaging.imaging_setup.fit_point_spread_function_continuum"
        )
    original_fit = fit_module.point_spread_function_gaussian_fit
    fitted_frequencies = []

    def fitted(image, *args, **kwargs):
        result = original_fit(image, *args, **kwargs)
        fitted_frequencies.append(image.frequency.item())
        image.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION.values[...] = [3e-5, 2e-5, 0.0]
        return result

    def unexpected(*args, **kwargs):
        pytest.fail(
            "An impossible target reached a model update or a cube residual update"
        )

    monkeypatch.setattr(fit_module, "point_spread_function_gaussian_fit", fitted)
    name = {
        "cube": "cube_single_field",
        "mfs": "continuum_single_field",
        "mvc": "continuum_mvc_single_field",
    }[mode]
    record_imager_method(monkeypatch, name, "model_update", unexpected)
    if mode == "cube":
        record_imager_method(monkeypatch, name, "residual_update", unexpected)
    arguments = workflow_arguments(tmp_path, observation, mode, restore=True)
    arguments["restoring_beam"] = [5e-5, 1.5e-5, 0.0]
    with dask.config.set(scheduler="synchronous"), pytest.raises(ValueError):
        if mode == "cube":
            applications.imaging.image_cube_single_field(
                deconvolver="hogbom", **arguments
            )
        else:
            applications.imaging.image_continuum_single_field(
                deconvolver="mtmfs", continuum_mode=mode, **arguments
            )
    if mode == "cube":
        np.testing.assert_array_equal(
            sorted(fitted_frequencies),
            sorted(arguments["image_params"]["frequency_coords"]),
        )
    else:
        assert len(fitted_frequencies) == 1


@pytest.mark.usefixtures("requires_xradio_staged_weight_io")
@pytest.mark.parametrize("mode", ["mfs", "mvc"])
@pytest.mark.parametrize("weighting", ["uniform", "briggs"])
@pytest.mark.parametrize("failure_stage", ["weight_write", "imaging"])
def test_global_persistent_weight_failures_clean_staging_and_preserve_input(
    tmp_path, observation, monkeypatch, mode, weighting, failure_stage
):
    import copy
    import importlib
    import shutil

    import zarr

    driver = importlib.import_module(
        "astroviper.distributed_applications.imaging.image_continuum_single_field"
    )
    node = importlib.import_module(
        "astroviper.node_tasks.imaging.image_continuum_single_field"
    )
    store = str(tmp_path / "failed-global.ps.zarr")
    shutil.copytree(observation, store)
    original = open_processing_set(store)
    snapshots = {
        name: {
            "groups": copy.deepcopy(child.dataset.attrs["data_groups"]),
            "variables": set(child.dataset.data_vars),
            "weight": child.dataset.WEIGHT.values.copy(),
            "flag": child.dataset.FLAG.values.copy(),
        }
        for name, child in original.items()
    }
    write = node._write_continuum_weights_in_place
    writes = []

    def record_write(ps_xdt, image_store, io_engine, persisted_imaging_weights=None):
        assert persisted_imaging_weights
        write(ps_xdt, image_store, io_engine, persisted_imaging_weights)
        for name in ps_xdt:
            transaction = persisted_imaging_weights[name]
            disk = zarr.open_group(store, path=name, mode="r", use_consolidated=False)
            staged = disk[transaction["staging_name"]]
            assert np.isfinite(staged[:]).any()
            assert staged.attrs["xradio_incomplete"]
            assert "weight_imaging" not in disk.attrs["data_groups"]["base"]
        writes.append(True)
        if failure_stage == "weight_write":
            raise RuntimeError("injected failure after persistent weight write")

    monkeypatch.setattr(node, "_write_continuum_weights_in_place", record_write)
    if failure_stage == "imaging":

        def failed_graph(**kwargs):
            assert len(writes) > 1
            raise RuntimeError("injected failure after global weighting")

        monkeypatch.setattr(driver, "compute_continuum_graph", failed_graph)
    arguments = workflow_arguments(tmp_path, store, mode, False)
    arguments["imaging_weights_params"] = {
        "weighting": weighting,
        "weighting_scope": "global",
    }
    if weighting == "briggs":
        arguments["imaging_weights_params"]["robust"] = 0.5
    with (
        dask.config.set(scheduler="synchronous"),
        pytest.raises(RuntimeError, match="injected"),
    ):
        applications.imaging.image_continuum_single_field(
            deconvolver="mtmfs",
            continuum_mode=mode,
            weight_memory_mode="in_processing_set",
            **arguments,
        )
    assert writes
    for name, child in open_processing_set(store).items():
        before = snapshots[name]
        assert child.dataset.attrs["data_groups"] == before["groups"]
        assert set(child.dataset.data_vars) == before["variables"]
        np.testing.assert_array_equal(child.dataset.WEIGHT, before["weight"])
        np.testing.assert_array_equal(child.dataset.FLAG, before["flag"])
        disk = zarr.open_group(store, path=name, mode="r", use_consolidated=False)
        assert "WEIGHT_IMAGING" not in disk
        assert not any(key.startswith("_WEIGHT_IMAGING_") for key in disk.array_keys())
        from pathlib import Path

        assert not (Path(store) / name / ".WEIGHT_IMAGING.lock").exists()
    image = zarr.open_group(arguments["image_store"], mode="r", use_consolidated=False)
    assert "_CONTINUUM_WEIGHT_CACHE" not in image


@pytest.mark.parametrize("mode", ["mfs", "mvc"])
def test_continuum_fits_matches_the_finalized_image(tmp_path, linear_observation, mode):
    from astropy.io import fits

    arguments = workflow_arguments(tmp_path, linear_observation, mode, restore=True)
    arguments["instrument_polarization_basis"] = "linear"
    arguments["image_params"]["polarization_coords"] = ["I", "Q"]
    destination = tmp_path / "continuum_fits"
    arguments.update(
        image_store=str(destination), output_image_format="fits", io_engine="chunk"
    )
    with dask.config.set(scheduler="synchronous"):
        result = applications.imaging.image_continuum_single_field(
            deconvolver="mtmfs", continuum_mode=mode, **arguments
        )
    image = result["image"]
    for variable in (
        "SKY_MODEL",
        "SKY_RESIDUAL",
        "SKY_RESTORED",
        "SKY_PRIMARY_BEAM_CORRECTED_RESTORED",
        "PRIMARY_BEAM",
    ):
        for order in image.frequency_polynomial.values:
            with fits.open(destination / f"{variable}.tt{order}.fits") as hdus:
                plane = image[variable].isel(time=0, frequency_polynomial=order)
                np.testing.assert_allclose(
                    hdus[0].data.squeeze(),
                    plane.transpose("polarization", "m", "l"),
                    rtol=1e-12,
                    atol=1e-14,
                )
    if mode == "mvc":
        with fits.open(destination / "COMMON_PRIMARY_BEAM.fits") as hdus:
            plane = image.COMMON_PRIMARY_BEAM.isel(time=0, frequency=0)
            np.testing.assert_allclose(
                hdus[0].data.squeeze(), plane.transpose("polarization", "m", "l")
            )
            assert not hdus[0].header.get("BUNIT")
    assert not list(destination.glob("ALPHA*.fits"))


def test_cube_fits_report_uses_the_residual_target_beam(tmp_path, linear_observation):
    from astroviper.distributed_applications.imaging.reports_generation.image_cube_single_field_report import (
        _available_variables,
        _beam_areas,
    )

    arguments = workflow_arguments(tmp_path, linear_observation, "cube", restore=True)
    target = [300 * ARCSEC, 300 * ARCSEC, 0.0]
    destination = str(tmp_path / "cube.img.fits")
    arguments.update(
        image_store=destination,
        io_engine="chunk",
        output_image_format="fits",
        instrument_polarization_basis="linear",
        restoring_beam=target,
    )
    arguments["image_params"]["polarization_coords"] = ["I", "Q"]
    with dask.config.set(scheduler="synchronous"):
        applications.imaging.image_cube_single_field(deconvolver="hogbom", **arguments)
    available = _available_variables(destination, "fits", None)
    areas = _beam_areas(destination, "fits", available)
    expected = np.pi * target[0] * target[1] / (4 * np.log(2) * (15 * ARCSEC) ** 2)
    for key in ("sky_residual", "sky_restored", "sky_primary_beam_corrected_restored"):
        np.testing.assert_allclose(areas[key], expected, rtol=1e-6)
