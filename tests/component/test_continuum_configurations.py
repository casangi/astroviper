"""Small continuum software regressions, using downloaded reference data and no CASA dependency.

Every MFS/MVC x local/global x CASA/native weighting configuration runs through
multiple imaging cycles. Changing reduction topology and all cache modes must
preserve its products. Different algorithm configurations need not agree.
"""

from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import dask
import numpy as np
import pytest
import xarray as xr
from xradio.measurement_set import open_processing_set

from astroviper.distributed_applications.imaging import image_continuum_single_field
from astroviper.processing_functions.imaging.imaging_conclude.restore import (
    divide_taylor_polynomials,
    elliptical_gaussian_kernel,
)


@pytest.fixture
def continuum_input(tmp_path, tw_hydra_source_store):
    with TemporaryDirectory(prefix="continuum_input_", dir=tmp_path) as directory:
        input_directory = Path(directory)
        store = input_directory / "twhya_selfcal_lsrk_5chans.ps.zarr"
        copytree(tw_hydra_source_store, store)
        processing_set = open_processing_set(str(store))
        fields = processing_set.xr_ps.get_combined_field_and_source_xds()
        frequency = processing_set.xr_ps.get_freq_axis().values
        params = dict(
            image_size=[64, 64],
            cell_size=np.array([-0.2, 0.2]) * np.pi / (180 * 3600),
            phase_direction=fields.FIELD_PHASE_CENTER_DIRECTION.sel(
                field_name=fields.attrs["center_field_name"]
            ).values,
            frequency_coords=frequency,
            polarization_coords=["I", "Q"],
            time_coords=[0],
            fft_padding=1.2,
            cpp_gridder=True,
            n_taylor_terms=2,
            reference_frequency=float(np.mean(frequency)),
        )
        mask = np.zeros((64, 64), dtype=bool)
        mask[18:43, 21:47] = True
        mask[18:23, 21:29] = False
        mask_path = input_directory / "mask.npy"
        np.save(mask_path, mask)
        yield store, params, mask_path, mask


def _run(
    store,
    params,
    mask_path,
    output,
    continuum_mode,
    scope,
    casa,
    cache_mode,
    reduce_mode,
    read_output=None,
    *,
    weighting="briggs",
    mpi_cluster_setup=None,
    cycle_overrides=None,
    extra_outputs=(),
):
    with dask.config.set(scheduler="synchronous"):
        result = image_continuum_single_field(
            mpi_cluster_setup=mpi_cluster_setup,
            ps_store=str(store),
            image_store=str(output),
            image_params=params,
            imaging_weights_params=dict(
                weighting=weighting,
                robust=0.5,
                **({"weighting_scope": scope} if scope is not None else {}),
                casa_weighting_implementation=casa,
            ),
            cycle_control_params=dict(
                max_iter=8,
                max_cycles=2,
                max_iter_per_cycle=4,
                threshold=0.0,
                gain=0.1,
                psf_sidelobe_factor=1.5,
                min_psf_fraction=0.05,
                max_psf_fraction=0.8,
            )
            | (cycle_overrides or {}),
            gridder="anti_alias",
            deconvolver="mtmfs",
            continuum_mode=continuum_mode,
            restore=True,
            primary_beam_limit=0.2,
            clean_mask=str(mask_path),
            scan_intents=["OBSERVE_TARGET#ON_SOURCE"],
            processing_set_data_group_name="base",
            image_data_variables_keep=[
                "sky_model",
                "sky_residual",
                "point_spread_function",
                "primary_beam",
                "beam_fit_params_point_spread_function",
            ]
            + list(extra_outputs),
            single_precision_image=False,
            processing_function_threads=1,
            n_mapping_parallelism={"frequency": 3},
            memory_mode="in_memory",
            weight_memory_mode="in_memory" if cache_mode == "recompute" else cache_mode,
            visibility_memory_mode=cache_mode,
            wideband_primary_beam_memory_mode=cache_mode,
            overwrite=True,
            vizualize_graph=False,
            compute_backend="dask",
            reduce_mode=reduce_mode,
        )
    with xr.open_zarr(output if read_output is None else read_output) as stored:
        image = stored.load()
    spectral = image.attrs["input_validation"]["spectral_design"]
    assert spectral["weight_assumption"] == "equal"
    assert spectral["support_assumption"] == "selected_frequency_coordinates"
    assert spectral["spectral_design_rank"] == params["n_taylor_terms"]
    assert spectral["spectral_design_rank_precision"] == "float64"
    assert "taylor_hessian_approximation" not in spectral
    return result, image


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("casa", [False, True])
def test_natural_scopes_preserve_cleaned_and_restored_images(
    tmp_path, continuum_input, monkeypatch, continuum_mode, casa
):
    from importlib import import_module

    driver = import_module(
        "astroviper.distributed_applications.imaging.image_continuum_single_field"
    )

    def forbidden_global_density(*args, **kwargs):
        raise AssertionError("Natural weighting must use the local execution path")

    monkeypatch.setattr(
        driver, "prepare_continuum_imaging_weights_global", forbidden_global_density
    )
    store, params, mask_path, _ = continuum_input
    images = {}
    for scope in (None, "local", "global"):
        result, images[scope] = _run(
            store,
            params,
            mask_path,
            tmp_path / f"natural_{scope}.img.zarr",
            continuum_mode,
            scope,
            casa,
            "in_memory",
            "tree",
            weighting="natural",
            mpi_cluster_setup={"max_workers": 2} if scope is not None else None,
        )
        assert result["n_cycles"] > 0
        assert np.isfinite(images[scope].SKY_MODEL).all()
        assert np.max(np.abs(images[scope].SKY_MODEL.values)) > 0
    xr.testing.assert_equal(images[None], images["local"])
    xr.testing.assert_equal(images["global"], images["local"])


def _circular_clean_beam_convolution(plane, beam_parameters, cell_size):
    """Independently apply the fitted unit-peak beam on the periodic image grid."""
    major, minor, position_angle = np.asarray(beam_parameters, dtype=float)
    kernel = elliptical_gaussian_kernel(
        *plane.shape,
        major / cell_size,
        minor / cell_size,
        position_angle,
        plane.dtype,
    )
    return np.fft.irfft2(
        np.fft.rfft2(plane) * np.fft.rfft2(np.fft.ifftshift(kernel)),
        s=plane.shape,
    )


def _assert_restoration_values(image, primary_beam_limit=0.2):
    """Check restoration, PB correction, and restored spectral products."""
    model = image.SKY_MODEL
    residual = image.SKY_RESIDUAL.copy(deep=True)
    # MT-MFS stores normal-equation residuals. Independently solve the small
    # PSF-centre Hankel system for every Taylor coefficient before applying PB
    # correction; do not reuse the production principal-residual helper.
    for time in range(image.sizes["time"]):
        for polarization in range(image.sizes["polarization"]):
            index = {"time": time, "polarization": polarization}
            terms = (
                image.SKY_RESIDUAL.isel(index).transpose("taylor_term", "l", "m").values
            )
            psf = (
                image.POINT_SPREAD_FUNCTION.isel(index)
                .transpose("psf_taylor_order", "l", "m")
                .values
            )
            peak = np.unravel_index(np.argmax(np.abs(psf[0])), psf[0].shape)
            orders = np.add.outer(np.arange(terms.shape[0]), np.arange(terms.shape[0]))
            hessian = psf[:, peak[0], peak[1]][orders]
            residual.data[time, :, polarization] = np.linalg.solve(
                hessian, terms.reshape(terms.shape[0], -1)
            ).reshape(terms.shape)
    primary_beam = image.PRIMARY_BEAM.isel(frequency=0, drop=True)
    primary_beam_taylor = image.PRIMARY_BEAM_TAYLOR
    continuum_mode = primary_beam_taylor.attrs["continuum_mode"]
    if continuum_mode == "mfs":
        corrected_model_stack = divide_taylor_polynomials(
            model,
            primary_beam_taylor,
            primary_beam_limit,
            outside_value=0.0,
        )
        corrected_residual_stack = divide_taylor_polynomials(
            residual,
            primary_beam_taylor,
            primary_beam_limit,
        )
        correction_beam = primary_beam_taylor.isel(taylor_term=0, drop=True)
    else:
        inside = (
            np.isfinite(primary_beam)
            & (primary_beam > 0.0)
            & (primary_beam >= primary_beam_limit)
        )
        corrected_model_stack = xr.where(inside, model / primary_beam, 0.0)
        corrected_residual_stack = (residual / primary_beam).where(inside)
        correction_beam = primary_beam
    fitted_beam = image.BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION
    for dimension in ("frequency", "taylor_term", "psf_taylor_order"):
        if dimension in fitted_beam.dims:
            fitted_beam = fitted_beam.isel({dimension: 0}, drop=True)
    cell_size = abs(float(image.l.values[1] - image.l.values[0]))
    corrected_reference = xr.full_like(residual, np.nan)
    corrected_residual = xr.full_like(residual, np.nan)

    for time in range(image.sizes["time"]):
        for term in range(image.sizes["taylor_term"]):
            for polarization in range(image.sizes["polarization"]):
                index = {
                    "time": time,
                    "taylor_term": term,
                    "polarization": polarization,
                }
                beam_index = {"time": time, "polarization": polarization}
                beam_plane = correction_beam.isel(beam_index).values
                beam_parameters = fitted_beam.isel(beam_index).values

                inside = (
                    np.isfinite(beam_plane)
                    & (beam_plane > 0.0)
                    & (beam_plane >= primary_beam_limit)
                )
                divided_model = corrected_model_stack.isel(index).values
                corrected_residual_plane = corrected_residual_stack.isel(index).values
                expected_corrected = np.full_like(corrected_residual_plane, np.nan)
                expected_corrected[inside] = corrected_residual_plane[inside]
                expected_corrected[inside] += _circular_clean_beam_convolution(
                    divided_model, beam_parameters, cell_size
                )[inside]
                corrected_reference.data[time, term, polarization] = expected_corrected
                corrected_residual.data[time, term, polarization, inside] = (
                    corrected_residual_plane[inside]
                )
                np.testing.assert_allclose(
                    image.SKY_RESTORED_FLAT_SKY.isel(index),
                    expected_corrected,
                    rtol=1e-6,
                    atol=max(
                        float(np.nanmax(np.abs(expected_corrected))) * 1e-8,
                        1e-14,
                    ),
                    equal_nan=True,
                )

    residual_zero = corrected_residual.isel(taylor_term=0, drop=True)
    residual_one = corrected_residual.isel(taylor_term=1, drop=True)
    flat_noise_residual_zero = residual.isel(taylor_term=0, drop=True)
    threshold = abs(flat_noise_residual_zero).max(dim=("l", "m")) / 10.0
    restored_zero = corrected_reference.isel(taylor_term=0, drop=True)
    restored_one = corrected_reference.isel(taylor_term=1, drop=True)
    flat_noise_restored_zero = restored_zero * correction_beam
    valid = (
        np.isfinite(restored_zero)
        & np.isfinite(restored_one)
        & np.isfinite(flat_noise_restored_zero)
        & (abs(flat_noise_restored_zero) > threshold)
        & (restored_zero != 0.0)
    )
    expected_alpha = xr.where(valid, restored_one / restored_zero, np.nan)
    expected_alpha_error = xr.where(
        valid,
        np.sqrt(residual_one**2 + (expected_alpha * residual_zero) ** 2)
        / abs(restored_zero),
        np.nan,
    )
    xr.testing.assert_allclose(image.ALPHA, expected_alpha)
    xr.testing.assert_allclose(image.ALPHA_ERROR, expected_alpha_error)


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("scope", ["local", "global"])
@pytest.mark.parametrize(
    "casa", [False, True], ids=["native-weighting", "casa-weighting"]
)
def test_continuum_configuration_cache_and_reduction_regression(
    tmp_path, continuum_input, continuum_mode, scope, casa
):
    store, params, mask_path, mask = continuum_input
    reference_result, reference = _run(
        store,
        params,
        mask_path,
        tmp_path / "reference.img.zarr",
        continuum_mode,
        scope,
        casa,
        "recompute",
        "tree",
    )
    result, actual = _run(
        store,
        params,
        mask_path,
        tmp_path / "cached.img.zarr",
        continuum_mode,
        scope,
        casa,
        "in_place",
        "single_node",
    )
    products = [
        "SKY_MODEL",
        "SKY_RESIDUAL",
        "POINT_SPREAD_FUNCTION",
        "PRIMARY_BEAM",
        "PRIMARY_BEAM_TAYLOR",
        "BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION",
        "SKY_RESTORED_FLAT_SKY",
        "ALPHA",
        "ALPHA_ERROR",
    ]
    assert "SKY_RESTORED_FLAT_NOISE" not in actual
    assert "SKY_RESTORED_FLAT_NOISE" not in reference
    assert result["n_cycles"] == reference_result["n_cycles"] == 2
    # max_iter is per image plane; the reported total sums polarizations.
    assert (
        0
        < result["cycle_control_state"]["total_iter_done"]
        <= 8 * actual.sizes["polarization"]
    )
    assert (
        result["cycle_control_state"]["total_iter_done"]
        == reference_result["cycle_control_state"]["total_iter_done"]
    )
    assert actual.sizes["taylor_term"] == 2
    assert actual.sizes["psf_taylor_order"] == 3
    assert actual.sizes["frequency"] == 1
    for name in products:
        assert name in actual and name in reference
        assert actual[name].dims == reference[name].dims
        # A peak-scaled floor handles near-zero pixels after different sum order.
        scale = float(np.nanmax(np.abs(reference[name].values)))
        np.testing.assert_allclose(
            actual[name],
            reference[name],
            rtol=1e-6,
            atol=max(scale * 1e-8, 1e-14),
            equal_nan=True,
            err_msg=name,
        )
        xr.testing.assert_allclose(actual[name], result["image"][name])
    assert np.isfinite(actual.SKY_RESIDUAL).all()
    assert np.isfinite(actual.SKY_MODEL).all()
    assert np.max(np.abs(actual.SKY_MODEL.values)) > 0
    outside_mask = ~xr.DataArray(mask, dims=("l", "m"))
    assert (actual.SKY_MODEL.where(outside_mask, 0) == 0).all()
    # Channel caches must not leak into the final public image store.
    assert not any(
        "CACHE" in name or "MVC_" in name or "MFS_" in name for name in actual.data_vars
    )
    beam = actual.PRIMARY_BEAM.isel(frequency=0, drop=True)
    correction_beam = (
        actual.PRIMARY_BEAM_TAYLOR.isel(taylor_term=0, drop=True)
        if continuum_mode == "mfs"
        else beam
    )
    corrected = actual.SKY_RESTORED_FLAT_SKY
    assert corrected.dims == (
        "time",
        "taylor_term",
        "polarization",
        "l",
        "m",
    )
    np.testing.assert_array_equal(
        np.isfinite(corrected),
        (np.isfinite(correction_beam) & (correction_beam >= 0.2)).expand_dims(
            taylor_term=actual.taylor_term, axis=1
        ),
    )
    _assert_restoration_values(actual)


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_continuum_uses_writer_resolved_path(
    tmp_path, continuum_input, monkeypatch, continuum_mode
):
    """Follow XRADIO's returned path for allocation, caches, and final output."""
    import xradio.image

    store, params, mask_path, _ = continuum_input
    requested = tmp_path / "requested.zarr"
    resolved = tmp_path / "requested.img.zarr"
    real_write = xradio.image.write_image
    calls = []

    def write_with_resolved_path(image, imagename, **kwargs):
        calls.append(str(imagename))
        destination = str(resolved) if str(imagename) == str(requested) else imagename
        real_write(image, imagename=destination, **kwargs)
        return [str(destination)]

    # Emulate the modern writer contract even with older supported XRADIO.
    monkeypatch.setattr(xradio.image, "write_image", write_with_resolved_path)
    result, image = _run(
        store,
        params,
        mask_path,
        requested,
        continuum_mode,
        "global",
        True,
        "in_place",
        "tree",
        read_output=resolved,
    )
    assert calls == [str(requested), str(resolved)]
    assert not requested.exists()
    assert resolved.is_dir()
    assert result["n_cycles"] == 2
    assert np.isfinite(image.SKY_RESIDUAL).all()
    assert "SKY_RESTORED_FLAT_SKY" in image
    assert not any("CACHE" in name or "MVC_" in name for name in image.data_vars)


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("max_cycles", [0, 2])
@pytest.mark.parametrize("restore", [False, True])
def test_restoration_state_enters_only_the_final_graph(
    tmp_path, continuum_input, monkeypatch, continuum_mode, max_cycles, restore
):
    """Iteration payloads exclude beam polynomials and repeated static returns."""
    from importlib import import_module

    driver = import_module(
        "astroviper.distributed_applications.imaging.image_continuum_single_field"
    )
    cycle_graph = driver.compute_continuum_graph
    final_graph = driver.compute_continuum_finalization_graph
    cycles, finals = [], []

    def inspect_cycle(**kwargs):
        append_params = kwargs["append_input_params"]
        assert "restoration_xds" not in append_params
        if "static_xds" in append_params:
            assert "PRIMARY_BEAM_TAYLOR" not in append_params["static_xds"]
        result, timing = cycle_graph(**kwargs)
        assert "PRIMARY_BEAM_TAYLOR" not in result["image"]
        first = append_params["is_first_cycle"]
        assert ("static_xds" in result) is first
        assert ("restoration_xds" in result) is (
            first and (restore or continuum_mode == "mvc")
        )
        if first and continuum_mode == "mvc":
            cache = result["static_xds"]
            assert cache.MVC_RESIDUAL_BEAM_SUPPORTED.dtype == np.bool_
            assert "MVC_RESIDUAL_BEAM_CHANNEL_COUNT" not in cache
        if first and continuum_mode == "mfs" and restore:
            assert set(result["restoration_xds"].sizes) == {
                "time",
                "taylor_term",
                "polarization",
                "l",
                "m",
            }
        cycles.append(first)
        return result, timing

    def inspect_final(data, params):
        assert data.keys() == {"image"}
        assert "PRIMARY_BEAM_TAYLOR" not in params["static_xds"]
        finals.append(True)
        return final_graph(data, params)

    monkeypatch.setattr(driver, "compute_continuum_graph", inspect_cycle)
    monkeypatch.setattr(driver, "compute_continuum_finalization_graph", inspect_final)
    store, params, _, _ = continuum_input
    with dask.config.set(scheduler="synchronous"):
        result = image_continuum_single_field(
            ps_store=str(store),
            image_store=str(tmp_path / "final.img.zarr"),
            image_params=params,
            imaging_weights_params={"weighting": "natural"},
            cycle_control_params={
                "max_iter": 4,
                "max_cycles": max_cycles,
                "max_iter_per_cycle": 2,
                "threshold": 0.0,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.5,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
            continuum_mode=continuum_mode,
            deconvolver="mtmfs",
            restore=restore,
            processing_set_data_group_name="base",
            weight_memory_mode="in_memory",
            n_mapping_parallelism={"frequency": 2},
            single_precision_image=False,
            processing_function_threads=1,
        )
    assert len(cycles) == result["n_cycles"] + 1
    assert finals == ([True] if restore or continuum_mode == "mvc" else [])
    assert ("PRIMARY_BEAM_TAYLOR" in result["image"]) is (
        restore or continuum_mode == "mvc"
    )
    assert result["image"].attrs["data_groups"]["model"]["sky"] == "SKY_MODEL"
    assert "PRIMARY_BEAM_TAYLOR" not in result["static_xds"]


@pytest.mark.parametrize("n_taylor_terms", [1, 2, 3])
@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize(
    "restoration_output", ["apparent", "primary_beam_corrected", "both"]
)
def test_restoration_retains_only_available_spectral_products(
    tmp_path, continuum_input, n_taylor_terms, continuum_mode, restoration_output
):
    """The driver writes each promised spectral product and allocates no absent one."""
    store, params, _, _ = continuum_input
    params = {**params, "n_taylor_terms": n_taylor_terms}
    output = tmp_path / f"restored_{n_taylor_terms}_terms.img.zarr"
    with dask.config.set(scheduler="synchronous"):
        image_continuum_single_field(
            ps_store=str(store),
            image_store=str(output),
            image_params=params,
            imaging_weights_params={"weighting": "natural"},
            cycle_control_params={
                "max_iter": 1,
                "max_cycles": 0,
                "threshold": 1e30,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.5,
                "max_iter_per_cycle": 1,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
            deconvolver="hogbom" if n_taylor_terms == 1 else "mtmfs",
            restore=True,
            continuum_mode=continuum_mode,
            restoration_output=restoration_output,
            processing_set_data_group_name="base",
            n_mapping_parallelism={"frequency": 2},
            weight_memory_mode="in_memory",
            processing_function_threads=1,
            single_precision_image=False,
        )
    with xr.open_zarr(output) as stored:
        assert ("SKY_RESTORED_FLAT_SKY" in stored) is (
            restoration_output in {"primary_beam_corrected", "both"}
        )
        assert ("SKY_RESTORED_FLAT_NOISE" in stored) is (
            restoration_output in {"apparent", "both"}
        )
        assert ("ALPHA" in stored) is (n_taylor_terms >= 2)
        assert ("ALPHA_ERROR" in stored) is (n_taylor_terms >= 2)
        assert ("BETA" in stored) is (n_taylor_terms >= 3)


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize("n_taylor_terms", [2, 3, 4])
@pytest.mark.parametrize("existing_output", [False, True])
def test_hogbom_multi_term_rejection_precedes_every_write(
    tmp_path,
    continuum_input,
    monkeypatch,
    continuum_mode,
    restore,
    n_taylor_terms,
    existing_output,
):
    """H5 rejects before writing input weights, creating output, or overwriting it."""
    from importlib import import_module

    import astroviper.utils.io.image_store as image_io

    store, params, _, _ = continuum_input
    params = {**params, "n_taylor_terms": n_taylor_terms}
    output = tmp_path / "refused.img.zarr"
    if existing_output:
        output.mkdir()
        (output / "keep.bin").write_bytes(b"existing output must survive H5 rejection")

    def snapshot(path):
        return {
            str(file.relative_to(path)): file.read_bytes()
            for file in path.rglob("*")
            if file.is_file()
        }

    input_before = snapshot(store)
    output_before = snapshot(output)

    def unexpected_output_write(*args, **kwargs):
        pytest.fail("Imaging write reached before rejecting multi-term Hogbom")

    monkeypatch.setattr(image_io, "write_zarr_image_store", unexpected_output_write)
    node = import_module("astroviper.node_tasks.imaging.image_continuum_single_field")
    monkeypatch.setattr(
        node, "_write_continuum_weights_in_place", unexpected_output_write
    )
    with pytest.raises(ValueError, match="Continuum hogbom requires n_taylor_terms=1"):
        image_continuum_single_field(
            ps_store=str(store),
            image_store=str(output),
            image_params=params,
            imaging_weights_params={
                "weighting": "briggs",
                "robust": 0.5,
                "weighting_scope": "global",
            },
            cycle_control_params={
                "max_iter": 1,
                "max_cycles": 1,
                "threshold": 0.0,
                "gain": 0.1,
                "psf_sidelobe_factor": 1.5,
                "max_iter_per_cycle": 1,
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.8,
            },
            deconvolver="hogbom",
            restore=restore,
            continuum_mode=continuum_mode,
            processing_set_data_group_name="base",
            weight_memory_mode="in_place",
            write_imaging_weights_to_ps=True,
            overwrite=True,
        )
    assert snapshot(store) == input_before
    assert snapshot(output) == output_before
    assert output.exists() is existing_output


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_hessian_reuse_matches_fresh_checks_across_cycles(
    tmp_path, continuum_input, monkeypatch, continuum_mode
):
    from importlib import import_module

    from astroviper.processing_functions.imaging.model_update.deconvolvers import mtmfs

    checks = import_module(
        "astroviper.processing_functions.imaging.config_check.param_check_model_update"
    )
    original_hessian = mtmfs.hessian
    hessian_calls = []

    def count_hessians(*args, **kwargs):
        hessian_calls.append(1)
        return original_hessian(*args, **kwargs)

    monkeypatch.setattr(mtmfs, "hessian", count_hessians)
    original_check = checks.check_model_products
    diagnostic_hessian_calls = []

    def record_checks(*args, **kwargs):
        before = len(hessian_calls)
        result = original_check(*args, **kwargs)
        diagnostic_hessian_calls.append(len(hessian_calls) - before)
        return result

    monkeypatch.setattr(checks, "check_model_products", record_checks)
    store, params, mask_path, _ = continuum_input
    cached_result, cached_image = _run(
        store,
        params,
        mask_path,
        tmp_path / "cached.img.zarr",
        continuum_mode,
        "local",
        False,
        "in_memory",
        "tree",
    )
    assert cached_result["n_cycles"] >= 2
    planes = cached_image.sizes["time"] * cached_image.sizes["polarization"]
    assert sum(diagnostic_hessian_calls) == planes
    assert len(diagnostic_hessian_calls) == cached_result["n_cycles"] + 1
    assert "hessian_cache" not in cached_image.attrs

    # Recompute every diagnostic on the reference run while keeping the same
    # processing path and all numerical inputs.
    def without_reuse(*args, **kwargs):
        kwargs["hessian_cache"] = None
        return record_checks(*args, **kwargs)

    monkeypatch.setattr(checks, "check_model_products", without_reuse)
    hessian_calls.clear()
    diagnostic_hessian_calls.clear()
    fresh_result, fresh_image = _run(
        store,
        params,
        mask_path,
        tmp_path / "fresh.img.zarr",
        continuum_mode,
        "local",
        False,
        "in_memory",
        "tree",
    )
    assert sum(diagnostic_hessian_calls) >= fresh_result["n_cycles"] * planes
    assert cached_result["n_cycles"] == fresh_result["n_cycles"]
    xr.testing.assert_equal(cached_image, fresh_image)
    assert (
        cached_image.attrs["input_validation"] == fresh_image.attrs["input_validation"]
    )


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("threshold", [0.0, 1e-3])
@pytest.mark.parametrize("scope", ["local", "global"])
def test_automatic_cycles_match_the_resolved_explicit_limit(
    tmp_path, continuum_input, continuum_mode, threshold, scope
):
    store, params, mask_path, _ = continuum_input
    automatic, auto_image = _run(
        store,
        params,
        mask_path,
        tmp_path / "auto.img.zarr",
        continuum_mode,
        scope,
        False,
        "in_memory",
        "tree",
        cycle_overrides={"max_cycles": "auto", "threshold": threshold},
    )
    # max_cycles counts down during execution; compare against the original
    # prediction, recorded separately for every dirty-image plane.
    limit = max(
        (
            value
            for value in automatic["cycle_control_state"]["max_cycles_auto"].values()
            if value is not None
        ),
        default=1,
    )
    assert isinstance(limit, int) and limit > 0
    assert any(
        value is not None
        for value in automatic["cycle_control_state"]["max_cycles_auto"].values()
    )
    explicit, explicit_image = _run(
        store,
        params,
        mask_path,
        tmp_path / "explicit.img.zarr",
        continuum_mode,
        scope,
        False,
        "in_memory",
        "tree",
        cycle_overrides={"max_cycles": limit, "threshold": threshold},
    )
    assert automatic["n_cycles"] == explicit["n_cycles"]
    xr.testing.assert_equal(auto_image, explicit_image)


@pytest.mark.parametrize("key", ["visibility", "uv_sampling"])
def test_mfs_retains_requested_uv_products_after_cleaning(
    tmp_path, continuum_input, key
):
    store, params, mask_path, _ = continuum_input
    result, image = _run(
        store,
        params,
        mask_path,
        tmp_path / "uv.img.zarr",
        "mfs",
        "global",
        False,
        "in_memory",
        "tree",
        extra_outputs=[key],
    )
    assert result["n_cycles"] >= 2
    assert {"u", "v"} <= set(image[key.upper()].dims)
    assert np.isfinite(image[key.upper()]).all()
    assert np.any(image[key.upper()].values != 0)
    _, reference = _run(
        store,
        params,
        mask_path,
        tmp_path / "reference.img.zarr",
        "mfs",
        "global",
        False,
        "in_memory",
        "tree",
    )
    for name in (
        "SKY_RESIDUAL",
        "SKY_MODEL",
        "POINT_SPREAD_FUNCTION",
        "SKY_RESTORED_FLAT_SKY",
    ):
        xr.testing.assert_equal(image[name], reference[name])
