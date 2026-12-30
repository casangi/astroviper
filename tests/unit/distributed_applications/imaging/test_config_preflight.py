"""Public imaging drivers preserve preflight diagnostics in generated images."""

import pytest
from xradio.measurement_set import open_processing_set

from tests.unit.distributed_applications.imaging import (
    test_continuum as continuum_tests,
)
from tests.unit.distributed_applications.imaging.test_point_spread_function_cube_single_field import (
    two_measurement_sets,
)


@pytest.fixture(scope="module")
def generated_store(tmp_path_factory):
    return continuum_tests.wideband_store.__wrapped__(tmp_path_factory)


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize(
    "weighting",
    [
        {"weighting": "natural"},
        {"weighting": "uniform", "weighting_scope": "global"},
        {"weighting": "briggs", "robust": 0.5, "weighting_scope": "local"},
    ],
)
def test_generated_continuum_image_records_coordinate_and_actual_product_checks(
    tmp_path, generated_store, continuum_mode, weighting
):
    from copy import deepcopy

    processing_set = open_processing_set(str(generated_store))
    result, image = continuum_tests._run_tw_hydra_continuum(
        generated_store,
        tmp_path / "validated.img.zarr",
        processing_set,
        2,
        continuum_mode,
        weighting,
        deconvolver="mtmfs",
        primary_beam_params={"telescope": "vla"},
    )
    validation = image.attrs["input_validation"]
    assert validation["spectral_design"]["spectral_design_rank"] == 2
    spectral = validation["spectral_design"]
    assert spectral["weight_assumption"] == "equal"
    assert spectral["support_assumption"] == "selected_frequency_coordinates"
    assert spectral["spectral_design_rank_precision"] == "float64"
    assert "taylor_hessian_approximation" not in spectral
    assert validation["model_products"]["effective_scales"] == [0.0]
    assert validation["model_products"]["taylor_hessian_condition_number"]
    assert (
        validation["model_products"]["taylor_hessian_spatial_blocks"][0]["sampling"]
        == "all_half_fourier_modes"
    )
    assert result["input_validation"] == validation
    # The returned record is independent of the returned image's.
    returned = deepcopy(result["input_validation"])
    image_record = result["image"].attrs["input_validation"]
    image_record["spectral_design"]["spectral_design_rank"] = 0
    image_record["model_products"]["effective_scales"] = [1.0]
    assert result["input_validation"] == returned


def _run_cube(store, output, image_params, *, single_precision_image, overwrite=False):
    """Run the cube entry point with a fixed zero-iteration configuration."""
    import dask
    import xarray as xr

    from astroviper.distributed_applications.imaging import image_cube_single_field

    controls = {
        "max_iter": 0,
        "max_cycles": 0,
        "threshold": 0.0,
        "gain": 0.1,
        "psf_sidelobe_factor": 1.0,
        "max_iter_per_cycle": -1,
        "min_psf_fraction": 0.05,
        "max_psf_fraction": 0.8,
    }
    with dask.config.set(scheduler="synchronous"):
        result = image_cube_single_field(
            str(store),
            str(output),
            image_params,
            {"weighting": "natural"},
            controls,
            processing_set_data_group_name="base",
            n_mapping_parallelism={"frequency": 2},
            single_precision_image=single_precision_image,
            processing_function_threads=1,
            overwrite=overwrite,
        )
    return result, xr.open_zarr(output)


def _image(imager, store, output, processing_set):
    """The image of a cube or MFS run of the chunk engine, replacing ``output``."""
    image_params = continuum_tests._tw_hydra_image_params(processing_set)
    if imager == "cube":
        image_params["n_taylor_terms"] = 1
        return _run_cube(
            store, output, image_params, single_precision_image=True, overwrite=True
        )[1]
    return continuum_tests._run_tw_hydra_continuum(
        store,
        output,
        processing_set,
        2,
        "mfs",
        {"weighting": "natural"},
        image_params=image_params,
        io_engine="chunk",
    )[1]


@pytest.mark.parametrize("imager", ["cube", "mfs"])
def test_measurement_sets_that_name_other_variables(tmp_path, generated_store, imager):
    """The chunk reader takes the variables of every measurement set from one
    data group. Sets that are read and name others are refused before the
    existing output is replaced; the names of a set that is not read, here the
    first, do not matter."""
    import numpy as np

    processing_set = open_processing_set(str(generated_store))
    output = tmp_path / "existing.img.zarr"
    output.mkdir()
    (output / "marker").write_bytes(b"existing output")
    refused = two_measurement_sets(
        generated_store, tmp_path / "refused.ps.zarr", second={"uvw": "UVW_2"}
    )
    with pytest.raises(ValueError, match="ms_1.*'UVW_2' as 'uvw'.*ms_0"):
        _image(imager, refused, output, processing_set)
    assert [path.name for path in output.iterdir()] == ["marker"]
    assert (output / "marker").read_bytes() == b"existing output"

    first_not_read = two_measurement_sets(
        generated_store,
        tmp_path / "first_not_read.ps.zarr",
        first={"uvw": "UVW_2"},
        offsets=(5e9, 0),
    )
    image = _image(imager, first_not_read, output, processing_set)
    reference = _image(
        imager, generated_store, tmp_path / "one.img.zarr", processing_set
    )
    np.testing.assert_array_equal(
        image.POINT_SPREAD_FUNCTION, reference.POINT_SPREAD_FUNCTION
    )
    assert np.all(np.isfinite(image.POINT_SPREAD_FUNCTION))


def test_generated_cube_records_channel_preflight(tmp_path, generated_store):
    processing_set = open_processing_set(str(generated_store))
    image_params = continuum_tests._tw_hydra_image_params(processing_set)
    image_params["n_taylor_terms"] = 1
    result, image = _run_cube(
        generated_store,
        tmp_path / "cube.img.zarr",
        image_params,
        single_precision_image=True,
    )
    assert len(image.attrs["input_validation"]["cube_channel_sampling"]) == 4
    assert result["input_validation"] == image.attrs["input_validation"]
    internal = {
        "frequency_boundaries",
        "image_frequency_boundaries",
        "observation_frequency_boundaries",
    }
    assert not internal.intersection(image.frequency.attrs)
    assert result["image_statistics"]
    for statistics in result["image_statistics"].values():
        assert not internal.intersection(statistics.frequency.attrs)
    image.close()


def test_cube_graph_omits_driver_only_arrays_without_changing_images(
    tmp_path, generated_store, monkeypatch
):
    """Compare execution and serialized graphs with the former full payload."""
    from copy import deepcopy

    import cloudpickle
    import graphviper.graph_tools as graph_tools
    import xarray as xr

    processing_set = open_processing_set(str(generated_store))
    image_params = continuum_tests._tw_hydra_image_params(processing_set)
    image_params["n_taylor_terms"] = 1
    original = deepcopy(image_params)
    real_map = graph_tools.map
    use_full_payload = False

    def compare_payloads(**kwargs):
        params = kwargs["input_params"]
        assert "frequency_coords" not in params["image_params"]
        assert "spectral_diagnostics" not in params
        assert params["input_checked"] is True
        assert params["image_params"] is not image_params
        compact = real_map(**kwargs)
        for task in compact["map"]["input_params"]:
            assert "frequency_coords" not in task["image_params"]
            assert "spectral_diagnostics" not in task
            assert task["task_coords"]["frequency"]["data"].size > 0
            coordinate = task["task_coords"]["frequency"]
            assert len(coordinate["frequency_boundaries"]) == len(coordinate["data"])
            assert set(coordinate["frequency_boundaries"]) == {
                str(float(f)) for f in coordinate["data"]
            }

        with xr.open_zarr(params["image_store"]) as image:
            diagnostics = image.attrs["input_validation"]
        full_params = {
            **params,
            "image_params": image_params,
            "spectral_diagnostics": diagnostics,
        }
        full = real_map(**{**kwargs, "input_params": full_params})
        # Measure real GraphVIPER task structures at both review task counts.
        # Each task owns a copy, as in GraphVIPER's map implementation.
        for count in (16, 118):
            lengths = []
            for graph in (compact, full):
                tasks = graph["map"]["input_params"]
                measured = deepcopy(graph)
                measured["map"]["input_params"] = [
                    {**deepcopy(tasks[index % len(tasks)]), "task_id": index}
                    for index in range(count)
                ]
                lengths.append(len(cloudpickle.dumps(measured)))
            assert lengths[0] < lengths[1]
        return full if use_full_payload else compact

    monkeypatch.setattr(graph_tools, "map", compare_payloads)
    compact_result, compact_image = _run_cube(
        generated_store,
        tmp_path / "compact.img.zarr",
        image_params,
        single_precision_image=False,
    )
    use_full_payload = True
    full_result, full_image = _run_cube(
        generated_store,
        tmp_path / "full.img.zarr",
        image_params,
        single_precision_image=False,
    )
    try:
        # Independent runs have different data-group provenance timestamps.
        xr.testing.assert_equal(compact_image, full_image)
        assert (
            compact_image.attrs["input_validation"]
            == full_image.attrs["input_validation"]
        )
        compact_attrs = deepcopy(compact_image.attrs)
        full_attrs = deepcopy(full_image.attrs)
        for attrs in (compact_attrs, full_attrs):
            for group in attrs["data_groups"].values():
                group.pop("date", None)
        assert compact_attrs == full_attrs
        assert compact_result["input_validation"] == full_result["input_validation"]
        xr.testing.assert_identical(
            xr.Dataset(attrs=image_params), xr.Dataset(attrs=original)
        )
    finally:
        compact_image.close()
        full_image.close()


def test_spectral_failure_leaves_no_output_or_graph(
    monkeypatch, tmp_path, generated_store
):
    def reject(*args, **kwargs):
        raise ValueError("Spectral-design preflight: deliberately unusable selection")

    monkeypatch.setattr(
        "astroviper.node_tasks.imaging.config_check.preflight_imaging_inputs", reject
    )
    output = tmp_path / "rejected.img.zarr"
    processing_set = open_processing_set(str(generated_store))
    with pytest.raises(ValueError, match="Spectral-design preflight"):
        continuum_tests._run_tw_hydra_continuum(
            generated_store,
            output,
            processing_set,
            2,
            "mfs",
            {"weighting": "natural"},
            deconvolver="mtmfs",
        )
    assert not output.exists()


@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
def test_driver_never_requests_a_bulk_gaussian_preflight(
    monkeypatch, tmp_path, generated_store, continuum_mode
):
    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Coordinate preflight requested a Gaussian PSF approximation"
        )

    monkeypatch.setattr(
        "astroviper.processing_functions.imaging.config_check.param_check_model_update.check_taylor_hessian_approximation",
        forbidden,
    )
    output = tmp_path / "coordinate-preflight.img.zarr"
    processing_set = open_processing_set(str(generated_store))
    _, image = continuum_tests._run_tw_hydra_continuum(
        generated_store,
        output,
        processing_set,
        2,
        continuum_mode,
        {"weighting": "natural"},
        deconvolver="mtmfs",
    )
    assert output.exists()
    assert image.attrs["input_validation"]["model_products"][
        "taylor_hessian_condition_number"
    ]


def test_continuum_rejects_msv2_through_shared_storage_check_before_io(
    monkeypatch, tmp_path
):
    from astroviper.distributed_applications.imaging import image_continuum_single_field
    from astroviper.processing_functions.imaging.config_check import (
        param_check_driver_workflow,
    )
    from tests.unit.processing_functions.imaging.config_check.test_full_validation import (
        configuration,
    )

    source = tmp_path / "input.ms"
    source.mkdir()
    (source / "table.dat").write_bytes(b"")
    output = tmp_path / "never-created.img.zarr"
    original = param_check_driver_workflow.check_input_storage
    calls = []

    def check_storage(config, **kwargs):
        calls.append(kwargs)
        return original(config, **kwargs)

    def forbid_open(*args, **kwargs):
        raise AssertionError("MSv2 rejection must precede opening the processing set")

    monkeypatch.setattr(
        param_check_driver_workflow, "check_input_storage", check_storage
    )
    monkeypatch.setattr("xradio.measurement_set.open_processing_set", forbid_open)
    with pytest.raises(ValueError, match="Measurement Set v2"):
        image_continuum_single_field(str(source), str(output), **configuration())
    assert calls == [{"input_is_msv2": True, "allow_msv2": False}]
    assert not output.exists()
    assert sorted(p.name for p in source.iterdir()) == ["table.dat"]


@pytest.mark.parametrize("workflow", ["cube", "mfs", "mvc"])
@pytest.mark.parametrize("dimension", ["dim_0", "stokes"])
@pytest.mark.parametrize("existing_output", [False, True])
def test_bad_polarization_dimensions_fail_before_io(
    monkeypatch, tmp_path, workflow, dimension, existing_output
):
    import xarray as xr

    from astroviper.distributed_applications.imaging import (
        image_continuum_single_field,
        image_cube_single_field,
    )
    from tests.unit.processing_functions.imaging.config_check.test_full_validation import (
        configuration,
    )

    config = configuration()
    coordinates = xr.DataArray(["I", "Q"], dims=dimension)
    original = coordinates.copy(deep=True)
    config["image_params"]["polarization_coords"] = coordinates
    if workflow == "cube":
        config["image_params"]["n_taylor_terms"] = 1
        config["deconvolver"] = "hogbom"
        driver = image_cube_single_field
    else:
        config["continuum_mode"] = workflow
        driver = image_continuum_single_field
    output = tmp_path / "rejected.img.zarr"
    if existing_output:
        output.mkdir()
        (output / "sentinel").write_bytes(b"preserve existing output")

    def forbidden_io(*args, **kwargs):
        raise AssertionError("Invalid polarization dimensions must fail before I/O")

    monkeypatch.setattr("xradio.measurement_set.open_processing_set", forbidden_io)
    monkeypatch.setattr(
        "astroviper.utils.io.image_store.write_zarr_image_store", forbidden_io
    )
    monkeypatch.setattr(
        "astroviper.utils.io.image_store.create_empty_data_variables_on_disk",
        forbidden_io,
    )
    with pytest.raises(
        ValueError, match="polarization_coords DataArray must have dimensions"
    ):
        driver(str(tmp_path / "never-opened.ps.zarr"), str(output), **config)
    if existing_output:
        assert (output / "sentinel").read_bytes() == b"preserve existing output"
        assert list(output.iterdir()) == [output / "sentinel"]
    else:
        assert not output.exists()
    xr.testing.assert_identical(coordinates, original)


@pytest.mark.parametrize("workflow", ["cube", "mfs", "mvc"])
def test_accepted_polarization_containers_produce_identical_images(
    tmp_path, generated_store, workflow
):
    import numpy as np
    import xarray as xr

    processing_set = open_processing_set(str(generated_store))
    images = []
    for coordinates in (
        ["I", "Q"],
        np.array(["I", "Q"]),
        xr.DataArray(["I", "Q"], dims="polarization"),
    ):
        original = (
            coordinates.copy(deep=True)
            if isinstance(coordinates, xr.DataArray)
            else np.array(coordinates, copy=True)
        )
        params = continuum_tests._tw_hydra_image_params(
            processing_set, {"polarization_coords": coordinates}
        )
        output = tmp_path / f"polarization-{len(images)}.img.zarr"
        if workflow == "cube":
            params["n_taylor_terms"] = 1
            _, image = _run_cube(
                generated_store, output, params, single_precision_image=False
            )
        else:
            _, image = continuum_tests._run_tw_hydra_continuum(
                generated_store,
                output,
                processing_set,
                2,
                workflow,
                {"weighting": "natural"},
                image_params=params,
            )
        images.append(image.load())
        image.close()
        if isinstance(coordinates, xr.DataArray):
            xr.testing.assert_identical(coordinates, original)
        else:
            np.testing.assert_array_equal(coordinates, original)
    xr.testing.assert_equal(images[0], images[1])
    xr.testing.assert_equal(images[0], images[2])


@pytest.mark.parametrize("workflow", ["cube", "mfs", "mvc"])
@pytest.mark.parametrize(
    "box",
    [
        (0, 97, 0, 48),
        (0, 96, 0, 49),
        (2, 2, 0, 1),
        (0, 1, 2, 2),
        (10, 9, 0, 1),
        (-1, 96, 0, 48),
    ],
)
@pytest.mark.parametrize("existing_output", [False, True])
def test_invalid_clean_boxes_fail_before_io(
    monkeypatch, tmp_path, workflow, box, existing_output
):
    from astroviper.distributed_applications.imaging import (
        image_continuum_single_field,
        image_cube_single_field,
    )
    from tests.unit.processing_functions.imaging.config_check.test_full_validation import (
        configuration,
    )

    config = configuration()
    config["image_params"].update(image_size=[48, 96], n_taylor_terms=1)
    config["deconvolver"] = "hogbom"
    config["cycle_control_params"]["clean_box"] = box
    if workflow == "cube":
        driver = image_cube_single_field
    else:
        driver = image_continuum_single_field
        config["continuum_mode"] = workflow
    output = tmp_path / "rejected.img.zarr"
    if existing_output:
        output.mkdir()
        (output / "sentinel").write_bytes(b"existing image")

    def forbidden_io(*args, **kwargs):
        raise AssertionError("Invalid clean_box must fail before I/O")

    monkeypatch.setattr("xradio.measurement_set.open_processing_set", forbidden_io)
    monkeypatch.setattr(
        "astroviper.utils.io.image_store.write_zarr_image_store", forbidden_io
    )
    monkeypatch.setattr(
        "astroviper.utils.io.image_store.create_empty_data_variables_on_disk",
        forbidden_io,
    )
    with pytest.raises(ValueError, match="clean_box"):
        driver(str(tmp_path / "never-opened.ps.zarr"), str(output), **config)
    if existing_output:
        assert (output / "sentinel").read_bytes() == b"existing image"
        assert list(output.iterdir()) == [output / "sentinel"]
    else:
        assert not output.exists()


@pytest.mark.parametrize("workflow", ["cube", "mfs", "mvc"])
@pytest.mark.parametrize("weighting", ["briggs", "briggs_abs"])
@pytest.mark.parametrize("existing_output", [False, True])
def test_missing_briggs_robust_fails_before_io(
    monkeypatch, tmp_path, workflow, weighting, existing_output
):
    from astroviper.distributed_applications.imaging import (
        image_continuum_single_field,
        image_cube_single_field,
    )
    from tests.unit.processing_functions.imaging.config_check.test_full_validation import (
        configuration,
    )

    config = configuration()
    config["imaging_weights_params"] = {"weighting": weighting}
    if weighting == "briggs_abs":
        config["imaging_weights_params"]["briggs_abs_noise"] = 1.0
    if workflow == "cube":
        config["image_params"]["n_taylor_terms"] = 1
        config["deconvolver"] = "hogbom"
        driver = image_cube_single_field
    else:
        config["continuum_mode"] = workflow
        driver = image_continuum_single_field
    output = tmp_path / "missing-robust.img.zarr"
    if existing_output:
        output.mkdir()
        (output / "sentinel").write_bytes(b"existing output")

    def forbidden_io(*args, **kwargs):
        raise AssertionError("Missing robust must fail before input reads or writes")

    monkeypatch.setattr("xradio.measurement_set.open_processing_set", forbidden_io)
    monkeypatch.setattr(
        "astroviper.utils.io.image_store.write_zarr_image_store", forbidden_io
    )
    monkeypatch.setattr(
        "astroviper.utils.io.image_store.create_empty_data_variables_on_disk",
        forbidden_io,
    )
    with pytest.raises(KeyError, match="robust"):
        driver(str(tmp_path / "never-opened.ps.zarr"), str(output), **config)
    assert "robust" not in config["imaging_weights_params"]
    if existing_output:
        assert (output / "sentinel").read_bytes() == b"existing output"
        assert list(output.iterdir()) == [output / "sentinel"]
    else:
        assert not output.exists()


@pytest.mark.parametrize("workflow", ["cube", "mfs"])
@pytest.mark.parametrize("fft_backend", ["numpy", "SciPy", "fftw", "NumPy"])
def test_the_imagers_take_numpy_and_refuse_misspelt_fft_backends(
    monkeypatch, tmp_path, workflow, fft_backend
):
    """Both imagers' schemas allow "numpy": the run passes every check and reaches
    the processing set. A misspelt library is refused before any I/O."""
    from astroviper.distributed_applications.imaging import (
        image_continuum_single_field,
        image_cube_single_field,
    )
    from tests.unit.processing_functions.imaging.config_check.test_full_validation import (
        configuration,
    )

    config = configuration()
    config["fft_backend"] = fft_backend
    if workflow == "cube":
        config["image_params"]["n_taylor_terms"] = 1
        config["deconvolver"] = "hogbom"
        driver = image_cube_single_field
    else:
        config["continuum_mode"] = workflow
        driver = image_continuum_single_field

    def opened(*args, **kwargs):
        raise RuntimeError("the processing set is opened")

    monkeypatch.setattr("xradio.measurement_set.open_processing_set", opened)
    output = tmp_path / "never-created.img.zarr"
    if fft_backend == "numpy":
        expected = pytest.raises(RuntimeError, match="the processing set is opened")
    else:
        expected = pytest.raises(AssertionError, match="fft_backend")  # the schema
    with expected:
        driver(str(tmp_path / "never-opened.ps.zarr"), str(output), **config)
    assert not output.exists()


@pytest.mark.parametrize("scope", ["local", "global"])
def test_spectral_weighting_defaults_to_false(tmp_path, generated_store, scope):
    import numpy as np

    ps = open_processing_set(str(generated_store))
    residuals = []
    for name, options in [("default", {}), ("disabled", {"spectral_weighting": False})]:
        run, image = continuum_tests._run_tw_hydra_continuum(
            generated_store,
            tmp_path / f"{name}.img.zarr",
            ps,
            2,
            "mfs",
            {"weighting": "uniform", "weighting_scope": scope, **options},
            primary_beam_params={"telescope": "vla"},
        )
        assert "spectral_weighting" not in run
        assert "spectral_weighting" not in image.attrs
        residuals.append(image.SKY_RESIDUAL.values)
    np.testing.assert_array_equal(*residuals)


def test_channel_weighting_reads_observed_data_in_initial_gridding(
    tmp_path, generated_store, monkeypatch
):
    from astroviper.node_tasks import load_data

    reads = []
    load = load_data.load_processing_set

    def observe_load(*args, **kwargs):
        if kwargs.get("load_correlated_data", True):
            reads.extend(kwargs["frequency_coords"])
        return load(*args, **kwargs)

    monkeypatch.setattr(load_data, "load_processing_set", observe_load)
    processing_set = open_processing_set(str(generated_store))
    output = tmp_path / "channel.img.zarr"
    weights = {"weighting": "uniform", "spectral_weighting": True}

    def run(n_chunks):
        return continuum_tests._run_tw_hydra_continuum(
            generated_store,
            output,
            processing_set,
            n_chunks,
            "mfs",
            weights,
            primary_beam_params={"telescope": "vla"},
            visibility_memory_mode="in_memory",
        )

    with pytest.raises(ValueError, match="one output channel per task"):
        run(2)
    assert not output.exists()
    assert not reads
    result, image = run(None)
    diagnostics = result["spectral_weighting"]
    assert image.attrs["spectral_weighting"] == diagnostics
    assert sorted(reads) == sorted(float(key) for key in diagnostics)
    assert len(diagnostics) == 4


@pytest.mark.parametrize("mode,method", [("mfs", "briggs"), ("mvc", "uniform")])
def test_global_channel_weights_match_across_partitions_and_weight_caches(
    tmp_path, generated_store, mode, method, monkeypatch
):
    import numpy as np

    from astroviper.node_tasks import load_data
    from astroviper.processing_functions.imaging import (
        relative_error_weighting as spectral,
    )

    observed_reads = []
    estimates = []
    load = load_data.load_processing_set
    measure = spectral.apply_output_channel_weights

    def traced_load(*args, **kw):
        if kw.get("load_correlated_data", True):
            observed_reads.extend(kw["frequency_coords"])
        return load(*args, **kw)

    def traced_measure(ps, image, group):
        estimates.extend(image.frequency.values)
        return measure(ps, image, group)

    monkeypatch.setattr(load_data, "load_processing_set", traced_load)
    monkeypatch.setattr(spectral, "apply_output_channel_weights", traced_measure)
    ps = open_processing_set(str(generated_store))
    weights = {
        "weighting": method,
        "weighting_scope": "global",
    }
    if method == "briggs":
        weights["robust"] = 0
    reports = []
    residuals = []
    for chunks, storage, vis_mode in [
        (1, "in_memory", "in_memory"),
        (2, "in_place", "in_place"),
        (4, "in_memory", "recompute"),
    ]:
        estimates.clear()
        observed_reads.clear()
        run, image = continuum_tests._run_tw_hydra_continuum(
            generated_store,
            tmp_path / f"global-{chunks}.img.zarr",
            ps,
            chunks,
            mode,
            {**weights, "spectral_weighting": True},
            primary_beam_params={"telescope": "vla"},
            visibility_memory_mode=vis_mode,
            weight_memory_mode=storage,
            io_engine="chunk",
        )
        report = run["spectral_weighting"]
        assert report == image.attrs["spectral_weighting"]
        frequencies = sorted(float(key) for key in report)
        assert len(frequencies) == 4
        assert sorted(estimates) == frequencies
        stages = {graph["stage"] for graph in run["timing_graphs"]}
        assert "global weight density" in stages
        assert "global weight degridding" not in stages
        # Recompute reloads observed data on later residual cycles.
        imaging_reads = 1
        if vis_mode == "recompute":
            imaging_reads = sum(
                g["stage_kind"] == "imaging_cycle" or g["stage"] == "final residual"
                for g in run["timing_graphs"]
            )
        assert sorted(observed_reads) == sorted(frequencies * imaging_reads)
        reports.append(report)
        residuals.append(image.SKY_RESIDUAL.values)
    for report, residual in zip(reports[1:], residuals[1:], strict=True):
        for freq, stats in report.items():
            assert stats == pytest.approx(reports[0][freq])
        np.testing.assert_allclose(residual, residuals[0], rtol=1e-8, atol=1e-10)
