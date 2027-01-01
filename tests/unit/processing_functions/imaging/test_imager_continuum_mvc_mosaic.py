"""The continuum imager of a mosaic: whole imaging cycles against the true sky, and against the
imagers of a cube and of one field. The data come from the exact interferometer."""

import functools

import numpy as np
import pytest

from astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north import (
    turn_polarization_to_north,
)
from astroviper.processing_functions.imaging.imaging_setup import wide_field_products
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    MOSAIC_DATA_GROUP,
)
from astroviper.processing_functions.imaging.imaging_setup.wide_field_products import (
    make_antenna_responses,
)
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    orthonormal_to_taylor_terms,
    size_of_terms,
    taylor_factor,
    turn_taylor_residual,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    make_weight_sums,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    add_data_effects,
)
from tests.unit.processing_functions.imaging import exact_small_continuum as continuum
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging import exact_small_mosaic as mosaic
from tests.unit.processing_functions.imaging.test_model_update_continuum_wide_field import (
    SOURCES,
    boxes,
)
from tests.unit.processing_functions.visibility_prediction.test_data_effects import (
    OF_AVERAGED_CHANNELS,
    OF_SMOOTHED_CHANNELS,
)

IMAGER = "continuum_mvc_mosaic"
ALL_ELEMENTS = {"mueller_selection": list(range(16))}
REGION_SIZE = 5.3 * field.ARCMIN


def beam_datasets(models):
    return [field.beam_dataset(model, "circular", np.inf) for model in models]


def with_one_weight(ms_xdt):
    """A gridder with a beam takes one imaging weight for all correlations of a sample."""
    ms_xdt.WEIGHT.values[:] = ms_xdt.WEIGHT.values[..., :1]
    return ms_xdt


def observe(sources, n_time, models=continuum.SCALING_BEAM_MODELS, **options):
    return with_one_weight(
        continuum.observe(
            continuum.WIDE_BAND,
            sources,
            models=models,
            n_time=n_time,
            **continuum.WIDE_FIELD,
            **options,
        )
    )


def prepare(
    measurement_sets,
    n_terms,
    models=continuum.SCALING_BEAM_MODELS,
    taylor_variable="frequency",
    **options,
):
    return continuum.prepare(
        measurement_sets,
        continuum.image_params(
            n_terms,
            np.array(continuum.WIDE_BAND),
            taylor_variable=taylor_variable,
            **continuum.WIDE_FIELD,
        ),
        beam_models=beam_datasets(models),
        **{"imager": IMAGER, "gridder": "aw_projection", **options},
    )


def largest_differences(found_xds, expected_xds):
    """``{name: largest difference}`` of the numbers in two datasets with the same names."""
    assert set(found_xds.data_vars) == set(expected_xds.data_vars)
    return {
        name: float(abs(found_xds[name] - values).max())
        for name, values in expected_xds.data_vars.items()
        if values.dtype.kind == "f"
    }


@pytest.mark.parametrize(
    "models, kernel_params, taylor_variable",
    [
        (continuum.SCALING_BEAM_MODELS, None, "frequency"),
        (continuum.FIXED_BEAM_MODELS, ALL_ELEMENTS, "log_frequency"),
    ],
)
def test_five_sources_of_a_mosaic(models, kernel_params, taylor_variable):
    """In twelve model updates the residual of all terms and Stokes parameters falls below
    1e-6 of the brightest source, with one component pixel for each source. That one is
    7 arcmin beyond the last row of the phase centres, where the primary beam is 0.43."""
    ms_xdt = observe(
        SOURCES,
        18,
        models,
        name=taylor_variable,
        phase_center=continuum.phase_centers(18),
    )
    img_xds, prepared = prepare(
        [ms_xdt],
        3,
        models,
        taylor_variable,
        psf_region_size=REGION_SIZE,
        gridding_kernel_params=kernel_params,
        single_precision_image=True,
    )
    assert img_xds.attrs["imager"] == IMAGER
    sky_xds, result = continuum.clean(img_xds, prepared, clean_mask=boxes())
    assert result["stopdesc"] == "Reached max_cycles"
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    brightest = continuum.brightest_source(primary_beam, SOURCES)
    residual = np.abs(img_xds.SKY_RESIDUAL.values[0][..., primary_beam > 0.1])
    assert residual.max() < 1e-7 * brightest
    pixels = list(zip(sky_xds.L_INDEX.values, sky_xds.M_INDEX.values, strict=True))
    assert pixels == sorted(pixel for pixel, _ in SOURCES)
    errors = continuum.errors_of_terms(img_xds, prepared, sky_xds, SOURCES)
    assert (errors.max(axis=1) < [5e-7, 5e-7, 1e-6]).all()


def with_effects(prepared, models, data_effects):
    """``prepared`` with data that have what the prediction needs for the effects. The setup
    predicts nothing and takes data without it."""
    channels = []
    for image_channel, (ps_xdt, products) in enumerate(prepared["channels"]):
        ps_xdt = {name: ms_xdt.copy(deep=True) for name, ms_xdt in ps_xdt.items()}
        add_data_effects(ps_xdt, "base", data_effects)
        _, img_xds = continuum.channels_of(
            list(ps_xdt.values()), prepared["params"], image_channel
        )
        responses = make_antenna_responses(
            ps_xdt, img_xds, beam_datasets(models), None, MOSAIC_DATA_GROUP
        )
        channels.append((ps_xdt, {**products, "antenna_responses": responses}))
    return {**prepared, "channels": channels}


@pytest.mark.parametrize(
    "data_effects, channel_width",
    [(OF_AVERAGED_CHANNELS, 2e7), (OF_SMOOTHED_CHANNELS, 8e6)],
    ids=["averaged channels", "smoothed channels"],
)
def test_the_effects_of_a_scan(data_effects, channel_width):
    """The antennas move over three fields, a third of the way to the next one in each
    integration of 100 s. The residual of the true sky is below 5e-5 of the brightest source,
    and at least three times as large if the prediction misses one of the effects."""
    length, models = 100.0, continuum.SCALING_BEAM_MODELS
    frequency = np.array([2.05e9, 3.0e9, 3.95e9])
    sources = [(pixel, terms[:2]) for pixel, terms in SOURCES[:2]]
    ms_xdt = with_one_weight(
        continuum.observe(
            frequency,
            sources,
            models=models,
            n_time=9,
            phase_center=np.repeat(continuum.phase_centers(9)[3:6], 3, axis=0),
            time=1772323200.0 + length * np.arange(9),
            channel_width=channel_width,
            hanning_smoothing="hanning_smoothing" in data_effects,
            integration_time=length,
            scan_rate=field.ARCMIN / length * np.array([-7.6 / 3.0, 0.0]),
            n_point=4,
            **continuum.WIDE_FIELD,
        )
    )
    img_xds, prepared = continuum.prepare(
        [ms_xdt],
        continuum.image_params(2, frequency, **continuum.WIDE_FIELD),
        beam_models=beam_datasets(models),
        imager=IMAGER,
        gridder="aw_projection",
    )
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    brightest = continuum.brightest_source(primary_beam, sources)
    sky_xds = continuum.sky(img_xds, sources)

    def largest_residual(names):
        continuum.add_residual(img_xds, with_effects(prepared, models, names), sky_xds)
        residual = img_xds.SKY_RESIDUAL.values[0][..., primary_beam > 0.1]
        return np.abs(residual).max() / brightest

    assert largest_residual(data_effects) < 6e-5
    for effect in data_effects:
        others = [name for name in data_effects if name != effect]
        assert largest_residual(others) > 1.5e-4, effect


@pytest.mark.parametrize("kernel_params", [None, ALL_ELEMENTS])
def test_one_image_channel_is_a_cube(kernel_params, monkeypatch):
    """One image channel and one Taylor term make the images of ``image_cube_mosaic``, if the
    matrices of the beams have the same raster. A cube takes the one that its frequency needs,
    a continuum image that of its whole band: this changes the primary beam by up to 8e-5."""
    models = field.FIXED_BEAM_MODELS
    ms_xdt = with_one_weight(mosaic.observe(n_time=9, models=models))
    options = {
        "beam_models": beam_datasets(models),
        "gridder": "aw_projection",
        "gridding_kernel_params": kernel_params,
    }
    img_xds, prepared = continuum.prepare(
        [ms_xdt.copy(deep=True)],
        continuum.image_params(
            1, [field.FREQUENCY], image_size=tuple(mosaic.IMAGE_SIZE)
        ),
        imager=IMAGER,
        **options,
    )
    continuum.add_residual(img_xds, prepared)
    turn_polarization_to_north(img_xds)
    names = ["point_spread_function", "primary_beam", "sky_residual"]
    for raster, limit in (({"raster_frequency": field.FREQUENCY}, 1e-6), ({}, 2e-4)):
        monkeypatch.setattr(
            wide_field_products,
            "make_weight_sums",
            functools.partial(make_weight_sums, **raster),
        )
        cube_xds, _, _ = mosaic.image(
            [ms_xdt],
            cycle_controls={"max_cycles": 0},
            restore=False,
            image_data_variables_keep=names,
            **options,
        )
        for name in names:
            np.testing.assert_allclose(
                np.squeeze(img_xds[name.upper()].values),
                np.squeeze(cube_xds[name.upper()].values),
                rtol=0,
                atol=limit,
                err_msg=name,
            )


@pytest.mark.parametrize("kernel_params", [None, ALL_ELEMENTS])
def test_one_phase_centre_is_one_field(kernel_params):
    """The imager of a mosaic makes the images and the functions of the regions that the one
    of a single field makes: no beam is in the point spread functions."""
    models = continuum.FIXED_BEAM_MODELS
    ms_xdt = observe(SOURCES[:2], 3, models)
    images, functions = [], []
    for imager in (IMAGER, continuum.IMAGER.name):
        img_xds, prepared = prepare(
            [ms_xdt.copy(deep=True)],
            2,
            models,
            imager=imager,
            psf_region_size=REGION_SIZE,
            gridding_kernel_params=kernel_params,
        )
        assert img_xds.attrs["imager"] == imager
        continuum.add_residual(img_xds, prepared, continuum.sky(img_xds, SOURCES[:1]))
        images.append(img_xds)
        read_region = prepared["config"]["setup_products"]["read_region"]
        functions.append(read_region(20)[0])
    np.testing.assert_allclose(*functions, rtol=0, atol=1e-10)
    differences = largest_differences(*images)
    # The fit of the clean beam ends at a tolerance.
    assert differences.pop("BEAM_FIT_PARAMS_POINT_SPREAD_FUNCTION") < 1e-6
    assert max(differences.values()) < 1e-10, differences


def test_a_wrong_source_at_the_edge_of_the_beam():
    """An error of the sky model must leave its largest residual at its own place, or the
    imaging cycles make it larger. At this source the high channels have only sidelobes, and
    the third term of its spectrum needs them."""
    pixel = (16, 65)
    ms_xdt = observe(SOURCES[:1], 3)
    ms_xdt.VISIBILITY.values[:] = 0.0
    img_xds, prepared = prepare([ms_xdt], 3, imager=continuum.IMAGER.name)
    primary_beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    assert 0.05 < primary_beam[pixel] < 0.06
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    factor, _ = taylor_factor(
        normalization, img_xds.l.values[[pixel[0]]], img_xds.m.values[[pixel[1]]]
    )
    terms = np.zeros((3, 4))
    terms[:, 0] = orthonormal_to_taylor_terms(factor, np.array([[0.0, 0.0, 1.0]]))[0]
    wrong_sky = continuum.sky(img_xds, [(pixel, terms / primary_beam[pixel])])
    continuum.add_residual(img_xds, prepared, wrong_sky)
    turn_taylor_residual(img_xds, normalization, True)
    size = size_of_terms(img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0, :, 0])
    assert abs(size[pixel] - 1.0) < 0.05
    size[tuple(slice(i - 4, i + 5) for i in pixel)] = 0.0
    assert size[primary_beam > 0.05].max() < 0.4


def test_parts_of_the_data():
    """Four Measurement Sets with times of all phase centres against one with all times."""
    ms_xdt = observe(SOURCES[:2], 12, phase_center=continuum.phase_centers(12))
    parts = [
        ms_xdt.isel(time=slice(start, None, 4)).copy(deep=True)
        for start in (2, 0, 3, 1)
    ]
    images = []
    for measurement_sets in (parts, [ms_xdt]):
        img_xds, prepared = prepare(measurement_sets, 2)
        continuum.add_residual(img_xds, prepared, continuum.sky(img_xds, SOURCES[:1]))
        ps_xdt, _ = prepared["channels"][0]
        for of_data in ps_xdt.values():
            assert MOSAIC_DATA_GROUP in of_data.attrs["data_groups"]
        images.append(img_xds)
    differences = largest_differences(*images)
    assert max(differences.values()) < 1e-12, differences
