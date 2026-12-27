"""``image_cube_single_field`` with the beams of the antennas, against the true sky.

The data come from the exact interferometer. The errors are parts of the brightest source.
"""

from functools import cache

import numpy as np
import pytest
import toolviper.utils.logger as logger
import xarray as xr

from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.image_analysis.plane_statistics import (
    calculate_plane_statistics,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.image_cube_single_field import (
    image_cube_single_field,
)
from astroviper.processing_functions.imaging.imaging_conclude import (
    polarization_to_north,
)
from astroviper.processing_functions.imaging.normalization import weight_matrix
from astroviper.processing_functions.imaging.residual_update import predict_sky_model
from astroviper.processing_functions.imaging.utils.cycle_control_heuristics import (
    WIDE_FIELD_CYCLE_CONTROL,
)
from astroviper.processing_functions.visibility_prediction.data_effects import (
    add_data_effects,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging.gridders.gridder_pointing_images import (
    GridderPointingImages,
)
from tests.unit.processing_functions.visibility_prediction.test_data_effects import (
    OF_AVERAGED_CHANNELS,
)

CENTERS = {"circular": field.CENTER, "linear": (1.0, 1.4)}  # near the pole


@pytest.fixture(autouse=True)
def gridder_with_a_beam(monkeypatch):
    """``pointing_images`` applies a round beam to the data; it exists for tests only."""
    monkeypatch.setitem(GRIDDERS, "pointing_images", GridderPointingImages)


def _below_the_pole(arcmin):
    return (1.0, np.pi / 2 - arcmin * field.ARCMIN)


@cache
def _observation(basis, jones_matrices=False):
    models = field.FIXED_BEAM_MODELS if jones_matrices else field.BEAM_MODELS
    return field.observe(basis, center=CENTERS[basis], models=models)


def _with_jones_matrices(basis, mueller_selection=range(16)):
    """The options of a gridder with the beams of the antennas in place of a round one."""
    return {
        "beam_models": [
            field.beam_dataset(model, basis) for model in field.FIXED_BEAM_MODELS
        ],
        "gridding_kernel_params": {"mueller_selection": mueller_selection},
    }


def _largest(errors):
    return {name: values.max() for name, values in errors.items()}


@pytest.mark.parametrize("basis", CENTERS)
@pytest.mark.parametrize(
    "gridder, jones_matrices, single_precision_image",
    [
        ("direct_fourier_transform", False, False),
        ("w_projection", False, True),
        ("anti_alias", False, True),
        ("pointing_images", False, False),
        ("a_projection", False, True),
        ("a_projection", True, False),
        ("aw_projection", False, False),
        ("aw_projection", True, True),
    ],
)
def test_the_model_and_the_images_are_the_true_sky(
    basis, gridder, jones_matrices, single_precision_image
):
    """A gridder that applies a beam takes the round beam of the array, or the Jones
    matrices of the antennas."""
    img_xds, timing_df, _ = field.image(
        [_observation(basis, jones_matrices)],
        basis,
        CENTERS[basis],
        gridder=gridder,
        single_precision_image=single_precision_image,
        **(_with_jones_matrices(basis) if jones_matrices else {}),
    )
    error = _largest(field.errors(img_xds))
    assert error["residual"] < 1e-6 and error["model"] < 1e-6, error
    assert error["restored"] < 2e-6, error
    assert timing_df.n_cycles.item() <= 14
    assert {
        name: img_xds[name].attrs["sky_convention"]
        for name in img_xds.data_vars
        if name.startswith("SKY_")
    } == {
        "SKY_RESIDUAL": "flat_noise",
        "SKY_MODEL": "flat_noise",
        "SKY_RESTORED": "flat_noise",
        "SKY_RESTORED_PRIMARY_BEAM_CORRECTED": "flat_sky",
    }


@pytest.mark.parametrize(
    "basis, center", [("circular", CENTERS["linear"]), ("linear", CENTERS["circular"])]
)
def test_the_first_residual_image_has_the_flux_of_a_source(basis, center):
    """The cycles take the errors of the primary beam and of the flat noise matrix out of
    the model again. In the image of the data themselves they are seen."""
    pixel, stokes = (43, 40), (1.0, 0.6, -0.5, 0.2)
    measurement_sets = [
        field.observe(basis, center=center, sources=[(pixel, stokes)], **options)
        for options in ({}, {"beam_model_map": (1, 1, 0, 1, 1, 1, 1), "seed": 2})
    ]
    img_xds, _, _ = field.image(
        measurement_sets,
        basis,
        center,
        gridder="direct_fourier_transform",
        cycle_controls={"max_iter": 0},
    )
    at_source = img_xds.isel(time=0, frequency=0, l=pixel[0], m=pixel[1])
    flux = at_source.SKY_RESIDUAL.values / at_source.PRIMARY_BEAM.values
    np.testing.assert_allclose(flux, stokes, rtol=0, atol=3e-3)


@pytest.mark.parametrize("basis", CENTERS)
def test_the_pole_inside_of_the_image(basis):
    """Polarized sources are on both sides of it, and north turns by more than 100 degrees
    from one to the other. In the image a source has one angle in all of its sidelobes, so
    the cycles need Q and U relative to the axes of the image.

    A model update stops at half of the peak here. Down to a third of it, as in the other
    tests, some fields with R and L near the pole get false components between the pixels
    of a source, which the data do not see."""
    center = _below_the_pole(1.6)
    img_xds, _, _ = field.image(
        [field.observe(basis, center=center)],
        basis,
        center,
        gridder="direct_fourier_transform",
        cycle_controls={
            "max_cycles": 30,
            "min_psf_fraction": 0.5,
            "max_psf_fraction": 0.5,
        },
    )
    error = _largest(field.errors(img_xds))
    assert max(error.values()) < 1e-6, error


@pytest.mark.parametrize(
    "basis, deconvolver", [("circular", "hogbom"), ("linear", "asp")]
)
def test_point_sources_between_the_pixels(basis, deconvolver):
    """Beside sources on pixels, with the pole inside of the image, where north turns fast
    from one source to the next. Two sources are 1.2 clean beams apart, and one is where the
    primary beam is 0.3. Without a list 30 imaging cycles leave a residual of 1e-5 and errors
    of 6e-3 in the restored image, and with Asp more."""
    center = _below_the_pole(1.6)
    between = [
        ((25.4, 36.3), (2.0, 0.3, -0.2, -0.05)),
        ((12.7, 45.5), (0.5, -0.1, 0.1, 0.06)),
        ((14.2, 50.1), (0.1, 0.01, 0.02, -0.01)),
        ((6.2, 8.7), (0.3, -0.02, 0.03, 0.01)),
    ]
    sources = [*field.SOURCES, *between]
    img_xds, timing_df, record = field.image(
        [field.observe(basis, center=center, sources=sources)],
        basis,
        center,
        gridder="w_projection",
        deconvolver=deconvolver,
    )
    error = _largest(field.errors(img_xds, sources))
    assert max(error.values()) < 1e-6, error
    assert field.errors_of_places(img_xds, sources).max() < 1e-5
    assert timing_df.n_cycles.item() <= 12
    assert timing_df["T_point_sources"].item() > 0.0
    assert timing_df["T_fit_point_sources"].item() > 0.0
    for fields in record.values():
        assert fields["n_listed_point_sources"][-1] == len(sources)


@pytest.mark.parametrize("restore", [False, True])
def test_images_without_a_cycle_are_relative_to_north_too(restore):
    """A source alone in the data has its flux density times the primary beam at its pixel,
    to the precision of the weight matrix."""
    center = _below_the_pole(3.1)
    pixel, flux = (31, 15), (1.0, 0.4, -0.3, 0.1)
    img_xds, timing_df, _ = field.image(
        [field.observe(center=center, sources=((pixel, flux),))],
        center=center,
        gridder="direct_fourier_transform",
        cycle_controls={"max_cycles": 0},
        restore=restore,
    )
    at_source = img_xds.isel(time=0, frequency=0, l=pixel[0], m=pixel[1])
    np.testing.assert_allclose(
        at_source.SKY_RESIDUAL / at_source.PRIMARY_BEAM, flux, atol=3e-3
    )
    # The sky model is there, without a source.
    assert not img_xds.SKY_MODEL.any()
    assert img_xds.POINT_SOURCE_FLUX.isnull().all()
    assert timing_df["T_polarization_to_north"].item() > 0.0
    assert ("SKY_RESTORED" in img_xds) == restore
    if restore:
        np.testing.assert_allclose(
            img_xds.SKY_RESTORED, img_xds.SKY_RESIDUAL, atol=1e-7
        )


def test_cycles_relative_to_north_lead_to_the_same_images_far_from_the_pole(
    monkeypatch,
):
    """There north turns so little from a source to its sidelobes that the cycles repair
    the difference. The restored image is compared at the sources: beside them the clean
    beam holds the angle from the axis m, or that from north."""
    data = [_observation("circular")]
    options = {
        "gridder": "direct_fourier_transform",
        "cycle_controls": {"max_point_sources": 0},
    }
    images = [field.image(data, **options)[0]]

    apply_flat_noise_matrix = weight_matrix.apply_flat_noise_matrix
    image_point_sources = predict_sky_model.image_point_sources
    turn_to_north = polarization_to_north.turn_polarization_to_north

    def apply_and_turn(img_xds, *args, **kwargs):
        apply_flat_noise_matrix(img_xds, *args, **kwargs)
        turn_to_north(img_xds, ["residual"])

    def sources_relative_to_north(*args, **kwargs):
        return image_point_sources(*args, **{**kwargs, "polarization_frame": "north"})

    monkeypatch.setattr(weight_matrix, "apply_flat_noise_matrix", apply_and_turn)
    monkeypatch.setattr(
        predict_sky_model, "image_point_sources", sources_relative_to_north
    )
    monkeypatch.setattr(
        polarization_to_north, "turn_polarization_to_north", lambda *_, **__: None
    )
    images.append(field.image(data, **options)[0])
    for name in ("SKY_RESIDUAL", "SKY_MODEL", "SKY_RESTORED"):
        difference = np.abs(images[0][name] - images[1][name]).values[0, 0]
        assert difference.max() > 0.0
        if name == "SKY_RESTORED":
            difference = np.array([difference[:, *pixel] for pixel, _ in field.SOURCES])
        assert difference.max() < 1e-6, name


def test_without_the_beams_of_the_antennas_there_are_false_sources():
    """The residual gets small here, too, because the image has more pixels than the data
    have numbers. Only the true sky shows the errors."""
    img_xds, _, _ = field.image(
        [_observation("circular")],
        gridder="direct_fourier_transform",
        beam_models=None,
        primary_beam_params={
            "effective_dish_diameter": 25.0,
            "blockage_diameter": 2.36,
        },
    )
    error = _largest(field.errors(img_xds))
    assert error["residual"] > 1e-4 and error["model"] > 1e-2, error
    assert "sky_convention" not in img_xds.SKY_RESIDUAL.attrs
    assert "measurement_equation" not in img_xds.attrs


@pytest.mark.parametrize(
    "gridder, options",
    [
        ("w_projection", {}),
        ("aw_projection", {}),
        ("aw_projection", _with_jones_matrices("circular", [0, 5, 10, 15])),
    ],
    ids=["w_projection", "round beam", "Jones matrices"],
)
def test_measurement_sets_that_differ(gridder, options):
    """The first set has two channels in each channel of the image. The second one has one,
    fewer antennas, most of them of the other type, and another order of the correlations."""
    both = {
        "n_time": 8,
        "models": field.FIXED_BEAM_MODELS if options else field.BEAM_MODELS,
    }
    measurement_sets = [
        field.observe(frequency=(2.92e9, 2.94e9, 3.06e9, 3.08e9), **both),
        field.observe(
            frequency=(2.95e9, 3.05e9),
            order=(0, 3, 1, 2),
            beam_model_map=(1, 1, 0, 1, 1, 1, 1),
            seed=2,
            **both,
        ),
    ]
    img_xds, _, _ = field.image(
        measurement_sets,
        frequency=(2.93e9, 3.07e9),
        gridder=gridder,
        single_precision_image=True,
        **options,
    )
    errors = field.errors(img_xds)
    assert errors["model"].shape == (2, 4)
    error = _largest(errors)
    assert error["residual"] < 1e-6 and error["model"] < 1e-6, error
    assert error["restored"] < 2e-6, error


@pytest.mark.parametrize("with_beam_models", [True, False])
def test_the_order_of_the_correlations(with_beam_models):
    """The images are the same if one Measurement Set has another order, or both."""
    options = (
        {}
        if with_beam_models
        else {
            "beam_models": None,
            "primary_beam_params": {
                "effective_dish_diameter": 25.0,
                "blockage_diameter": 2.36,
            },
        }
    )
    usual = [field.observe(n_time=6), field.observe(n_time=6, seed=2)]
    other = [ms_xdt.copy() for ms_xdt in usual]
    for ms_xdt in other:
        ms_xdt.dataset = ms_xdt.dataset.isel(polarization=[3, 1, 0, 2])
    expected, *images = (
        field.image(
            measurement_sets,
            gridder="direct_fourier_transform",
            cycle_controls={"max_cycles": 2},
            **options,
        )[0]
        for measurement_sets in (usual, [usual[0], other[1]], other)
    )
    for img_xds in images:
        xr.testing.assert_allclose(img_xds, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    "basis, stokes, arcmin",
    [("circular", "IV", None), ("linear", "IQ", None), ("linear", "IQ", 1.6)],
)
def test_two_correlations(basis, stokes, arcmin):
    """They do not tell the other two Stokes parameters. These are 0 here, U relative to the
    axis m of the image: relative to north it has a small value, and a large one with the pole
    in the image."""
    center = _below_the_pole(arcmin) if arcmin else field.CENTER
    axis_m = field.angle_of_axis_m(center)
    sources = []
    for pixel, (i, q, _, v) in field.SOURCES:
        linear = q * ("Q" in stokes) * np.exp(2j * axis_m[pixel])
        flux = (i, linear.real, linear.imag, v * ("V" in stokes))
        sources.append((pixel, flux))
    img_xds, _, _ = field.image(
        [field.observe(basis, order=(0, 3), center=center, sources=sources)],
        basis,
        center,
        stokes=stokes,
        gridder="w_projection",
    )
    error = _largest(field.errors(img_xds, sources))
    assert error["residual"] < 1e-6 and error["model"] < 1e-6, error


def test_the_parameters_of_the_beams_act():
    """The data come from simpler beams, which the parameters make of the beam models."""
    models = [field.at_one_frequency_without_leakage(m) for m in field.BEAM_MODELS]
    img_xds, _, _ = field.image(
        [field.observe(models=models)],
        gridder="direct_fourier_transform",
        beam_params=field.SIMPLER_BEAMS,
    )
    error = _largest(field.errors(img_xds))
    assert error["residual"] < 1e-6 and error["model"] < 1e-6, error


def test_flags_and_a_channel_without_data():
    """Samples without a use hold wrong visibilities, and all data of the second channel
    are flagged."""
    ms_xdt = _observation("circular").copy(deep=True)
    ms_xdt.dataset = (
        ms_xdt.dataset.isel(frequency=[0, 0])
        .assign_coords(frequency=[3.0e9, 3.1e9])
        .copy(deep=True)
    )
    visibility, weight, flag, uvw = (
        ms_xdt[name].values for name in ("VISIBILITY", "WEIGHT", "FLAG", "UVW")
    )
    # In each correlation, 1 % of the samples has a flag and 1 % no weight.
    chance = np.random.default_rng(3).random(flag.shape)
    visibility[chance < 0.02] = 1e3
    flag[chance < 0.01] = True
    weight[(chance > 0.01) & (chance < 0.02)] = 0.0
    # Baselines that are missing in one integration.
    for values in (visibility, weight, uvw):
        values[2, 3:6] = np.nan
    flag[:, :, 1] = True
    img_xds, _, record = field.image(
        [ms_xdt],
        frequency=(3.0e9, 3.1e9),
        gridder="w_projection",
        single_precision_image=True,
        # The other method raises an error for a channel without data.
        psf_fitting_method="astroviper",
    )
    error = _largest(field.errors(img_xds.isel(frequency=[0])))
    assert error["residual"] < 1e-6 and error["model"] < 1e-6, error
    empty = img_xds.isel(frequency=1)
    for name in ("SKY_RESIDUAL", "SKY_MODEL", "PRIMARY_BEAM", "MASK"):
        assert not empty[name].any(), name
    assert np.isnan(empty.SKY_RESTORED_PRIMARY_BEAM_CORRECTED).all()
    for plane, fields in record.items():
        description = np.ravel(fields["stop_description"])[-1]
        assert description.startswith(("Reached threshold", "Zero mask")[plane.chan])
        assert np.isfinite(fields["sensitivity"]) == (plane.chan == 0)


@pytest.mark.parametrize("gridder", ("w_projection", "aw_projection"))
def test_a_sample_that_is_not_finite_counts_as_flagged(gridder):
    """The images, the weights and the beams are sums over the same samples."""
    without_flags = _observation("circular").copy(deep=True)
    without_flags.VISIBILITY.values[1, 4, 0, 2] = complex(0.0, np.nan)
    without_flags.VISIBILITY.values[2, 9, 0, 0] = np.inf
    without_flags.UVW.values[3, 7, 2] = np.nan
    without_flags.WEIGHT.values[4, 5, 0, 1] = np.inf
    with_flags = without_flags.copy(deep=True)
    for time, baseline in ((1, 4), (2, 9), (3, 7), (4, 5)):
        with_flags.FLAG.values[time, baseline] = True
    first, second = (
        field.image(
            [ms_xdt],
            gridder=gridder,
            cycle_controls={"max_cycles": 1},
            image_data_variables_keep=["sky_residual", "point_spread_function"],
        )[0]
        for ms_xdt in (without_flags, with_flags)
    )
    assert "PRIMARY_BEAM" in first and np.isfinite(first.SKY_RESIDUAL).all()
    xr.testing.assert_equal(first, second)


def test_a_strong_source_that_is_not_cleaned(monkeypatch):
    """``PRIMARY_BEAM`` is 0.15 at its pixel. False sources in its sidelobes take over a part
    of its flux, so the last residual is smaller than the flux times ``PRIMARY_BEAM``. It is
    polarized, and the record of Stokes I tells of it."""
    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)
    pixel = (3, 61)
    ms_xdt = field.observe(sources=[*field.SOURCES, (pixel, (20.0, -12.0, 0.0, 0.0))])

    def cycles(cycle_controls, **options):
        messages.clear()
        _, _, record = field.image(
            [ms_xdt], cycle_controls=cycle_controls, restore=False, **options
        )
        residual = max(fields["peakres_nomask"][-1] for fields in record.values())
        return residual, record, [text for text in messages if "sky_components" in text]

    not_cleaned = {"primary_beam_limit": 0.2, "max_point_sources": 0}
    residual, record, (message,) = cycles(not_cleaned)
    assert message.startswith("In 1 of 1 image channels ")
    fields = record.pop((0, 0, 0))
    assert not any("uncleaned_residual" in others for others in record.values())
    assert 0.5 < residual < 1.0
    assert fields["uncleaned_residual"] == pytest.approx(0.153 * 20.0, rel=0.01)
    np.testing.assert_allclose(
        [fields["uncleaned_ra"], fields["uncleaned_dec"]],
        field.source_ra_dec(field.CENTER, pixel),
        rtol=0,
        atol=0.1 * field.CELL,
    )
    assert fields["uncleaned_primary_beam"] == pytest.approx(0.153, abs=1e-3)

    all_cleaned = {"primary_beam_limit": 0.05, "max_point_sources": 0}
    residual, _, messages_of_all = cycles(all_cleaned)
    assert residual < 1e-6 * 20.0 and messages_of_all == []
    # An automatic mask of positive sources leaves out the negative one for another reason.
    positive = {"negative_threshold": 0.0}
    automatic = cycles(all_cleaned, auto_mask_params=positive)
    assert automatic[0] > 0.1 and automatic[2] == []
    # The mask of a user says itself what is cleaned.
    clean_mask = np.zeros(field.IMAGE_SIZE, dtype=bool)
    assert cycles(not_cleaned, clean_mask=clean_mask)[2] == []
    # Without a model update no source is cleaned.
    for limit in ("max_iter", "max_cycles"):
        assert cycles({**not_cleaned, limit: 0})[2] == []
    assert cycles(not_cleaned, log_warnings=False)[2] == []


def test_the_residual_that_tells_of_a_source_that_is_not_cleaned(monkeypatch):
    """The larger one of the first and the last residual, the first one only if it was the
    strongest at the same place."""
    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)

    def stokes_i(*sources, threshold):
        messages.clear()
        _, _, record = field.image(
            [field.observe(sources=[*field.SOURCES, *sources])],
            cycle_controls={
                "primary_beam_limit": 0.2,
                "threshold": threshold,
                "max_point_sources": 0,
            },
            restore=False,
        )
        texts = [text for text in messages if "sky_components" in text]
        return record[(0, 0, 0)], texts

    # Before the first model update the other one of the two was the strongest.
    fields, (message,) = stokes_i(
        ((3, 61), (20.0, 0.0, 0.0, 0.0)),
        ((45, 61), (20.0, 0.0, 0.0, 0.0)),
        threshold=1e-7,
    )
    residual = fields["peakres_nomask"][-1]
    assert residual < 0.3 * 0.153 * 20.0
    assert fields["uncleaned_residual"] == residual
    assert not fields["uncleaned_is_first_residual"]
    assert f"one has {residual:.3g} Jy/beam in the residual image after the" in message

    # The cycles go on below the noise until false sources have most of the flux.
    fields, (message,) = stokes_i(((3, 61), (8.0, 0.0, 0.0, 0.0)), threshold=0.0)
    assert fields["peakres_nomask"][-1] < 10 * fields["sensitivity"]
    assert fields["uncleaned_residual"] == pytest.approx(0.153 * 8.0, rel=0.02)
    assert fields["uncleaned_is_first_residual"]
    assert "one had 1.21 Jy/beam in the residual image before the first" in message

    fields, texts = stokes_i(threshold=0.0)
    assert texts == [] and "uncleaned_residual" not in fields


@pytest.mark.parametrize("gridder", ["aw_projection", "w_projection"])
@pytest.mark.parametrize("image_size, share", [([80, 108], 0.67), ([132, 176], 0.25)])
def test_the_noise_is_that_where_the_beams_reach(image_size, share, gridder):
    """``share`` of the pixels. The gridder with the beams leaves the others empty, and the
    one without them gives them the errors of the primary beam. Neither is noise."""
    noise, pixel = 1e-3, (image_size[0] // 2, image_size[1] // 2 + 4)
    sources = ((pixel, (0.1, 0.02, 0.0, 0.0)),)
    ms_xdt = field.observe(sources=sources, image_size=image_size, n_time=20)
    img_xds, _, record = field.image(
        [field.with_noise(ms_xdt, noise)],
        image_size=image_size,
        gridder=gridder,
        restore=False,
        clean_mask=field.mask_of(sources, image_size),
        cycle_controls={"threshold": 5 * noise},
    )
    limit = WIDE_FIELD_CYCLE_CONTROL["primary_beam_limit"]
    counted = img_xds.PRIMARY_BEAM.values[0, 0, 0] >= limit
    assert counted.mean() == pytest.approx(share, abs=0.02)
    statistics = calculate_plane_statistics(img_xds, primary_beam_limit=limit)
    for plane, fields in enumerate(record.values()):
        # After the model updates and after the last residual update.
        of_record = np.array(fields["mad_rms_outside_mask"])
        assert len(of_record) > 1
        assert of_record == pytest.approx(noise, rel=0.25)
        residual = img_xds.SKY_RESIDUAL.values[0, 0, plane][counted]
        rms = np.sqrt(np.mean(residual**2))
        assert rms == pytest.approx(noise, rel=0.15)
        of_plane = statistics["sky_residual"]["rms"].values[0, 0, plane]
        assert of_plane == pytest.approx(rms, rel=1e-9)


def test_only_stokes_i_tells_of_a_source_near_the_null_of_the_beams(monkeypatch):
    """A gridder without a beam makes the noise of Q, U and V many times larger there, so a
    strong residual in them is no source. At the source ``PRIMARY_BEAM`` is 0.004, and no
    ``primary_beam_limit`` can be so small."""
    messages = []
    monkeypatch.setattr(logger, "warning", messages.append)
    image_size, pixel = [96, 128], (84, 15)

    def named_sources(flux):
        ms_xdt = field.observe(
            sources=[(pixel, (flux, 0.0, 0.0, 0.0))], image_size=image_size
        )
        noise = np.random.default_rng(1).normal(size=(2, *ms_xdt.VISIBILITY.shape))
        noise = (noise[0] + 1j * noise[1]) / np.sqrt(ms_xdt.WEIGHT.values)
        ms_xdt.VISIBILITY.values[...] += noise
        messages.clear()
        _, _, record = field.image(
            [ms_xdt],
            image_size=image_size,
            gridder="w_projection",
            restore=False,
            cycle_controls={"threshold": 1.0},
        )
        in_noise = [f["peakres_nomask"][-1] / f["sensitivity"] for f in record.values()]
        assert max(in_noise[1:]) > 10.0
        sources = {
            tuple(key): fields
            for key, fields in record.items()
            if "uncleaned_residual" in fields
        }
        return sources, [text for text in messages if "sky_components" in text]

    assert named_sources(0.0) == ({}, [])
    # 20 times the noise of 0.028 Jy/beam.
    sources, (message,) = named_sources(141.0)
    assert list(sources) == [(0, 0, 0)]
    residual = sources[0, 0, 0]["uncleaned_residual"]
    assert residual == pytest.approx(141.0 * 0.004, rel=0.1)
    assert message.endswith("PRIMARY_BEAM is 0.004. Give the source in sky_components.")


def test_no_polarization_is_cleaned_beside_a_bright_stokes_i_with_an_empty_mask():
    """This ``sidelobe_threshold`` leaves the unresolved source of 1 Jy out of the mask, but
    not the polarized blob. The leakage of the source stays in the residual of Q, and the
    blob is weaker than the level of I. So the run ends before the first model update."""
    blob = [
        ((36 + 2 * i, 20 + 2 * j), (0.012, 0.01, 0.0, 0.0))
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
    ]
    _, timing_df, record = field.image(
        [field.observe(sources=[((21, 38), (1.0, 0.0, 0.0, 0.0)), *blob])],
        auto_mask_params={"sidelobe_threshold": 3.6},
        restore=False,
    )
    of_i, of_q = record[(0, 0, 0)], record[(0, 1, 0)]
    assert of_i["masksum"] == [0] and of_q["masksum"][0] > 0
    assert timing_df.n_cycles.item() == 0
    assert of_q["stop_code"].imaging == 4  # no progress


def test_q_u_and_v_do_not_wait_for_a_stokes_i_that_hardly_falls():
    """Each model update takes 1 % of the strongest source away. The part of the level of
    Stokes I below which no other plane is cleaned falls from a half to a tenth, once the
    residual of I has not become much smaller for two residual updates in a row."""
    _, _, record = field.image(
        [_observation("circular")],
        cycle_controls={
            "gain": 0.01,
            "max_iter_per_cycle": 1,
            "max_cycles": 6,
            "max_point_sources": 0,
        },
        restore=False,
    )
    psf_fraction = field.CYCLE_CONTROLS["max_psf_fraction"]
    levels = [
        psf_fraction * np.abs(record[0, polarization, 0]["start_peakres"])
        for polarization in range(4)
    ]
    assert levels[0][-1] > 0.9 * levels[0][0]
    shared = levels[0] * np.array([0.5, 0.5, 0.25, 0.125, 0.1, 0.1])
    for polarization in (1, 2, 3):
        np.testing.assert_allclose(
            record[0, polarization, 0]["threshold_per_cycle"],
            np.maximum(levels[polarization], shared),
            rtol=1e-6,
        )
    assert levels[3][-1] < 0.5 * shared[-1]


def test_the_cycles_end_where_the_model_can_not_change_any_more():
    """In single precision, without a threshold: in the end the components of Stokes I are
    smaller than the rounding of the pixels of its sky model."""
    ms_xdt = field.observe()

    def image(max_cycles):
        img_xds, timing_df, record = field.image(
            [ms_xdt],
            cycle_controls={
                "threshold": 0.0,
                "max_cycles": max_cycles,
                "max_point_sources": 0,
            },
            single_precision_image=True,
            restore=False,
        )
        return img_xds, timing_df.n_cycles.item(), record

    img_xds, n_cycles, record = image(40)
    assert 10 < n_cycles < 30
    for fields in record.values():
        assert fields["stop_code"].imaging == 4  # no progress
        assert abs(fields["peakres"][-1]) < 1e-7
    assert record[(0, 0, 0)]["iter_done"][-2] > 0
    before_the_last, _, _ = image(n_cycles - 1)
    assert np.array_equal(
        img_xds.SKY_MODEL[0, 0, 0], before_the_last.SKY_MODEL[0, 0, 0]
    )


def test_a_crowded_field():
    """Twelve sources of 1 Jy to 1 mJy on pixels, one to two beams apart. The sidelobes of the
    strong ones move the peaks of the faint ones. If a model update has one level, 37 of them
    are needed, 1653 pixels have a component at the end, and the errors of the restored image
    are 1.6e-4 Jy."""
    rng = np.random.default_rng(1)
    places = [(8 * i, 8 * j) for i in range(1, 6) for j in range(1, 8)]
    pixels = rng.permutation(places)[:12] + rng.integers(-2, 3, (12, 2))
    polarized = np.insert(0.05 * rng.normal(size=(12, 3)), 0, 1.0, axis=1)
    stokes = np.geomspace(1.0, 1e-3, 12)[:, None] * polarized
    sources = [(tuple(p), s) for p, s in zip(pixels.tolist(), stokes, strict=True)]
    center = (2.0, -0.7)
    img_xds, timing_df, _ = field.image(
        [field.observe(sources=sources, center=center)],
        center=center,
        cycle_controls={
            "max_cycles": 40,
            "threshold": 1e-6,
            "min_psf_fraction": 0.5,
            "max_psf_fraction": 0.5,
            "max_point_sources": 0,
        },
    )
    assert timing_df.n_cycles.item() < 18
    has_component = np.any(img_xds.SKY_MODEL.values[0, 0] != 0, axis=0)
    assert has_component[tuple(pixels.T)].all() and has_component.sum() < 20
    error = _largest(field.errors(img_xds, sources))
    assert error["model"] < 1e-5 and error["restored"] < 1e-5, error


@pytest.mark.parametrize("noise_threshold, flux", [(5.0, 0.004), (8.0, -0.004)])
def test_the_automatic_mask_of_a_faint_polarization_plane(noise_threshold, flux):
    """In the first residual the beams bring five times the flux of the source in Stokes V
    from I to other places of V. With the lower threshold the first mask of V holds them,
    with the higher one it is empty. The last mask holds only the source, of either sign."""
    pixel = (36, 20)
    sources = [
        ((21, 38), (1.0, 0.0, 0.0, 0.0)),
        ((9, 26), (0.8, 0.0, 0.0, 0.0)),
        (pixel, (0.05, 0.0, 0.0, flux)),
    ]
    img_xds, _, record = field.image(
        [field.observe(sources=sources)],
        cycle_controls={"max_point_sources": 0},
        auto_mask_params={
            "sidelobe_threshold": 0.2,
            "noise_threshold": noise_threshold,
            "low_noise_threshold": noise_threshold,
            "min_beam_fraction": 0.0,
        },
    )
    in_v = record[(0, 3, 0)]
    assert (in_v["masksum"][0] > 0) == (noise_threshold == 5.0)
    assert in_v["peakres_nomask"][0] > 5 * abs(flux)
    error = _largest(field.errors(img_xds, sources))
    assert error["residual"] < 1e-6 and error["model"] < 1e-6, error
    masked = np.argwhere(img_xds.MASK.values[0, 0, 3])
    assert len(masked) and np.abs(masked - pixel).max() < 8


def _beams_that_end(ends, basis="circular"):
    """The beam models of the two kinds of antenna, which end at two radii (arcmin), and
    what the imager gets for them."""
    ends = [end * field.ARCMIN for end in ends]
    return [field.beam_model(seed, end) for seed, end in enumerate(ends, 1)], {
        "gridder": "direct_fourier_transform",
        "beam_models": [
            field.beam_dataset(model, basis, valid_radius=end)
            for model, end in zip(field.BEAM_MODELS, ends, strict=True)
        ],
        "beam_params": {"beyond_valid_radius": "zero"},
    }


@pytest.mark.parametrize(
    "basis, ends, primary_beam, n_time, options",
    [
        ("linear", (8.0, 8.0), 0.55, 12, {}),
        # The beam of the gridder goes on beyond the end.
        ("circular", (8.0, 8.0), 0.6, 12, {"gridder": "aw_projection"}),
        (
            "circular",
            (7.1, 7.1),
            0.4,
            12,
            {"clean_mask": np.ones(field.IMAGE_SIZE, dtype=bool)},
        ),
        # Three sources are seen by 10 of the 36 baselines, and have another PSF.
        (
            "linear",
            (8.0, 4.0),
            0.16,
            36,
            {
                "cycle_controls": {
                    "min_psf_fraction": 0.8,
                    "max_psf_fraction": 0.8,
                    "max_cycles": 60,
                }
            },
        ),
    ],
    ids=["one end", "gridder with a beam", "clean mask beyond the end", "two ends"],
)
def test_beams_that_end_where_they_have_power(
    basis, ends, primary_beam, n_time, options
):
    """The antennas see nothing beyond the end of their beams. The farthest source is just
    within it, with this primary beam; in the second case its pointing errors hide it from
    a third of the baselines. Nothing may be cleaned beyond the end, where the residual
    tells nothing of a false component, also if a clean mask goes on there."""
    center = CENTERS[basis]
    beam_models, beams = _beams_that_end(ends, basis)
    observation = field.observe(basis, center=center, n_time=n_time, models=beam_models)
    img_xds, _, record = field.image(
        [observation], basis, center, **{**beams, **options}
    )
    error = _largest(field.errors(img_xds))
    assert max(error.values()) < 1e-6, error
    beam = img_xds.PRIMARY_BEAM.values
    assert beam[0, 0, 0, 40, 45] == pytest.approx(primary_beam, abs=0.02)
    distance = np.hypot(*np.meshgrid(img_xds.l, img_xds.m, indexing="ij"))
    # The pointing errors are below 1.2 arcmin.
    assert not beam[..., distance > (max(ends) + 1.2) * field.ARCMIN].any()
    assert beam[..., distance < (min(ends) - 1.2) * field.ARCMIN].min() > 0.5
    # A clean mask is used down to 0.005.
    np.testing.assert_array_equal(
        img_xds.MASK, beam >= (0.005 if "clean_mask" in options else 0.05)
    )
    assert record[0, 0, 0]["n_listed_point_sources"][-1] == len(field.SOURCES)
    assert np.count_nonzero(img_xds.SKY_MODEL.any(dim="polarization")) < 5
    np.testing.assert_array_equal(
        np.isnan(img_xds.SKY_RESTORED_PRIMARY_BEAM_CORRECTED), beam < 0.05
    )


@pytest.mark.parametrize(
    "gridder, jones_matrices", [("w_projection", False), ("aw_projection", True)]
)
def test_the_pointing_of_an_antenna_without_data_changes_nothing(
    gridder, jones_matrices
):
    """One antenna is parked, one has no pointing, and a third one has none in one
    integration. Their data there have flags. The degridder predicts most of the pixels."""
    usual = field.observe(n_time=4, models=field.FIXED_BEAM_MODELS)
    antennas = np.stack(baseline_antennas(usual), axis=-1)
    for times, antenna in ((slice(None), 8), (slice(None), 7), (1, 5)):
        usual.FLAG[times, (antennas == antenna).any(axis=-1)] = True
    other = usual.copy(deep=True)
    pointing = other["observation_geometry_xds"].POINTING_RA_DEC
    pointing[:, 8, 0] += 2.0  # more than 90 degrees
    pointing[:, 7] = pointing[1, 5] = np.nan
    options = _with_jones_matrices("circular")
    if not jones_matrices:
        del options["gridding_kernel_params"]
    images = [
        field.image(
            [ms_xdt],
            gridder=gridder,
            cycle_controls={"max_cycles": 2, "max_point_sources": 2},
            visibility_prediction_params={
                "n_dft_pixels": 1,
                "convolution_function_tolerance": 1e-3,
            },
            **options,
        )[0]
        for ms_xdt in (usual, other)
    ]
    assert np.isfinite(images[0].SKY_RESIDUAL).all() and images[0].SKY_MODEL.any()
    xr.testing.assert_equal(*images)


def test_extended_emission_beyond_the_end_of_the_beams():
    """Asp finds a Gaussian source at the end of the beams, whose last pixels no antenna
    sees, and a source at a pixel. Its Gaussian components reach far beyond the end, where
    the model loses their flux."""
    i_l, i_m = np.argwhere(np.ones((9, 9))).T - 4
    shape = np.exp(-(i_l**2 + i_m**2) / (2.0 * 1.5**2))
    polarization = np.array([1.0, 0.1, -0.06, 0.02])
    sources = [
        ((41 + i, 47 + j), tuple(flux * polarization))
        for i, j, flux in zip(i_l, i_m, shape / shape.sum(), strict=True)
        if flux > 2e-3
    ]
    sources.append(((21, 30), tuple(polarization)))
    beam_models, beams = _beams_that_end((8.0, 8.0))
    observation = field.observe(models=beam_models, sources=sources, n_time=6)
    img_xds, _, _ = field.image(
        [observation],
        **{**beams, "gridder": "aw_projection"},
        deconvolver="asp",
        cycle_controls={"threshold": 1e-4, "max_iter": 600},
    )
    beam = img_xds.PRIMARY_BEAM.values[0, 0, 0]
    assert not img_xds.SKY_MODEL.values[..., beam == 0.0].any()
    seen = [source for source in sources if beam[source[0]] > 0.0]
    assert 40 < len(seen) < len(sources)
    error = _largest(field.errors(img_xds, seen))
    assert error["residual"] < 1e-3 and error["restored"] < 0.02, error


def _faint_pixels():
    """Pixels all over the field with 0.25 % of the flux density of the sources.

    They are farther apart than the beam, so a deconvolution finds the flux density of
    each. The edge of the image has none: the convolution with the restoring beam goes on
    at the other side.
    """
    pixels = [
        (i_l, i_m)
        for i_l in range(8, 40, 8)
        for i_m in range(8, 56, 8)
        if all(np.hypot(i_l - s_l, i_m - s_m) >= 3 for (s_l, s_m), _ in field.SOURCES)
    ]
    flux = np.array([1.0 + 0.5 * np.sin(0.7 * i_l + 0.4 * i_m) for i_l, i_m in pixels])
    flux *= 0.0025 * sum(stokes[0] for _, stokes in field.SOURCES) / flux.sum()
    polarization = np.array([1.0, 0.3, -0.2, 0.05])
    return [(p, tuple(f * polarization)) for p, f in zip(pixels, flux, strict=True)]


@cache
def _observation_of_faint_pixels(basis):
    """By antennas of one site, which have nearly the same parallactic angle. The pointings
    of two of them are 11 arcsec apart (rms), as in the VLASS."""
    return field.observe(
        basis,
        center=CENTERS[basis],
        sources=(*field.SOURCES, *_faint_pixels()),
        models=field.FIXED_BEAM_MODELS,
        pointing_error=0.09 * field.ARCMIN,
        vertical_spread=0.002,
    )


@pytest.mark.parametrize(
    "basis, gridder, jones_matrices",
    [
        ("circular", "direct_fourier_transform", False),
        ("linear", "anti_alias", False),
        ("circular", "aw_projection", False),
        ("linear", "aw_projection", True),
    ],
)
def test_a_degridder_predicts_the_faint_pixels(basis, gridder, jones_matrices):
    """The direct sum takes the 13 brightest of 26 pixels, whatever makes the images."""
    sources = (*field.SOURCES, *_faint_pixels())
    clean_mask = np.zeros(field.IMAGE_SIZE, dtype=bool)
    clean_mask[tuple(np.transpose([pixel for pixel, _ in sources]))] = True
    options = _with_jones_matrices(basis)
    if not jones_matrices:
        del options["gridding_kernel_params"]
    img_xds, timing_df, record = field.image(
        [_observation_of_faint_pixels(basis)],
        basis,
        CENTERS[basis],
        gridder=gridder,
        clean_mask=clean_mask,
        cycle_controls={
            "exact_psf_subtraction": True,
            "threshold": 2e-8,
            "min_psf_fraction": 0.1,
            "max_psf_fraction": 0.1,
            "max_point_sources": 0,
        },
        visibility_prediction_params={
            "n_dft_pixels": 13,
            # A table with a tenth of the default size. The pointings make the error.
            "convolution_function_tolerance": 1e-3,
        },
        **options,
    )
    error = _largest(field.errors(img_xds, sources))
    assert max(error.values()) < 1e-6, error
    assert timing_df.n_cycles.item() <= 14
    model = img_xds.SKY_MODEL.values.reshape(4, -1)
    faintest = np.argsort(np.abs(model).max(axis=0))[:-13]
    for plane, fields in record.items():
        flux = fields["gridded_model_flux"]
        # The models of the first cycles have fewer than 13 pixels.
        assert len(flux) == timing_df.n_cycles.item() + 1 and flux[1] == 0.0
        # In the record Q and U refer to the axis m, and in the image to north.
        tolerance = 1e-6 if plane.pol in (0, 3) else 1e-2
        expected = model[plane.pol, faintest].sum()
        np.testing.assert_allclose(flux[-1], expected, tolerance)
        assert 1e-3 < fields["gridded_prediction_error"] < 4e-3


def test_the_automatic_mask_has_the_sources_of_both_signs():
    """Each of Q, U and V has positive and negative sources. With a mask of the positive
    ones the model misses the others, but the strongest positive one keeps its flux."""
    default, without_negative = (
        field.image(
            [_observation("circular")],
            gridder="direct_fourier_transform",
            cycle_controls={"max_point_sources": 0},
            auto_mask_params=auto_mask_params,
        )[0]
        for auto_mask_params in ({}, {"negative_threshold": 0.0})
    )
    error = _largest(field.errors(default))
    assert max(error.values()) < 1e-6, error
    pixels, fluxes = zip(*field.SOURCES, strict=True)
    fluxes = np.array(fluxes)
    right, found = (
        np.array([img_xds.SKY_MODEL.values[0, 0, :, *pixel] for pixel in pixels])
        for img_xds in (default, without_negative)
    )
    np.testing.assert_allclose(found[fluxes < 0.0], 0.0, atol=1e-4)
    for polarization in (1, 2, 3):
        strongest = np.argmax(fluxes[:, polarization]), polarization
        assert found[strongest] == pytest.approx(right[strongest], rel=0.1)


def _around(sources):
    mask = np.zeros(field.IMAGE_SIZE, dtype=bool)
    for (i_l, i_m), _ in sources:
        mask[i_l - 2 : i_l + 3, i_m - 2 : i_m + 3] = True
    return mask


def test_dishes_of_two_sizes():
    """The beams of the 42 m dishes end just before their first null. The last source is
    farther out: only the 10 baselines between two 25 m dishes see it. They are a quarter of
    the baselines, but have most of the response there."""
    dishes = [
        {
            "dish_diameter": diameter,
            "blockage_diameter": 2.0,
            "max_radius_1ghz": 3.0 * end * field.ARCMIN,
        }
        for diameter, end in ((42.0, 8.0), (25.0, 20.0))
    ]
    pixel, flux = (24, 4), np.array([0.6, 0.05, 0.02, 0.01])
    sources = [
        ((21, 38), (1.0, 0.1, -0.06, 0.02)),
        ((31, 20), (0.5, -0.04, 0.1, -0.03)),
        (pixel, flux),
    ]

    def image(sources, **options):
        beam_model_map = (1, 0, 1, 0, 1, 0, 1, 0, 1)
        observation = field.observe(
            sources=sources,
            n_time=16,
            beam_model_map=beam_model_map,
            models=dishes,
        )
        beam_models = [
            {"func": "airy", "max_rad_1GHz": dish.pop("max_radius_1ghz"), **dish}
            for dish in map(dict, dishes)
        ]
        return field.image(
            [observation],
            gridder="direct_fourier_transform",
            beam_models=beam_models,
            **options,
        )[0]

    img_xds = image(
        sources,
        cycle_controls={"primary_beam_limit": 0.02},
        clean_mask=_around(sources),
    )
    error = _largest(field.errors(img_xds, sources))
    assert max(error.values()) < 1e-6, error
    found = img_xds.SKY_RESTORED_PRIMARY_BEAM_CORRECTED.values[0, 0, :, *pixel]
    np.testing.assert_allclose(found, flux, atol=1e-6)
    # Before the cycles, the image of the source alone is its flux times the primary beam.
    dirty = image(sources[2:], cycle_controls={"max_cycles": 0})
    np.testing.assert_allclose(
        dirty.SKY_RESIDUAL.values[0, 0, :, *pixel],
        dirty.PRIMARY_BEAM.values[0, 0, :, *pixel] * flux,
        rtol=0.03,
    )


def test_a_source_beyond_the_null_of_the_large_dishes():
    """The last source is 12.7 arcmin from the centre. The beams of the 42 m dishes go through
    zero at 10 arcmin and have no end. With one round beam for all antennas the cycles cannot
    reach this source, and stop with the sky model that fits the data best. With the Jones
    matrices of each antenna in the gridder they converge."""
    large, small = field.FIXED_BEAM_MODELS
    models = [{**large, "radius": large["radius"] * 42.0 / 25.0}, small]
    sources = [
        ((21, 46), (1.0, 0.1, -0.06, 0.02)),
        ((31, 28), (0.5, -0.04, 0.1, -0.03)),
        ((24, 2), (0.6, 0.05, 0.02, 0.01)),
    ]
    size = [48, 80]
    observation = field.observe(
        sources=sources,
        n_time=16,
        beam_model_map=(1, 0, 1, 0, 1, 0, 1, 0, 1),
        models=models,
        image_size=size,
    )

    def image(**options):
        img_xds, _, record = field.image(
            [observation],
            gridder="aw_projection",
            beam_models=[
                field.beam_dataset(model, "circular", dish_diameter=diameter)
                for model, diameter in zip(models, (42.0, 25.0), strict=True)
            ],
            cycle_controls={
                "max_cycles": 40,
                "min_psf_fraction": 0.5,
                "max_psf_fraction": 0.8,
                "primary_beam_limit": 0.01,
            },
            image_size=size,
            **options,
        )
        return _largest(field.errors(img_xds, sources)), record

    error, record = image()
    assert 1e-4 < error["residual"] < 5e-3, error
    for fields in record.values():
        assert fields["stop_description"] == "Imaging cycles diverged"
        assert fields["chi_squared"][-1] == pytest.approx(min(fields["chi_squared"]))

    error, _ = image(gridding_kernel_params={"mueller_selection": list(range(16))})
    assert error["residual"] < 1e-6 and error["restored"] < 1e-4, error


def test_measurement_sets_whose_beams_end_at_different_places():
    """The antennas of the first set do not see the last source. Those of the second set do,
    but have fewer data and none for the second channel."""
    models, options = _beams_that_end((5.0, 9.0))
    pixel = (24, 10)
    sources = [
        ((30, 38), (1.0, 0.1, -0.06, 0.02)),
        ((15, 32), (0.5, -0.04, 0.1, -0.03)),
        (pixel, (0.8, 0.05, 0.02, 0.01)),
    ]
    frequency = (3.0e9, 3.05e9)
    first, second = (
        field.observe(
            sources=sources,
            models=models,
            beam_model_map=(number,) * 9,
            frequency=frequency[: 2 - number],
            n_time=n_time,
            seed=number + 1,
        )
        for number, n_time in enumerate((24, 8))
    )
    img_xds, timing_df, _ = field.image(
        [first, second],
        frequency=frequency,
        cycle_controls={"max_cycles": 20},
        clean_mask=_around(sources),
        **options,
    )
    for channel, seen in enumerate((sources, sources[:2])):
        error = _largest(field.errors(img_xds.isel(frequency=[channel]), seen))
        assert max(error.values()) < 1e-6, error
    assert timing_df.n_cycles.max() < 20
    assert not img_xds.SKY_MODEL.values[0, 1, :, *pixel].any()

    first.dataset = first.dataset.isel(frequency=[1])
    alone = field.image(
        [first], frequency=frequency[1:], cycle_controls={"max_cycles": 0}, **options
    )[0]
    beams = img_xds.PRIMARY_BEAM.values[0, 1], alone.PRIMARY_BEAM.values[0, 0]
    np.testing.assert_allclose(*beams, atol=1e-3)
    np.testing.assert_array_equal(beams[0] > 0.0, beams[1] > 0.0)


def test_an_end_outside_of_the_image_changes_nothing():
    images = []
    for beyond_valid_radius in ("extrapolate", "zero"):
        _, options = _beams_that_end((20.0, 20.0))
        options["beam_params"] = {"beyond_valid_radius": beyond_valid_radius}
        options["cycle_controls"] = {"max_cycles": 2}
        images.append(field.image([_observation("circular")], **options)[0])
    xr.testing.assert_equal(*images)


BEAMS_WITH_AN_END = {
    "beam_models": [
        field.beam_dataset(model, "circular", valid_radius=10 * field.ARCMIN)
        for model in field.BEAM_MODELS
    ],
    "beam_params": {"beyond_valid_radius": "zero"},
}


@pytest.mark.parametrize(
    "options",
    [
        {
            "weighting": {"weighting": "briggs", "robust": 0.5},
            "cycle_controls": {
                "exact_psf_subtraction": True,
                "clean_box": (10, 50, 4, 44),
                "record_iteration_history": True,
            },
        },
        {"cycle_controls": {"max_cycles": "auto", "threshold": 0.0}},
        {"weighting": {"weighting": "uniform"}, "clean_mask": _around(field.SOURCES)},
        BEAMS_WITH_AN_END,
        {**BEAMS_WITH_AN_END, "clean_mask": np.ones(field.IMAGE_SIZE, dtype=bool)},
    ],
    ids=["exact PSF", "automatic cycles", "mask", "end of the beam", "mask of all"],
)
def test_options_lead_to_the_same_sky(options):
    img_xds, _, record = field.image(
        [_observation("circular")], gridder="direct_fourier_transform", **options
    )
    error = _largest(field.errors(img_xds))
    assert error["residual"] < 1e-6 and error["model"] < 1e-6, error
    # The mask and the primary beam correction end at the same place.
    outside = img_xds.PRIMARY_BEAM.values < 0.05
    assert outside.any() == ("beam_params" in options)
    np.testing.assert_array_equal(
        np.isnan(img_xds.SKY_RESTORED_PRIMARY_BEAM_CORRECTED), outside
    )
    if "clean_mask" not in options:
        np.testing.assert_array_equal(img_xds.MASK, ~outside)
        return
    # The mask of a user has no pixel where no beam reaches.
    no_beam = img_xds.PRIMARY_BEAM.values < 5e-3
    np.testing.assert_array_equal(img_xds.MASK, options["clean_mask"] & ~no_beam)
    assert {fields["clean_mask_pixels_left_out"] for fields in record.values()} == {
        np.count_nonzero(no_beam[0, 0, 0] & options["clean_mask"])
    }


@pytest.mark.parametrize("name", ["model", "residual"])
def test_a_data_group_with_the_name_of_a_result(name):
    """The converter calls the visibilities of a calibration model "model". They are imaged
    as any others, and the imaging cycles leave them in the data."""
    options = {"gridder": "w_projection", "cycle_controls": {"max_cycles": 3}}
    of_base = _observation("circular")
    expected, _, _ = field.image([of_base], **options)

    ms_xdt, variable = of_base.copy(), f"VISIBILITY_{name.upper()}"
    ms_xdt.dataset = ms_xdt.dataset.rename(VISIBILITY=variable)
    group = {**ms_xdt.attrs["data_groups"]["base"], "correlated_data": variable}
    ms_xdt.attrs["data_groups"] = {name: group}
    arguments, options = field.image_arguments(
        [ms_xdt], processing_set_data_group_name=name, **options
    )
    timing_df, _ = image_cube_single_field(*arguments, **options)
    ps_xdt, img_xds = arguments[:2]
    assert timing_df.n_cycles.item() == 3
    for image in ("SKY_MODEL", "SKY_RESIDUAL", "SKY_RESTORED"):
        np.testing.assert_array_equal(img_xds[image], expected[image])
    data_groups = ps_xdt["ms_0"].attrs["data_groups"]
    assert data_groups[name]["correlated_data"] == variable
    np.testing.assert_array_equal(ps_xdt["ms_0"][variable], of_base.VISIBILITY)


def _image_with(ms_xdt, data_effects, **options):
    """The image with ``data_effects``. The model is in the pixels of the sources, so that an
    error of the prediction stays in the residual."""
    ms_xdt = ms_xdt.copy(deep=True)
    add_data_effects({"ms_0": ms_xdt}, "base", data_effects)
    img_xds, _, _ = field.image(
        [ms_xdt],
        data_effects=data_effects,
        clean_mask=field.mask_of(field.SOURCES),
        **options,
    )
    return img_xds


def _errors_with(ms_xdt, data_effects):
    """The largest errors of :func:`_image_with`, and the equation of the image."""
    img_xds = _image_with(ms_xdt, data_effects)
    return _largest(field.errors(img_xds)), img_xds.attrs["measurement_equation"]


def test_two_epochs_of_an_array_that_moves_with_the_earth():
    """In March and in August the velocities along the line of sight are -0.97e-4 and 0.96e-4
    of that of light."""
    hours = np.repeat([0.0, 182.0 * 24], 6) + np.tile(np.arange(6), 2)
    ms_xdt = field.observe(time=1772323200.0 + 3600.0 * hours)
    error, record = _errors_with(ms_xdt, None)
    assert error["residual"] > 1e-4 and record["data_effects"] == []
    error, record = _errors_with(ms_xdt, ["aberration"])
    assert max(error.values()) < 1e-6, error
    assert record["data_effects"] == ["aberration"]


def test_each_effect_of_measured_data():
    """Two epochs with channels of 20 MHz and with integrations of 100 s, in each of which the
    antennas move by 1 arcmin. An effect that the prediction does not have leaves errors that
    are five times as large as those of all four."""
    day, length = 86400.0, 100.0
    time = (
        np.repeat([0.0, 0.1, 182.0, 182.1], 3) * day + np.tile(np.arange(3), 4) * length
    )
    ms_xdt = field.observe(
        time=1772323200.0 + time,
        pointing_error=0.1 * field.ARCMIN,
        channel_width=2e7,
        integration_time=length,
        scan_rate=field.ARCMIN / length * np.array([0.8, 0.6]),
        n_point=4,
    )
    error, record = _errors_with(ms_xdt, OF_AVERAGED_CHANNELS)
    assert error["residual"] < 1.2e-5 and error["model"] < 1.6e-5, error
    assert record["data_effects"] == OF_AVERAGED_CHANNELS
    for left_out in OF_AVERAGED_CHANNELS:
        others = [name for name in OF_AVERAGED_CHANNELS if name != left_out]
        error, record = _errors_with(ms_xdt, others)
        assert max(error["residual"], error["model"]) > 6e-5, (left_out, error)
        assert record["data_effects"] == others


@pytest.mark.parametrize(
    "effect, channel_width", [("channel_width", 5e7), ("hanning_smoothing", 2e7)]
)
def test_the_cycles_correct_a_psf_without_the_mean_over_a_channel(
    effect, channel_width
):
    """The mean over 50 MHz and the smoothing of channels of 20 MHz take 1e-3 of a source.
    Only the prediction has this: the PSF and the primary beam keep their bits, and the cycles
    correct what the PSF does not tell."""
    ms_xdt = field.observe(
        beam_model_map=(0,) * 9,
        channel_width=channel_width,
        hanning_smoothing=effect == "hanning_smoothing",
        n_point=4,
    )
    keep = ["sky_residual", "sky_model", "point_spread_function"]
    without, corrected = (
        _image_with(ms_xdt, data_effects, image_data_variables_keep=keep)
        for data_effects in (None, [effect])
    )
    for name in ("POINT_SPREAD_FUNCTION", "PRIMARY_BEAM"):
        np.testing.assert_array_equal(corrected[name], without[name])
    assert _largest(field.errors(without))["model"] > 1e-3
    error = _largest(field.errors(corrected))
    assert error["residual"] < 3e-5 and error["model"] < 1.5e-5, error
