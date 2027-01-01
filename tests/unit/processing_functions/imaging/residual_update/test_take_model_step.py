"""How much of a change of the sky model stays: on planes calculated by hand, and in the
imaging cycles of the exact interferometer."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging import utils
from astroviper.processing_functions.imaging.imager_registry import IMAGERS
from astroviper.processing_functions.imaging.residual_update import (
    chi_squared,
    take_model_step,
)
from astroviper.processing_functions.imaging.residual_update.sky_model_pixels import (
    find_model_pixels,
)
from astroviper.processing_functions.imaging.residual_update.take_model_step import (
    remember_model_step,
    squares_after_part,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    make_point_source_list,
    point_sources_of_channel,
    set_point_sources_of_channel,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging import exact_small_mosaic as mosaic
from tests.unit.processing_functions.simulation import exact_interferometer as exact

DIMS = ("time", "frequency", "polarization", "l", "m")
MOSAIC_CENTER = (1.0, np.radians(-20.0))
POLE_IN_THE_IMAGE = (1.0, np.pi / 2 - 1.6 * field.ARCMIN)


@pytest.fixture(scope="module")
def measurement_set():
    return field.observe(n_time=6)


def _whole_changes(img_xds, *_):
    """In place of ``take_model_step``: without the rule."""
    shape = img_xds.SKY_MODEL.shape[:3]
    return np.ones(shape), np.zeros((2, *shape))


def _replace_method(monkeypatch, imager, name, method):
    """Register, in place of an imager, one with another static method."""
    registered = IMAGERS[imager]
    changed = type(registered)("Changed", (registered,), {name: staticmethod(method)})
    monkeypatch.setitem(IMAGERS, imager, changed)


def _images_of_the_cycles(monkeypatch, imager):
    """A list that gets a copy of the images when the cycles of a run have ended, before Q
    and U are turned to north."""
    images, imaging_conclude = [], IMAGERS[imager].imaging_conclude

    def with_a_copy(img_xds, *args, **kwargs):
        images.append(img_xds.copy(deep=True))
        return imaging_conclude(img_xds, *args, **kwargs)

    _replace_method(monkeypatch, imager, "imaging_conclude", with_a_copy)
    return images


def planes_with_changes(is_first_update):
    """Six planes of 20 values with the residual ``H (sky - model)``. ``H`` is a random matrix,
    symmetric and positive, so the sum of the squares ``x^T H x`` with ``x = sky - model`` is a
    parabola along each change.

    Returns ``H``, the sky, the sky model before and after its change, and the part of the
    change that has to stay. The last plane must have a residual that is not finite after it.
    """
    rng = np.random.default_rng(5)
    square_root = rng.normal(size=(20, 20))
    response = square_root @ square_root.T / 20 + np.eye(20)
    sky = np.zeros((6, 20))
    for plane in sky:
        plane[rng.choice(20, 4, replace=False)] = rng.normal(size=4)
    sky[0] = rng.normal(size=20)
    old = np.zeros_like(sky) if is_first_update else 0.6 * sky
    other = np.zeros(20)
    other[[2, 7, 11]] = rng.normal(size=3)
    # The part of ``other`` that is the best, by the formula of the parabola.
    best = other @ response @ (sky - old)[4] / (other @ response @ other)
    missing = sky - old
    changes = [
        3.0 * missing[0],  # three times too long
        missing[1] / 0.76,  # a little too long
        0.0 * missing[2],  # none
        -missing[3],  # the wrong way
        other * best / 0.6,  # 0.6 of it is the best
        missing[5],  # its residual is not finite
    ]
    return response, sky, old, old + changes, [1 / 3, 1.0, 1.0, 0.0, 0.6, 0.0]


def check_the_squares(is_first_update, model, part, slopes):
    """Compare the estimates of the sum of the squares of :func:`planes_with_changes` with
    the parabolas: for a plane alone, and for some as the planes of one channel. Nothing is
    left of plane 0, so it cannot be alone."""
    response, sky, old, new, _ = planes_with_changes(is_first_update)
    before, after, of_part = (
        np.sum((sky - m) @ response * (sky - m), 1) for m in (old, new, model)
    )
    after[5] = np.nan
    for planes in ([1], [2], [3], [4], [5], [0, 1, 2, 3, 4], [1, 2, 4]):
        found = squares_after_part(
            before[planes].sum(), after[planes].sum(), part[planes], slopes[:, planes]
        )
        expected = of_part[planes].sum()
        assert found == pytest.approx(expected, rel=1e-12, abs=1e-12), planes
    # The whole changes of all of these planes have made the sum larger, and those of the
    # last ones smaller.
    assert after[:5].sum() > before[:5].sum()
    assert after[planes].sum() < before[planes].sum()


def check_the_parts(is_first_update, model, residual_of_part):
    """Compare the result of a step rule on :func:`planes_with_changes` with its parts."""
    response, sky, old, new, expected_part = planes_with_changes(is_first_update)
    for i in (1, 2):
        assert np.array_equal(model[i], new[i])
        assert np.array_equal(residual_of_part[i], ((sky - new) @ response)[i])
    for i in (3, 5):
        assert np.array_equal(model[i], old[i])
        assert np.array_equal(residual_of_part[i], ((sky - old) @ response)[i])
    np.testing.assert_allclose(model[0], sky[0], rtol=0, atol=1e-12)
    kept = old[4] + expected_part[4] * (new[4] - old[4])
    np.testing.assert_allclose(model[4], kept, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        residual_of_part[[0, 4]],
        (sky - model)[[0, 4]] @ response,
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize("length, largest_error", [(1.2, 0.004), (3, 0.03), (40, 0.05)])
def test_an_error_of_the_slopes(length, largest_error):
    """A change that is so many times too long would take 9 of 10 with its best part. The
    images tell its slopes to 2 %."""
    before, decrease = 10.0, 9.0
    slopes = decrease * length * np.array([[1.0], [1.0 - length]])
    after = before - slopes.sum()
    found = squares_after_part(
        before, after, np.array([1.0 / length]), slopes * [[1.02], [0.98]]
    )
    assert abs(found - (before - decrease)) < largest_error * decrease


@pytest.mark.parametrize("block_pixels", [1 << 18, 7])
@pytest.mark.parametrize("is_first_update", [False, True])
def test_the_best_part_of_a_change_stays(is_first_update, block_pixels, monkeypatch):
    """Planes of 4 x 5 pixels, in two channels and three polarizations. The pixels with flux
    are read all together, or each plane in blocks of seven pixels."""
    monkeypatch.setattr(take_model_step, "_BLOCK_PIXELS", block_pixels)
    response, sky, old, new, expected_part = planes_with_changes(is_first_update)
    residual = (sky - old) @ response
    shape = (1, 2, 3, 4, 5)
    img_xds = xr.Dataset({"SKY_RESIDUAL": (DIMS, residual.reshape(shape).copy())})
    img_xds.attrs["data_groups"] = {"residual": {"sky": "SKY_RESIDUAL"}}
    if not is_first_update:
        img_xds["SKY_MODEL"] = (DIMS, old.reshape(shape).copy())
        img_xds.attrs["data_groups"]["model"] = {"sky": "SKY_MODEL"}
    pixels = {} if is_first_update else find_model_pixels(img_xds.SKY_MODEL)
    previous = remember_model_step(img_xds, pixels)
    # A model update changes the images in place.
    if is_first_update:
        img_xds["SKY_MODEL"] = (DIMS, np.empty(shape))
        img_xds.attrs["data_groups"]["model"] = {"sky": "SKY_MODEL"}
    new_residual = (sky - new) @ response
    new_residual[5] = np.nan
    img_xds.SKY_MODEL.values[:] = new.reshape(shape)
    img_xds.SKY_RESIDUAL.values[:] = new_residual.reshape(shape)

    has_changed = take_model_step.find_changed_planes(img_xds, previous)
    assert has_changed.ravel().tolist() == [True, True, False, True, True, True]
    pixels = find_model_pixels(img_xds.SKY_MODEL)
    part, slopes = take_model_step.take_model_step(img_xds, previous, pixels, 2)

    np.testing.assert_allclose(part.reshape(6), expected_part, rtol=1e-12)
    for plane, found in find_model_pixels(img_xds.SKY_MODEL).items():
        assert pixels[plane].is_same(found)
    model = img_xds.SKY_MODEL.values.reshape(6, 20)
    check_the_parts(is_first_update, model, img_xds.SKY_RESIDUAL.values.reshape(6, 20))
    check_the_squares(is_first_update, model, part.reshape(6), slopes.reshape(2, 6))


@pytest.mark.parametrize("is_first_update", [False, True])
def test_the_best_part_of_a_change_of_taylor_terms_stays(is_first_update, monkeypatch):
    """The same numbers as two orthonormal Taylor terms of 5 x 2 pixels in six polarizations.
    The sky model has other terms than the residual, and it is a list of pixels. The residual
    of before is read two rows at a time."""
    monkeypatch.setattr(take_model_step, "_PIXELS_AT_ONCE", 5)
    response, sky, old, new, expected_part = planes_with_changes(is_first_update)
    # The Taylor terms of each pixel from its orthonormal ones, and back without rounding.
    to_sky = np.array([[0.0, 4.0], [0.5, 0.0]])
    dims = ("time", "taylor_term", "polarization", "l", "m")

    def image(values):
        return values.reshape(6, 2, 5, 2).swapaxes(0, 1)[None].copy()

    def pixels(values):
        """``[pixel, taylor_term, polarization]`` of the ten pixels."""
        return values.reshape(6, 2, 10).transpose(2, 1, 0)

    l_index, m_index = np.divmod(np.arange(10), 2)
    of_list = ("pixel", "taylor_term", "polarization")
    sky_xds = xr.Dataset(
        {
            "SKY": (of_list, np.einsum("qt,pqu->ptu", to_sky, pixels(new))),
            "PREVIOUS_SKY": (of_list, np.einsum("qt,pqu->ptu", to_sky, pixels(old))),
            "ORTHONORMAL_STEP": (of_list, pixels(new - old)),
            "L_INDEX": ("pixel", l_index),
            "M_INDEX": ("pixel", m_index),
        }
    )
    has_flux = np.any((pixels(old) != 0) | (pixels(new) != 0), axis=(1, 2))
    sky_xds = sky_xds.isel(pixel=has_flux)
    given = sky_xds.copy(deep=True)
    new_residual = (sky - new) @ response
    new_residual[5] = np.nan
    img_xds = xr.Dataset({"SKY_RESIDUAL_ORTHONORMAL": (dims, image(new_residual))})
    group = {"sky": "SKY_RESIDUAL_ORTHONORMAL"}
    img_xds.attrs["data_groups"] = {"residual": group}
    old_residual, read = image((sky - old) @ response), []

    def read_rows(rows):
        read.append((rows.start, rows.stop))
        return old_residual[..., rows, :]

    has_changed = take_model_step.find_changed_taylor_planes(sky_xds)
    assert has_changed.tolist() == [[[True, True, False, True, True, True]]]
    judged_xds, part, slopes = take_model_step.take_taylor_model_step(
        img_xds, sky_xds, read_rows, processing_function_threads=2
    )

    assert read == 2 * [(0, 2), (2, 4), (4, 5)]
    xr.testing.assert_identical(sky_xds, given)
    np.testing.assert_allclose(part, np.reshape(expected_part, (1, 1, 6)), rtol=1e-12)
    assert set(judged_xds.data_vars) == {"SKY", "L_INDEX", "M_INDEX"}
    assert (judged_xds.SKY != 0).any(("taylor_term", "polarization")).all()
    # Back to the numbers of the planes. A pixel that is not in the list has no flux.
    model = np.zeros((10, 2, 6))
    where = 2 * judged_xds.L_INDEX.values + judged_xds.M_INDEX.values
    model[where] = np.einsum("qt,pqu->ptu", np.linalg.inv(to_sky), judged_xds.SKY)
    model = model.transpose(2, 1, 0).reshape(6, 20)
    residual = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0].swapaxes(0, 1)
    check_the_parts(is_first_update, model, residual.reshape(6, 20))
    check_the_squares(is_first_update, model, part[0, 0], slopes[:, 0, 0])


def image_with_a_change():
    """An image of 6 x 3 pixels with a change in one of two components, which goes down the
    slope before the change and after it."""
    rng = np.random.default_rng(2)
    residual = rng.normal(size=(1, 2, 4, 6, 3)).astype(np.float32)
    dims = ("time", "taylor_term", "polarization", "l", "m")
    img_xds = xr.Dataset({"SKY_RESIDUAL_ORTHONORMAL": (dims, residual.copy())})
    group = {"sky": "SKY_RESIDUAL_ORTHONORMAL"}
    img_xds.attrs["data_groups"] = {"residual": group}
    step = np.zeros((2, 2, 4))
    step[1] = residual[0, :, :, 5, 1]
    of_list = ("pixel", "taylor_term", "polarization")
    sky_xds = xr.Dataset(
        {
            "SKY": (of_list, 1.0 + step),
            "PREVIOUS_SKY": (of_list, np.ones_like(step)),
            "ORTHONORMAL_STEP": (of_list, step),
            "L_INDEX": ("pixel", np.array([0, 5])),
            "M_INDEX": ("pixel", np.array([2, 1])),
        }
    )
    return img_xds, sky_xds, 1.5 * residual


def test_a_whole_change_of_taylor_terms_keeps_every_bit():
    img_xds, sky_xds, old_residual = image_with_a_change()
    given = img_xds.copy(deep=True)
    judged_xds, part, _ = take_model_step.take_taylor_model_step(
        img_xds, sky_xds, lambda rows: old_residual[..., rows, :]
    )
    assert (part == 1.0).all()
    xr.testing.assert_identical(img_xds, given)
    expected = sky_xds.drop_vars(["ORTHONORMAL_STEP", "PREVIOUS_SKY"])
    xr.testing.assert_identical(judged_xds, expected)


def test_a_residual_of_other_rows_is_refused(monkeypatch):
    """The whole image in the place of its first two rows, for a change that is too long."""
    monkeypatch.setattr(take_model_step, "_PIXELS_AT_ONCE", 6)
    img_xds, sky_xds, old_residual = image_with_a_change()
    img_xds["SKY_RESIDUAL_ORTHONORMAL"] *= -1.0
    given = img_xds.copy(deep=True), sky_xds.copy(deep=True)
    with pytest.raises(
        ValueError, match=r"slice\(0, 2, None\).*\(1, 2, 4, 2, 3\), got"
    ):
        take_model_step.take_taylor_model_step(img_xds, sky_xds, lambda _: old_residual)
    xr.testing.assert_identical(img_xds, given[0])
    xr.testing.assert_identical(sky_xds, given[1])


def _with_residual_updates(measurement_set, **options):
    """An image before its first cycle, the products of the setup, and a function that makes
    the residual image and returns a copy of its planes."""
    imager = IMAGERS["cube_single_field"]
    arguments, options = field.image_arguments([measurement_set], **options)
    ps_xdt, img_xds, image_params, weighting, _ = arguments
    shared = {
        "processing_set_data_group_name": "base",
        "single_precision_image": False,
        "gridder": "direct_fourier_transform",
    }
    _, products = imager.imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        weighting,
        None,
        psf_fitting_method="casa",
        beam_models=options["beam_models"],
        **shared,
    )

    def residual_image(model_exists=True):
        imager.residual_update(
            ps_xdt,
            img_xds,
            image_params,
            model_exists,
            instrument_polarization_basis="circular",
            setup_products=products,
            **shared,
        )
        return img_xds.SKY_RESIDUAL.values[0, 0].copy()

    return img_xds, products, residual_image


@pytest.mark.parametrize("robust", [None, -2.0])
def test_a_change_of_q_alone_that_is_three_times_too_long(measurement_set, robust):
    """Of one source Q is missing, and of another one a tenth of I, which stays missing. The
    weights are natural, or far from it."""
    weighting = None
    if robust is not None:
        weighting = {"weighting": "briggs", "robust": robust}
        measurement_set = field.with_spread_weights(measurement_set)
    img_xds, products, residual_image = _with_residual_updates(
        measurement_set, weighting=weighting
    )
    residual_image(model_exists=False)
    model = np.zeros((1, 1, 4, *field.IMAGE_SIZE))
    for (i_l, i_m), flux in field.SOURCES:
        model[0, 0, :, i_l, i_m] = flux
    model *= img_xds.PRIMARY_BEAM.values
    missing_q = (0, 0, 1, *field.SOURCES[1][0])
    missing, model[missing_q] = model[missing_q], 0.0
    model[0, 0, 0, *field.SOURCES[0][0]] *= 0.9
    residual_group = img_xds.attrs["data_groups"]["residual"]
    img_xds["SKY_MODEL"] = (DIMS, model, {"type": "sky"})
    img_xds.attrs["data_groups"]["model"] = {**residual_group, "sky": "SKY_MODEL"}
    residual_image()

    previous = remember_model_step(img_xds, products["model_pixels"])
    history = {(0, 0): {"last": img_xds.CHI_SQUARED_IMAGING.item()}}
    img_xds.SKY_MODEL.values[missing_q] = 3.0 * missing
    of_the_whole_change = residual_image()
    part, slopes = take_model_step.take_model_step(
        img_xds, previous, products["model_pixels"]
    )
    of_the_part = img_xds.SKY_RESIDUAL.values[0, 0].copy()
    whole = img_xds.CHI_SQUARED_IMAGING.item(), img_xds.CHI_SQUARED.item()
    excess = chi_squared.chi_squared_excess(
        img_xds, history, part, slopes, products["normalization_xds"]
    )

    np.testing.assert_allclose(part[0, 0], [1.0, 1.0 / 3.0, 1.0, 1.0], rtol=1e-2)
    kept = part[0, 0, 1] * 3.0 * missing
    assert img_xds.SKY_MODEL.values[missing_q] == pytest.approx(kept, rel=1e-12)
    others = [0, 2, 3]
    assert np.all(part[0, 0, others] == 1.0)
    assert np.array_equal(of_the_part[others], of_the_whole_change[others])
    np.testing.assert_allclose(of_the_part[1], residual_image()[1], rtol=0, atol=1e-10)
    # The visibilities also hold the leakage of what is missing in I. The images tell only
    # the sum with the weights that they have.
    exact = img_xds.CHI_SQUARED_IMAGING.item(), img_xds.CHI_SQUARED.item()
    n_exact = 2 if robust is None else 1
    decrease = np.subtract(whole, exact)[:n_exact]
    np.testing.assert_allclose(excess.ravel()[:n_exact], decrease, rtol=0.03)


def test_a_list_of_point_sources_that_is_three_times_too_bright():
    """In Stokes I, with the pole inside of the image. The brightest source is where the
    primary beam is 0.6. In the other planes only the leakage of Stokes I changes, so they
    keep the same part, and the mixed images are right in all planes."""
    pixels = [(9.7, 43.2), (25.4, 30.3), (33.5, 12.1)]
    flux = np.array(
        [(2.0, -0.15, 0.1, -0.05), (0.5, 0.05, 0.02, 0.04), (0.3, 0.0, 0.0, 0.0)]
    )
    measurement_set = field.observe(
        center=POLE_IN_THE_IMAGE, n_time=6, sources=list(zip(pixels, flux, strict=True))
    )
    img_xds, products, residual_image = _with_residual_updates(
        measurement_set, center=POLE_IN_THE_IMAGE
    )
    residual_image(model_exists=False)
    ra_dec = np.array([field.source_ra_dec(POLE_IN_THE_IMAGE, p) for p in pixels])
    make_point_source_list(img_xds, 4)

    def set_list(factor):
        sources = PointSources(flux * [factor, 1.0, 1.0, 1.0], ra_dec)
        set_point_sources_of_channel(img_xds, (0, 0), sources)

    set_list(0.0)
    residual_image()
    previous = remember_model_step(img_xds, products["model_pixels"])
    history = {(0, 0): {"last": img_xds.CHI_SQUARED_IMAGING.item()}}
    set_list(3.0)
    residual_image()
    part, slopes = take_model_step.take_model_step(
        img_xds, previous, products["model_pixels"]
    )
    of_the_part = img_xds.SKY_RESIDUAL.values[0, 0].copy()
    of_the_whole_change = img_xds.CHI_SQUARED.item()
    _, excess = chi_squared.chi_squared_excess(
        img_xds, history, part, slopes, products["normalization_xds"]
    )

    np.testing.assert_allclose(part[0, 0, 0], 1.0 / 3.0, rtol=1e-3)
    assert np.all(part[0, 0, 1:] == part[0, 0, 0])
    assert np.all(slopes[:, 0, 0, 1:] == 0.0)
    found = point_sources_of_channel(img_xds, (0, 0))
    np.testing.assert_array_equal(found.ra_dec, ra_dec)
    np.testing.assert_allclose(
        found.flux, flux * [3.0 * part[0, 0, 0], 1.0, 1.0, 1.0], rtol=1e-12
    )
    assert not img_xds.SKY_MODEL.any()
    np.testing.assert_allclose(of_the_part, residual_image(), rtol=0, atol=1e-10)
    # The visibilities also hold the leakage of what is missing in I.
    decrease = of_the_whole_change - img_xds.CHI_SQUARED.item()
    assert excess.item() == pytest.approx(decrease, rel=0.03)
    # Nothing is missing in the list of the whole sky.
    set_list(1.0)
    assert np.abs(residual_image()).max() < 1e-9


BEAM_PIXELS = 6.0  # width (FWHM) of the point spread function below


def _beam_of_place(x, y):
    """The primary beam of :func:`_image_of_sources` at a place in pixels."""
    return 0.9 - 5e-4 * ((x - 24) ** 2 + (y - 32) ** 2)


def _on_axis(place, flux):
    """The Stokes parameters of a source with Q and U relative to the axis m of the image."""
    i, q, u, v = flux
    angle = field.angle_of_axis_m_at(POLE_IN_THE_IMAGE, place)
    linear = (q + 1j * u) * np.exp(-2j * angle)
    return np.array([i, linear.real, linear.imag, v])


def _image_of_sources(sources, at=None):
    """The four planes of sources times the primary beam, with a Gaussian as the point
    spread function, at all pixels or ``at`` a place in pixels."""
    i_l, i_m = np.indices(field.IMAGE_SIZE) if at is None else at
    planes = np.zeros((4, *np.shape(i_l)))
    for (x, y), flux in sources:
        distance = ((i_l - x) ** 2 + (i_m - y) ** 2) / BEAM_PIXELS**2
        planes += np.multiply.outer(
            _beam_of_place(x, y) * _on_axis((x, y), flux),
            np.exp(-4.0 * np.log(2.0) * distance),
        )
    return planes


def _point_sources(sources):
    places, flux = zip(*sources, strict=True)
    ra_dec = [field.source_ra_dec(POLE_IN_THE_IMAGE, place) for place in places]
    return PointSources(np.array(flux), np.array(ra_dec))


def test_the_part_of_a_change_of_the_list_that_stays():
    """The pole is inside of the image. In the first channel each plane needs another part of
    the change, and there are other sources, which the change does not hold. In the second
    channel the change is right, and in the third one it goes the wrong way. One source stays
    at its place, one moves, one is new, and one is not in the new list. A pixel changes,
    too."""
    parts = np.array([[0.5, 0.3, 0.6, 1.0], [1.0] * 4, [-0.1] * 4])
    a, b, c, d = np.array([(30.3, 32.2), (23.4, 38.3), (38.2, 47.7), (12.6, 20.1)])
    moved = b + [0.24, 0.32]
    old = [
        (a, (1.0, 0.2, 0.1, 0.0)),
        (b, (3.0, -0.2, 0.2, -0.3)),
        (d, (0.4, 0.1, -0.1, 0.1)),
    ]
    new = [
        (c, (0.6, -0.1, 0.2, 0.2)),
        (a, (2.0, 0.1, 0.4, 0.1)),
        (moved, (2.0, 0.3, -0.1, 0.1)),
    ]
    pixel, of_pixel = (7, 40), (0.2, 0.1, -0.1, 0.1)
    change = _image_of_sources([*new, (pixel, of_pixel)]) - _image_of_sources(old)
    residual = parts[..., None, None] * change
    others = [(c + [2.0, -1.0], (0.4, 0.1, 0.1, 0.0)), (d, (-0.3, 0.1, 0.1, 0.0))]
    residual[0] += _image_of_sources(others)

    def along_the_change(sources):
        """The change times the image of ``sources``, both behind the primary beam and at the
        exact places, by hand."""
        return sum(
            sign
            * _beam_of_place(*place)
            * _on_axis(place, flux)
            * _image_of_sources(sources, at=place)
            for sign, changed in ((1.0, [*new, (pixel, of_pixel)]), (-1.0, old))
            for place, flux in changed
        )

    through_others = along_the_change(others) / (
        along_the_change([*new, (pixel, of_pixel)]) - along_the_change(old)
    )
    best_parts = np.array([parts[0] + through_others, parts[1], np.zeros(4)])
    assert np.all(np.abs(through_others[:3]) > 0.02)
    assert np.all(np.abs(best_parts[0, :3] - 0.4) < 0.3)

    img_xds = field.empty_image(
        list("IQUV"), POLE_IN_THE_IMAGE, frequency=(2.9e9, 3.0e9, 3.1e9)
    )
    beam = np.broadcast_to(
        _beam_of_place(*np.indices(field.IMAGE_SIZE)), residual.shape
    )
    img_xds["PRIMARY_BEAM"] = (DIMS, beam[None].copy())
    img_xds.attrs["data_groups"] = {
        "residual": {"sky": "SKY_RESIDUAL", "primary_beam": "PRIMARY_BEAM"}
    }

    def set_model(sources, value_of_pixel):
        for channel in range(3):
            listed = _point_sources(sources)
            set_point_sources_of_channel(img_xds, (0, channel), listed)
        img_xds.SKY_MODEL.values[(0, slice(None), slice(None), *pixel)] = value_of_pixel

    def take_step(length):
        """The part of the first channel that stays, and its list."""
        img_xds["SKY_RESIDUAL"] = (
            DIMS,
            residual[None].copy(),
            {"sky_convention": "flat_noise"},
        )
        make_point_source_list(img_xds, length)
        set_model(old, 0.0)
        previous = remember_model_step(img_xds, find_model_pixels(img_xds.SKY_MODEL))
        set_model(new, _beam_of_place(*pixel) * _on_axis(pixel, of_pixel))
        img_xds.SKY_RESIDUAL.values[0] -= change
        pixels = find_model_pixels(img_xds.SKY_MODEL)
        part, _ = take_model_step.take_model_step(img_xds, previous, pixels)
        np.testing.assert_allclose(part[0], best_parts, rtol=0, atol=1e-6)
        return part[0, 0], point_sources_of_channel(img_xds, (0, 0))

    part, found = take_step(length=5)
    for channel, expected in ((1, new), (2, old)):
        kept = point_sources_of_channel(img_xds, (0, channel))
        for of_list, given in zip(kept, _point_sources(expected), strict=True):
            np.testing.assert_array_equal(of_list, given)

    # The brightest first. That which has moved is at the centre of its flux in Stokes I.
    weight = 2.0 * part[0] / (2.0 * part[0] + 3.0 * (1.0 - part[0]))
    places = [weight * moved + (1.0 - weight) * b, a, c, d]
    before = np.array(
        [_on_axis(*old[1]), _on_axis(*old[0]), [0] * 4, _on_axis(*old[2])]
    )
    after = np.array([_on_axis(*new[2]), _on_axis(*new[1]), _on_axis(*new[0]), [0] * 4])
    expected = [field.source_ra_dec(POLE_IN_THE_IMAGE, place) for place in places]
    np.testing.assert_allclose(
        exact.unit_vector(found.ra_dec), exact.unit_vector(expected), rtol=0, atol=1e-14
    )
    mixed = list(zip(places, found.flux, strict=True))
    np.testing.assert_allclose(
        [_on_axis(*source) for source in mixed],
        before + part * (after - before),
        rtol=0,
        atol=1e-10,
    )

    # The residual image is that of a source at each of the two places.
    sky = _image_of_sources(old) + residual[0]
    of_the_pixel = part[:, None, None] * _image_of_sources([(pixel, of_pixel)])
    error = img_xds.SKY_RESIDUAL.values[0, 0] - (
        sky - _image_of_sources(mixed) - of_the_pixel
    )
    in_beams = 0.4 / BEAM_PIXELS
    largest = np.abs(error).max(axis=(1, 2)) / in_beams
    assert 0.1 * in_beams < largest[0] / found.flux[0, 0] < in_beams
    assert np.all(largest[1:3] < 1.5 * 0.3)

    _, shorter = take_step(length=3)
    for of_list, given in zip(shorter, found, strict=True):
        np.testing.assert_array_equal(of_list, given[:3])


def test_small_steps_across_the_middle_between_two_pixels(monkeypatch):
    """Most of the sources lie in the middle between two pixels. So the nearest pixel of a
    source can change also with the last small steps, which are shorter than 1e-5 pixels. All
    model updates go the right way, and the cycles end at the threshold."""
    sources = [
        ((20, 40), (1.0, 0.1, 0.0, 0.0)),
        ((30.5, 22.5), (1.0, 0.0, 0.05, 0.0)),
        ((36.5, 45), (1.0, 0.0, 0.0, 0.02)),
        ((12, 12.5), (0.5, 0.0, 0.0, 0.0)),
        ((27, 49.5), (0.5, 0.0, -0.03, 0.0)),
    ]
    slopes, part_to_keep = [], take_model_step._part_to_keep

    def recorded(b_0, b_1):
        slopes.append(b_0)
        return part_to_keep(b_0, b_1)

    monkeypatch.setattr(take_model_step, "_part_to_keep", recorded)
    img_xds, timing_df, record = field.image(
        [field.observe(sources=sources)],
        deconvolver="asp",
        cycle_controls={"threshold": 1e-6},
    )
    of_intensity = slopes[::4]
    assert len(of_intensity) == timing_df.n_cycles.item()
    assert min(of_intensity) > 0.0
    assert {fields["stop_code"].imaging for fields in record.values()} == {2}
    assert field.errors(img_xds, sources)["restored"].max() < 2e-6


def test_extended_emission_that_diverges_with_whole_changes(monkeypatch):
    """A Gaussian blob of 3 arcmin in a mosaic, cleaned down to the sidelobes with one PSF
    for the whole image. With whole changes the restored image is at its best after two
    updates, and chi squared after three. The last change of the run with the rule is too
    long, too."""
    sources = mosaic.blob((38, 37))
    ms_xdt = mosaic.observe(center=MOSAIC_CENTER, n_time=18, sources=sources)
    calls, residual_update = [], IMAGERS["cube_mosaic"].residual_update

    def recorded(*args, **kwargs):
        calls.append((args, kwargs))
        return residual_update(*args, **kwargs)

    _replace_method(monkeypatch, "cube_mosaic", "residual_update", recorded)
    images = _images_of_the_cycles(monkeypatch, "cube_mosaic")

    def image(max_cycles):
        calls.clear()
        img_xds, _, record = mosaic.image(
            [ms_xdt],
            center=MOSAIC_CENTER,
            cycle_controls={
                "min_psf_fraction": 0.05,
                "max_psf_fraction": 0.05,
                "psf_region_size": None,
                "max_cycles": max_cycles,
                "refinement_fraction": None,
            },
        )
        errors = field.errors(img_xds, sources)
        return errors["restored"].max(), errors["residual"].max(), record

    restored, residual, record = image(5)
    assert len(calls) == 7
    # One value before the first model update, and one after each of the five.
    of_dirty_image, first, *later = record[0, 0, 0]["model_step"]
    assert of_dirty_image == first == 1.0 and len(later) == 4
    assert 0.4 < min(later) and max(later) < 0.75

    # The residual image and chi squared of the result are those of its sky model.
    (ps_xdt, _, *args), kwargs = calls[-1]
    img_xds = images[-1]
    found = img_xds.SKY_RESIDUAL.values.copy(), img_xds.CHI_SQUARED.values.copy()
    residual_update(ps_xdt, img_xds, *args, **kwargs)
    np.testing.assert_allclose(img_xds.SKY_RESIDUAL, found[0], rtol=0, atol=1e-10)
    np.testing.assert_allclose(img_xds.CHI_SQUARED, found[1], rtol=1e-9)

    # The estimate after a shortened change, and the sum in a run that ends there.
    _, _, record_of_2 = image(2)
    whole, kept = (record[0, 0, 0][name][2] for name in ("chi_squared", "chi_squared_kept"))  # fmt: skip
    exact = record_of_2[0, 0, 0]["chi_squared"][-1]
    assert kept == pytest.approx(exact, rel=0.03)
    assert exact < 0.8 * whole

    monkeypatch.setattr(take_model_step, "take_model_step", _whole_changes)
    restored_after_2, residual_after_2, _ = image(2)
    assert restored < 0.6 * restored_after_2 and restored < 0.06
    assert residual < 0.2 * residual_after_2
    restored_after_3, _, record = image(5)
    assert restored_after_3 > 1.2 * restored_after_2
    for fields in record.values():
        assert fields["n_model_updates_kept"] == 3
        assert fields["chi_squared"][4] > fields["chi_squared"][3]


def test_a_run_that_converges_keeps_every_bit(measurement_set, monkeypatch):
    def image():
        return field.image(
            [measurement_set], gridder="w_projection", cycle_controls={"max_cycles": 6}
        )

    img_xds, timing_df, record = image()
    assert field.errors(img_xds)["residual"].max() < 1e-3
    assert timing_df.T_model_step.item() > 0.0
    monkeypatch.setattr(take_model_step, "take_model_step", _whole_changes)
    expected, _, expected_record = image()
    assert set(img_xds.data_vars) == set(expected.data_vars)
    for name in expected.data_vars:
        assert np.array_equal(img_xds[name], expected[name], equal_nan=True), name
    for key, fields in expected_record.items():
        assert fields["model_step"] == [1.0] * len(fields["iter_done"])
        for name in ("iter_done", "peakres", "stop_code", "model_step"):
            assert record[key][name] == fields[name], name


def test_a_plane_whose_change_has_no_useful_part_stops(measurement_set, monkeypatch):
    """The second model update changes Q the wrong way. The other planes go on, each down
    to its own level."""
    models, model_update = [], IMAGERS["cube_single_field"].model_update

    def with_a_wrong_sign(img_xds, *args, **kwargs):
        if models:
            models.append(img_xds.SKY_MODEL.values[0, 0, 1].copy())
        result = model_update(img_xds, *args, **kwargs)
        q = img_xds.SKY_MODEL.values[0, 0, 1]
        if len(models) == 2:
            q[:] = 2.0 * models[1] - q
        models.append(q.copy())
        return result

    _replace_method(monkeypatch, "cube_single_field", "model_update", with_a_wrong_sign)
    images = _images_of_the_cycles(monkeypatch, "cube_single_field")
    img_xds, _, record = field.image(
        [measurement_set],
        gridder="w_projection",
        cycle_controls={
            "max_cycles": 6,
            "max_point_sources": 0,
            "polarization_threshold_fraction": 0.0,
            "refinement_fraction": None,
        },
    )
    after_first, _, after_wrong_second = models[:3]
    assert np.any(after_wrong_second != after_first)
    assert np.array_equal(images[0].SKY_MODEL.values[0, 0, 1], after_first)
    for key, fields in record.items():
        is_q = key.pol == 1
        assert fields["stop_code"].imaging == (5 if is_q else 9)
        assert fields["model_step"][:2] == [1.0, 1.0]
        assert set(fields["model_step"][2:]) == {0.0 if is_q else 1.0}
        assert np.all(np.array(fields["iter_done"][2:-1]) == 0) == is_q
    error = field.errors(img_xds)["residual"][0]
    assert error[0] < 0.1 * error[1]


def test_a_change_that_is_rejected_in_the_last_model_update(
    measurement_set, monkeypatch
):
    """V changes the wrong way there, when the other planes have stopped. The images are made
    again without this change, which does not count as a second one in a row: the run has
    ended by ``max_cycles``, and V has not diverged."""
    n_updates, model_update = [], IMAGERS["cube_single_field"].model_update

    def with_a_wrong_end(img_xds, *args, **kwargs):
        n_updates.append(1)
        before = img_xds.copy(deep=True)
        result = model_update(img_xds, *args, **kwargs)
        if len(n_updates) == 4:
            for name in ("SKY_MODEL", "POINT_SOURCE_FLUX"):
                in_v = img_xds[name].values[0, 0, 3]
                in_v[:] = 2.0 * before[name].values[0, 0, 3] - in_v
        return result

    _replace_method(monkeypatch, "cube_single_field", "model_update", with_a_wrong_end)
    _, _, record = field.image(
        [measurement_set],
        gridder="w_projection",
        cycle_controls={
            "max_cycles": 4,
            "threshold": [1e-2, 1e-2, 1e-2, 1e-7],
            "polarization_threshold_fraction": 0.0,
        },
    )
    kept = [record[0, pol, 0]["model_step"][-1] for pol in range(4)]
    assert kept == [1.0, 1.0, 1.0, 0.0]
    assert [record[0, pol, 0]["stop_code"].imaging for pol in range(4)] == [2, 2, 2, 9]


def test_the_residual_of_a_shortened_change_leaves_no_trace(
    measurement_set, monkeypatch
):
    """Each change is twice too long. The stop test then looks at a mixed residual image
    first, and at the right one if it would stop the run. Here the entropy, made by hand,
    falls in each mixed image, but it rises from one right image to the next. The highest
    level of the polarization planes falls from one right image to the next, too, but not
    from a mixed one to the right one, which is nearly the same."""
    entropies = iter([1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0])
    states, make_state = [], utils.make_cycle_control_state_from_params
    model_update, residual_imaging_dict = (
        getattr(IMAGERS["cube_single_field"], name)
        for name in ("model_update", "residual_imaging_dict")
    )

    def twice_too_long(img_xds, *args, **kwargs):
        has_model = "SKY_MODEL" in img_xds
        before = img_xds.SKY_MODEL.values.copy() if has_model else 0.0
        result = model_update(img_xds, *args, **kwargs)
        img_xds.SKY_MODEL.values[:] += img_xds.SKY_MODEL.values - before
        return result

    def with_entropy(*args, **kwargs):
        imaging_dict, entropy = residual_imaging_dict(*args, **kwargs), next(entropies)
        for fields in imaging_dict.values():
            fields["entropy"] = entropy
        return imaging_dict

    _replace_method(monkeypatch, "cube_single_field", "model_update", twice_too_long)

    def kept_state(*args, **kwargs):
        states.append(make_state(*args, **kwargs))
        return states[-1]

    _replace_method(
        monkeypatch, "cube_single_field", "residual_imaging_dict", with_entropy
    )
    monkeypatch.setattr(utils, "make_cycle_control_state_from_params", kept_state)
    _, timing_df, record = field.image(
        [measurement_set],
        gridder="w_projection",
        cycle_controls={
            "max_cycles": 3,
            "max_point_sources": 0,
            "entropy_stop": True,
            "polarization_threshold_fraction": 0.05,
        },
    )
    assert list(entropies) == []
    assert timing_df.n_cycles.item() == 3
    assert {fields["stop_code"].imaging for fields in record.values()} == {9}
    assert np.all(states[-1]["updates_since_channel_level_fell"] == 0)
