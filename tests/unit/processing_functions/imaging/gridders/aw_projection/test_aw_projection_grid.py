"""The gridder with a beam and its degridder, against an independent interferometer and
against the image of each pointing times the beam."""

from functools import cache
from types import SimpleNamespace

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.antenna_beams.jones_beams import pack_beam_models
from astroviper.processing_functions.antenna_beams.round_beam import make_round_beam
from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid import (
    aw_projection_degrid_numpy,
    aw_projection_grid_numpy,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
    make_aw_term,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
    add_tangent_plane_geometry,
)
from tests.unit.processing_functions.imaging.gridders.aw_projection.aw_projection_test_data import (
    image_of,
    kernel_arguments,
    visibilities_of,
    w_layers,
)
from tests.unit.processing_functions.imaging.gridders.gridder_pointing_images import (
    GridderPointingImages,
)
from tests.unit.processing_functions.imaging.mosaic_test_data import (
    CORRELATIONS,
    exact_responses,
    make_image,
    make_mosaic,
)
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

IMAGE_FREQUENCY = 1.1e9
# The beam of the test antennas is not cut within this distance from the pointing.
UNCUT_RADIUS = 0.0436


def _rms(values):
    return np.sqrt(np.mean(np.abs(values) ** 2))


def _make_case(
    basis,
    center_lm=(0.12, -0.09),
    frequency=(IMAGE_FREQUENCY + 5e6,),
    order=(0, 1, 2, 3),
    **options,
):
    """Three phase centres half a beam apart, at two hour angles each, and an image around
    them with its middle at ``center_lm``. The data are 5 MHz beside the image. The antennas
    have two models with squint and leakage, own receptor angles, and one zenith."""
    tangent_point = np.array([0.4, {"circular": 1.1, "linear": -0.35}[basis]])
    center_lm = np.array(center_lm)
    options = {
        "models": [aperture_model(1), aperture_model(2)],
        "pointing_error": 0.0,
        "zenith_step": 0.0,
        "baseline_length": np.array([90.0, 90.0, 400.0]),
        **options,
    }
    mosaic = make_mosaic(
        basis,
        tangent_point,
        center_lm + [(0.012, 0.004), (-0.011, 0.013), (0.0, -0.012)],
        n_time=2,
        frequency=frequency,
        order=order,
        **options,
    )
    img_xds = make_image(
        tangent_point, 144, 156, 5e-4, (IMAGE_FREQUENCY,),
        [CORRELATIONS[basis][i] for i in order], center_lm + [0.004, -0.007],
    )  # fmt: skip
    ps_xdt = {"a": mosaic.ms_xdt}
    add_tangent_plane_data_group(ps_xdt, img_xds)
    add_tangent_plane_geometry(ps_xdt, img_xds, {"a": mosaic.response})
    return SimpleNamespace(
        mosaic=mosaic, img_xds=img_xds, ps_xdt=ps_xdt, tangent_point=tangent_point
    )


def _make_table(case, **options):
    return make_aw_term(
        case.ps_xdt,
        case.img_xds,
        {"a": case.mosaic.response},
        "tangent_plane",
        **options,
    )


def _errors(case, aw_term_xds, elements=range(16), w_term=True):
    """The errors of the gridder, for random visibilities, and of the degridder, for sources
    with random fluxes in pixels of the image: rms divided by the rms of the result. The
    antennas have only the ``elements`` of their Mueller matrix."""
    rng = np.random.default_rng(4)
    radius = (UNCUT_RADIUS - 0.018) * np.sqrt(rng.uniform(size=9))
    angle = rng.uniform(0.0, 2.0 * np.pi, 9)
    lm = np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=-1)
    mosaic = case.mosaic
    arguments, n_uv = kernel_arguments(mosaic.ms_xdt, case.img_xds, aw_term_xds, w_term)
    lm += arguments["pointing_lm"].mean(axis=(0, 1)) - arguments["image_center_lm"]
    pixel = -1.0 / (n_uv * arguments["cell_uv"])
    lm = np.round(lm / pixel) * pixel + arguments["image_center_lm"]
    responses = exact_responses(mosaic, case.tangent_point, lm, elements)
    if not w_term:
        # The table does not have the part of the w term that depends on theta.
        n_pointing = np.sqrt(1.0 - np.sum(arguments["pointing_lm"][:, 0] ** 2, axis=-1))
        n = np.sqrt(1.0 - np.sum(lm**2, axis=-1))
        cos_theta = arguments["pointing_lm"][:, 0] @ lm.T + np.outer(n_pointing, n)
        n_center = np.sqrt(1.0 - np.sum(arguments["phase_center_lm"] ** 2, axis=-1))
        w = arguments["uvw"][..., 2] * (n_center / n_pointing)[:, None]
        turns = w[..., None] * (cos_theta - 1.0)[:, None]
        turns = turns[:, :, None] * arguments["frequency"][:, None] / 299792458.0
        responses *= np.exp(-2j * np.pi * turns)[:, :, :, None, None]
    to_planes = mosaic.to_correlations[arguments["plane_correlation_index"]]

    flux = rng.normal(size=responses.shape[-2:])
    expected = np.einsum("tbfcqs,qs->tbfc", responses, flux)
    predicted = visibilities_of(
        aw_projection_degrid_numpy, to_planes @ flux, arguments, n_uv, lm
    )
    of_degridder = _rms(predicted - expected) / _rms(expected)

    # The exact gridder is the adjoint of the exact prediction.
    visibility = rng.normal(size=(*expected.shape, 2)) @ [1.0, 1.0j]
    weight = mosaic.ms_xdt.WEIGHT_IMAGING.values
    expected = np.einsum("tbfcqs,tbfc->qs", responses.conj(), weight * visibility).real
    image, normalization = image_of(
        aw_projection_grid_numpy, visibility, weight, arguments, n_uv, lm
    )
    image = (to_planes.conj().T @ image).real
    np.testing.assert_allclose(normalization, weight.sum(axis=(0, 1, 2))[::-1])
    return _rms(image - expected) / _rms(expected), of_degridder


@cache
def _table_case(basis):
    """A case with the table of all 16 elements, for a tolerance of 1e-3."""
    case = _make_case(basis)
    case.aw_term_xds = _make_table(case, mueller_selection=range(16), n_w_layers=3)
    return case


@pytest.mark.parametrize("basis", ["circular", "linear"])
def test_jones_matrices_against_the_interferometer(basis):
    """``w`` has both signs, and ``w'`` too, because the data are in three w layers."""
    case = _table_case(basis)
    arguments, _ = kernel_arguments(case.mosaic.ms_xdt, case.img_xds, case.aw_term_xds)
    assert len(w_layers(arguments)) == 3
    assert max(_errors(case, case.aw_term_xds)) < 2e-3


def test_pointing_errors_against_the_interferometer():
    """1 % of wavelength / diameter, as 10 arcsec for a dish of 25 m at 3 GHz."""
    case = _make_case("circular", pointing_error=2.2e-4)
    errors = _errors(case, _make_table(case, mueller_selection=range(16)))
    assert max(errors) < 3e-3


def test_a_small_tolerance():
    case = _make_case("circular", (0.01, 0.0), beam_model_map=(0, 0, 0, 0))
    aw_term_xds = _make_table(
        case, mueller_selection=range(16), tolerance=1e-4, n_w_layers=20
    )
    errors = _errors(case, aw_term_xds)
    assert max(errors) < 3e-4


def test_a_selection_of_elements():
    case = _table_case("circular")
    elements = [0, 1, 2, 5, 10, 15]
    aw_term_xds = _make_table(case, mueller_selection=elements)
    errors = _errors(case, aw_term_xds, elements)
    assert max(errors) < 2e-3


def test_without_the_w_term():
    case = _table_case("linear")
    aw_term_xds = _make_table(case, mueller_selection=range(16), w_term=False)
    errors = _errors(case, aw_term_xds, w_term=False)
    assert max(errors) < 2e-3


@pytest.mark.parametrize(
    "basis, order, frequency",
    [
        ("circular", (0, 1, 2, 3), (1.1e9,)),
        ("linear", (3, 1, 2, 0), (1.09e9, 1.11e9)),
        ("linear", (0, 3), (1.1e9,)),
    ],
)
def test_the_round_beam_against_the_image_of_each_pointing(basis, order, frequency):
    """One antenna type needs its elevation. All antennas have own pointings and zeniths."""
    models = [aperture_model(1), aperture_model(2, elevation=(0.5, 0.9, 1.3))]
    case = _make_case(
        basis, (0.2, -0.15), frequency, order,
        models=models, pointing_error=3e-4, zenith_step=0.02,
    )  # fmt: skip
    ms_xdt, image_frequency = case.mosaic.ms_xdt, case.img_xds.frequency.values
    packed = pack_beam_models(
        [as_dataset(model, CORRELATIONS[basis]) for model in models], image_frequency
    )
    radius, power_beam = make_round_beam(packed, [0, 1, 1, 0], image_frequency, 0.9)
    arguments, n_uv = kernel_arguments(
        ms_xdt,
        case.img_xds,
        _make_table(case, round_beam=(radius, power_beam), n_w_layers=3),
    )
    rng = np.random.default_rng(5)
    visibility = rng.normal(size=(*ms_xdt.VISIBILITY.shape, 2)) @ [1.0, 1.0j]
    ms_xdt.VISIBILITY[:] = visibility
    weight = ms_xdt.WEIGHT_IMAGING.values

    # The same region with fewer pixels.
    pixels = make_image(
        case.tangent_point, 24, 26, 3e-3, image_frequency, ms_xdt.polarization.values,
        arguments["image_center_lm"],
    )  # fmt: skip
    gcf_xds = xr.Dataset(
        {"ROUND_BEAM": (("frequency", "radius"), power_beam)}, coords={"radius": radius}
    )
    n_plane = len(order)
    expected = np.zeros((1, 1, n_plane, 24, 26), complex)
    expected_normalization = np.zeros((1, 1, n_plane))
    GridderPointingImages.grid(
        ms_xdt, pixels, gcf_xds, weight, arguments["time_map"], arguments["frequency_map"],
        np.arange(n_plane)[::-1], expected, expected_normalization, "tangent_plane", None, 1,
    )  # fmt: skip
    lm = np.stack(np.meshgrid(pixels.l, pixels.m, indexing="ij"), axis=-1)
    image, normalization = image_of(
        aw_projection_grid_numpy, visibility, weight, arguments, n_uv, lm.reshape(-1, 2)
    )
    np.testing.assert_allclose(normalization, expected_normalization[0, 0])
    # The images are the same for a real sky, in Stokes parameters.
    to_planes = case.mosaic.to_correlations[arguments["plane_correlation_index"]]
    if n_plane == 2:
        to_planes = to_planes[:, :2]
    expected = np.linalg.solve(to_planes, expected[0, 0].reshape(n_plane, -1)).real
    image = np.linalg.solve(to_planes, image).real
    assert _rms(image - expected) < 1e-3 * _rms(expected)


def _random(rng, shape):
    return rng.normal(size=(*shape, 2)) @ [1.0, 1.0j]


@pytest.mark.parametrize(
    "dtype, tolerance", [(np.complex128, 1e-12), (np.complex64, 1e-6)]
)
def test_the_degridder_is_the_adjoint_of_the_gridder(dtype, tolerance):
    case = _table_case("linear")
    ms_xdt = case.mosaic.ms_xdt
    arguments, n_uv = kernel_arguments(ms_xdt, case.img_xds, case.aw_term_xds)
    rng = np.random.default_rng(6)
    visibility = _random(rng, ms_xdt.VISIBILITY.shape).astype(dtype)
    weight = ms_xdt.WEIGHT_IMAGING.values.astype(visibility.real.dtype)
    for w_layer in w_layers(arguments):
        grid = np.zeros((1, 1, 4, *n_uv), dtype)
        aw_projection_grid_numpy(
            grid, np.zeros((1, 1, 4)), visibility, weight, w_layer=w_layer, **arguments
        )
        # A part of the model is the grid itself, so that the products are not small.
        model = (grid + _rms(grid) * _random(rng, grid.shape)).astype(dtype)
        predicted = np.zeros_like(visibility)
        aw_projection_degrid_numpy(predicted, model, w_layer=w_layer, **arguments)
        of_grids = np.vdot(grid.astype(complex), model).real
        of_visibilities = np.vdot(weight * visibility.astype(complex), predicted).real
        np.testing.assert_allclose(of_visibilities, of_grids, rtol=tolerance)


def _part_of(arguments, times, baselines):
    """The arguments of the kernels for some of the times and of the baselines."""
    of_time = "uvw time_map phase_center_lm pointing_lm antenna_axes receptor_angle corrected_angle"
    part = arguments | {name: arguments[name][times] for name in of_time.split()}
    part["uvw"] = part["uvw"][:, baselines]
    for name in ("antenna1", "antenna2"):
        part[name] = arguments[name][baselines]
    return part


def test_samples_that_are_left_out():
    """The first four samples of the first time are not usable: a weight that is NaN or 0 in
    one correlation, a visibility or a baseline that is NaN. The kernel of the fifth one
    reaches beyond the grid. The degridder needs no weight and no visibility."""
    case = _table_case("circular")
    ms_xdt = case.mosaic.ms_xdt
    arguments, n_uv = kernel_arguments(ms_xdt, case.img_xds, case.aw_term_xds)
    arguments["w_layer"] = w_layers(arguments)[0]
    # Only in this test all samples are in one layer.
    arguments["uvw"] = arguments["uvw"] * [1.0, 1.0, 0.1]
    weight = ms_xdt.WEIGHT_IMAGING.values.copy()
    visibility = _random(np.random.default_rng(7), weight.shape)
    weight[0, 0, 0, 1], weight[0, 1, 0, 3], visibility[0, 2, 0, 2] = np.nan, 0.0, np.inf
    arguments["uvw"][0, 3, 1] = np.nan
    edge = np.abs(arguments["cell_uv"][0]) * n_uv[0] / 2
    arguments["uvw"][0, 4, 0] = edge * 299792458.0 / arguments["frequency"][0]

    def grid(times, baselines):
        result = np.zeros((1, 1, 4, *n_uv), complex), np.zeros((1, 1, 4))
        aw_projection_grid_numpy(
            *result,
            visibility[times][:, baselines],
            weight[times][:, baselines],
            **_part_of(arguments, times, baselines),
        )
        return result

    everything = slice(None)
    whole = grid(everything, everything)
    rest = [grid([0], slice(4, None)), grid(slice(1, None), everything)]
    for result, *parts in zip(whole, *rest, strict=True):
        assert np.any(result)
        np.testing.assert_allclose(result, sum(parts), rtol=1e-12)

    model = _random(np.random.default_rng(8), whole[0].shape)
    predicted = np.ones(visibility.shape, complex)
    aw_projection_degrid_numpy(predicted, model, **arguments)
    changed = np.any(predicted != 1.0, axis=-1)[..., 0]
    assert not changed[0, 3]
    assert np.count_nonzero(~changed) == 1
