"""The gridder with a beam and its degridder, against an independent interferometer and
against the image of each pointing times the beam."""

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid import (
    aw_projection_degrid_numpy,
    aw_projection_grid_numpy,
)
from tests.unit.processing_functions.imaging.gridders.aw_projection.aw_projection_test_data import (
    image_of,
    kernel_arguments,
    lose_directions,
    make_case,
    make_table,
    random_samples,
    round_beam_case,
    table_case,
    visibilities_of,
    w_layers,
)
from tests.unit.processing_functions.imaging.gridders.gridder_pointing_images import (
    GridderPointingImages,
)
from tests.unit.processing_functions.imaging.mosaic_test_data import (
    exact_responses,
    make_image,
)

# The beam of the test antennas is not cut within this distance from the pointing.
UNCUT_RADIUS = 0.0436


def _rms(values):
    return np.sqrt(np.mean(np.abs(values) ** 2))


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


@pytest.mark.parametrize("basis", ["circular", "linear"])
def test_jones_matrices_against_the_interferometer(basis):
    """``w`` has both signs, and ``w'`` too, because the data are in three w layers."""
    case = table_case(basis)
    arguments, _ = kernel_arguments(case.mosaic.ms_xdt, case.img_xds, case.aw_term_xds)
    assert len(w_layers(arguments)) == 3
    assert max(_errors(case, case.aw_term_xds)) < 2e-3


def test_pointing_errors_against_the_interferometer():
    """1 % of wavelength / diameter, as 10 arcsec for a dish of 25 m at 3 GHz."""
    case = make_case("circular", pointing_error=2.2e-4)
    errors = _errors(case, make_table(case, mueller_selection=range(16)))
    assert max(errors) < 3e-3


def test_samples_beyond_the_edge_of_the_grid():
    """The grid ends at 270 m. The data are 20 MHz beside the image, so that the square of the
    frequency ratio in ``w'`` matters."""
    lengths = np.array([700.0, 700.0, 400.0])
    case = make_case("circular", frequency=(1.12e9,), baseline_length=lengths)
    errors = _errors(case, make_table(case, mueller_selection=range(16)))
    assert max(errors) < 1e-3


def test_a_small_tolerance():
    case = make_case("circular", (0.01, 0.0), beam_model_map=(0, 0, 0, 0))
    aw_term_xds = make_table(
        case, mueller_selection=range(16), tolerance=1e-4, n_w_layers=20
    )
    errors = _errors(case, aw_term_xds)
    assert max(errors) < 3e-4


def test_a_selection_of_elements():
    case = table_case("circular")
    elements = [0, 1, 2, 5, 10, 15]
    aw_term_xds = make_table(case, mueller_selection=elements)
    errors = _errors(case, aw_term_xds, elements)
    assert max(errors) < 2e-3


def test_without_the_w_term():
    case = table_case("linear")
    aw_term_xds = make_table(case, mueller_selection=range(16), w_term=False)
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
    """All antennas have own pointings and zeniths."""
    case = round_beam_case(basis, order, frequency)
    ms_xdt, image_frequency = case.mosaic.ms_xdt, case.img_xds.frequency.values
    radius, power_beam = case.round_beam
    arguments, n_uv = kernel_arguments(ms_xdt, case.img_xds, case.aw_term_xds)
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


@pytest.mark.parametrize(
    "dtype, tolerance", [(np.complex128, 1e-12), (np.complex64, 1e-6)]
)
def test_the_degridder_is_the_adjoint_of_the_gridder(dtype, tolerance):
    case = table_case("linear")
    ms_xdt = case.mosaic.ms_xdt
    arguments, n_uv = kernel_arguments(ms_xdt, case.img_xds, case.aw_term_xds)
    rng = np.random.default_rng(6)
    visibility = random_samples(rng, ms_xdt.VISIBILITY.shape).astype(dtype)
    weight = ms_xdt.WEIGHT_IMAGING.values.astype(visibility.real.dtype)
    for w_layer in w_layers(arguments):
        grid = np.zeros((1, 1, 4, *n_uv), dtype)
        aw_projection_grid_numpy(
            grid, np.zeros((1, 1, 4)), visibility, weight, w_layer=w_layer, **arguments
        )
        # A part of the model is the grid itself, so that the products are not small.
        model = (grid + _rms(grid) * random_samples(rng, grid.shape)).astype(dtype)
        predicted = np.zeros_like(visibility)
        aw_projection_degrid_numpy(predicted, model, w_layer=w_layer, **arguments)
        of_grids = np.vdot(grid.astype(complex), model).real
        of_visibilities = np.vdot(weight * visibility.astype(complex), predicted).real
        np.testing.assert_allclose(of_visibilities, of_grids, rtol=tolerance)


def test_samples_that_are_left_out():
    """A weight that is 0 or NaN in one correlation, a visibility or a baseline that is not
    finite, and an antenna without a direction. The gridder does not see such a sample, as if
    all its weights are 0. The degridder needs no weight and no visibility."""
    case = table_case("circular")
    arguments, n_uv = kernel_arguments(
        case.mosaic.ms_xdt, case.img_xds, case.aw_term_xds
    )
    weight = case.mosaic.ms_xdt.WEIGHT_IMAGING.values.copy()
    visibility = random_samples(np.random.default_rng(7), weight.shape)

    def grid(weight, visibility, arguments):
        outputs = [np.zeros((1, 1, 4, *n_uv), complex), np.zeros((1, 1, 4))]
        for w_layer in w_layers(arguments):
            aw_projection_grid_numpy(
                *outputs, visibility, weight, w_layer=w_layer, **arguments
            )
        return outputs

    whole = arguments.copy()
    can_predict = lose_directions(arguments)
    can_predict[0, 3] = False
    is_used = can_predict.copy()
    is_used[0, :3] = False
    expected = grid(weight * is_used[..., None, None], visibility, whole)
    assert np.any(expected[0])
    weight[0, 0, 0, 1], weight[0, 1, 0, 3], visibility[0, 2, 0, 2] = np.nan, 0.0, np.inf
    arguments["uvw"] = arguments["uvw"].copy()
    arguments["uvw"][0, 3, 1] = np.nan
    for result, right in zip(
        grid(weight, visibility, arguments), expected, strict=True
    ):
        np.testing.assert_array_equal(result, right)

    predicted = np.zeros(visibility.shape, complex)
    for w_layer in w_layers(arguments):
        aw_projection_degrid_numpy(
            predicted, np.ones((1, 1, 4, *n_uv)), w_layer=w_layer, **arguments
        )
    np.testing.assert_array_equal(np.all(predicted != 0.0, axis=(2, 3)), can_predict)
    assert np.isfinite(predicted).all()
