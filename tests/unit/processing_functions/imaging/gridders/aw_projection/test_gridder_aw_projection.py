"""The gridders with the beams of the antennas, against sums without a uv grid.

A table of the beams has an error of 1e-3 of the rms, so this is what the images and the
visibilities have. The kernels alone are tested in ``test_aw_projection_grid.py``.
"""

import numpy as np
import pytest

from astroviper.processing_functions.antenna_beams.jones_beams import (
    packed_model_at_channels,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.gridders.aw_projection import (
    aw_projection_image,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.normalization import fourier_transform
from astroviper.processing_functions.imaging.utils.frequency_mapping import (
    get_frequency_map,
)
from tests.unit.processing_functions.imaging.gridders.aw_projection.aw_projection_test_data import (
    make_case,
    make_table,
    random_samples,
    round_beam_case,
)
from tests.unit.processing_functions.imaging.gridders.gridder_pointing_images import (
    GridderPointingImages,
)
from tests.unit.processing_functions.imaging.mosaic_test_data import exact_responses

FOUR = (0, 1, 2, 3)
# For the gridder without the w term: at the tangent point no w is above 1.5 wavelengths.
WITHOUT_W = {"baseline_length": np.array([30.0, 30.0, 0.0]), "center_lm": (0.0, 0.0)}


def _rms(values):
    return np.sqrt(np.mean(np.abs(values) ** 2))


def _grid(gridder, ms_xdt, img_xds, gcf_xds, dtype=np.complex128, **options):
    """The images of the correlations, ``[n_frequency, n_polarization, n_l, n_m]``, and the
    sums of the weights, ``[n_frequency, n_polarization]``. Two correlations have real
    images."""
    shape = tuple(img_xds.sizes[name] for name in ("time", "frequency", "polarization"))
    grid_shape, grid_dtype, *_ = gridder.grid_layout(img_xds, shape, False, 1.2, dtype)
    assert np.issubdtype(grid_dtype, np.complexfloating) == (shape[2] == 4)
    grid, normalization = np.zeros(grid_shape, grid_dtype), np.zeros(shape)
    gridder.grid(
        ms_xdt, img_xds, gcf_xds, ms_xdt.WEIGHT_IMAGING.values,
        np.zeros(ms_xdt.sizes["time"], int), get_frequency_map(img_xds, ms_xdt),
        np.arange(shape[2]), grid, normalization, "tangent_plane", 1.2, 4, **options,
    )  # fmt: skip
    return grid[0], normalization[0]


def _degrid(gridder, ms_xdt, img_xds, gcf_xds, model, polarization_map, **options):
    """The visibilities of the images ``model``, in place of the value 7."""
    ms_xdt["VISIBILITY_MODEL"] = ms_xdt.VISIBILITY.copy(
        data=np.full(ms_xdt.VISIBILITY.shape, 7.0 + 0.0j)
    )
    gridder.degrid(
        ms_xdt, img_xds, gcf_xds, model, np.zeros(ms_xdt.sizes["time"], int),
        get_frequency_map(img_xds, ms_xdt), polarization_map, "tangent_plane", "model",
        None, True, 1.2, 4, "of the sources", **options,
    )  # fmt: skip
    return ms_xdt.VISIBILITY_MODEL.values


def _against_the_reference(gridder, case):
    """The images and those of the reference, in correlations, and the largest difference
    of the sums of weights. The data are random."""
    ms_xdt = case.ps_xdt["a"]
    shape = ms_xdt.VISIBILITY.shape
    ms_xdt.VISIBILITY[:] = random_samples(np.random.default_rng(1), shape)
    radius, power_beam = case.round_beam
    gcf_xds = case.aw_term_xds.assign_coords(radius=radius).assign(
        ROUND_BEAM=(("frequency", "radius"), power_beam)
    )
    images, normalization = _grid(GRIDDERS[gridder], ms_xdt, case.img_xds, gcf_xds)
    expected, sum_of_weights = _grid(
        GridderPointingImages, ms_xdt, case.img_xds, gcf_xds
    )
    np.testing.assert_allclose(normalization, sum_of_weights, rtol=1e-13)
    return images, expected


def _stokes(case, images):
    """A visibility with w < 0 counts as its conjugate at ``-(u, v, w)``. This changes the
    images of RL and LR, but not those of the Stokes parameters."""
    of_channels = np.moveaxis(images, 1, 0)
    to_correlations = case.mosaic.to_correlations
    stokes = np.linalg.solve(to_correlations, of_channels.reshape(4, -1)).real
    return np.moveaxis(stokes.reshape(of_channels.shape), 0, 1)


@pytest.mark.parametrize(
    "gridder, basis, options",
    [
        ("aw_projection", "circular", {}),
        ("aw_projection", "linear", {}),
        ("a_projection", "circular", {"w_term": False, **WITHOUT_W}),
    ],
)
def test_the_image_is_the_sum_over_the_pointings_with_the_round_beam(
    gridder, basis, options
):
    """The data have two channels for one of the image, ``w`` of both signs and three w
    layers. The image is far from the tangent point."""
    case = round_beam_case(basis, FOUR, (1.09e9, 1.11e9), **options)
    images, expected = _against_the_reference(gridder, case)
    error = _stokes(case, images - expected)
    assert _rms(error) < 1e-3 * _rms(_stokes(case, expected))

    ms_xdt, img_xds = case.ps_xdt["a"], case.img_xds
    in_single, _ = _grid(
        GRIDDERS[gridder], ms_xdt, img_xds, case.aw_term_xds, np.complex64
    )
    np.testing.assert_allclose(in_single, images, atol=2e-6 * np.abs(images).max())


@pytest.mark.parametrize(
    "gridder, basis, order, options, of_table",
    [
        ("aw_projection", "circular", FOUR, {}, {"n_w_layers": 3}),
        ("aw_projection", "linear", (3, 1, 2, 0), {}, {"n_w_layers": 3}),
        ("aw_projection", "circular", (3, 0), {}, {"n_w_layers": 3}),
        ("a_projection", "circular", (0, 3), WITHOUT_W, {"w_term": False}),
    ],
)
def test_the_jones_matrices_are_those_of_the_antennas(
    gridder, basis, order, options, of_table, monkeypatch
):
    """The visibilities of sources in pixels, and the images of random data in these
    pixels. RR and LL alone also have parts of Q and U, so their model has four planes."""
    case = make_case(basis, order=order, **options)
    gcf_xds = make_table(case, mueller_selection=range(16), **of_table)
    ms_xdt, img_xds = case.ps_xdt["a"], case.img_xds
    pixels = ([60, 72, 90, 75, 50], [60, 78, 90, 60, 85])
    lm = np.stack([img_xds.l.values[pixels[0]], img_xds.m.values[pixels[1]]], axis=-1)
    responses = exact_responses(case.mosaic, case.tangent_point, lm)

    rng = np.random.default_rng(2)
    flux = rng.normal(size=responses.shape[-2:])
    planes = list(order if len(order) == 4 else FOUR)
    model = np.zeros((1, 1, 4, img_xds.sizes["l"], img_xds.sizes["m"]), complex)
    model[0, 0][:, *pixels] = case.mosaic.to_correlations[planes] @ flux
    visibility = random_samples(rng, ms_xdt.VISIBILITY.shape)
    ms_xdt.VISIBILITY[:] = visibility

    def degrid_and_grid(**options):
        arguments = (GRIDDERS[gridder], ms_xdt, img_xds, gcf_xds)
        in_planes = np.array([planes.index(correlation) for correlation in order])
        images, normalization = _grid(*arguments, **options)
        predicted = _degrid(*arguments, model, in_planes, **options)
        return predicted, images[0], normalization[0]

    predicted, images, normalization = degrid_and_grid()
    expected = np.einsum("tbfcqs,qs->tbfc", responses, flux)
    assert _rms(predicted - expected) < 1.5e-3 * _rms(expected)
    weight = ms_xdt.WEIGHT_IMAGING.values
    expected = np.einsum("tbfcqs,tbfc->qs", responses.conj(), weight * visibility).real
    to_correlations = case.mosaic.to_correlations[list(order)]
    found = (to_correlations.conj().T @ images[:, *pixels]).real
    known = list(FOUR if len(order) == 4 else (0, 3))
    assert _rms((found - expected)[known]) < 1.5e-3 * _rms(expected[known])
    np.testing.assert_allclose(normalization, weight.sum(axis=(0, 1, 2)))

    # With less memory each call of a kernel has one uv plane. This FFT is not in place.
    monkeypatch.setattr(aw_projection_image, "_UV_PLANES_BYTES", 1)
    transform = fourier_transform.fft_lm_to_uv
    monkeypatch.setattr(
        fourier_transform, "fft_lm_to_uv", lambda *a, **b: transform(*a, **b).copy()
    )
    one_by_one = degrid_and_grid(kernels="ref")
    for found, together in zip(
        one_by_one, (predicted, images, normalization), strict=True
    ):
        np.testing.assert_allclose(found, together, rtol=0, atol=1e-10)


def test_each_channel_of_the_data_takes_the_nearest_table():
    """The tables for a channel of the image have two frequencies, those of the data. Each
    channel of the data gives the same as with its table alone."""
    frequency = (1.09e9, 1.11e9)
    case = make_case("circular", frequency=frequency)
    ms_xdt, rng = case.ps_xdt["a"], np.random.default_rng(6)
    ms_xdt.VISIBILITY[:] = random_samples(rng, ms_xdt.VISIBILITY.shape)
    model = random_samples(rng, (1, 1, 4, 144, 156))
    weight = ms_xdt.WEIGHT_IMAGING.values.copy()

    def predict_and_image(channels):
        ms_xdt.WEIGHT_IMAGING[:] = 0.0
        ms_xdt.WEIGHT_IMAGING[:, :, channels] = weight[:, :, channels]
        gcf_xds = make_table(
            case,
            mueller_selection=range(16),
            n_w_layers=2,
            table_frequency=np.array(frequency)[channels],
        )
        arguments = (GRIDDERS["aw_projection"], ms_xdt, case.img_xds, gcf_xds)
        predicted = _degrid(*arguments, model, np.arange(4))[:, :, channels]
        return predicted, *_grid(*arguments)

    both, first, second = (predict_and_image(i) for i in ([0, 1], [0], [1]))
    predicted = np.concatenate([first[0], second[0]], axis=2)
    np.testing.assert_allclose(both[0], predicted, atol=1e-10 * _rms(predicted))
    image = first[1] + second[1]
    np.testing.assert_allclose(both[1], image, atol=1e-10 * _rms(image))
    np.testing.assert_allclose(both[2], first[2] + second[2])


def test_a_pointing_counts_in_the_channels_in_which_its_beam_reaches_the_image():
    """The beam of the second pointing ends beside the image at the highest frequency. The uv
    grid is not wide enough for it there: a copy would be in the middle of the image. One
    channel of the image has no data, and another one has the first and the last channel."""
    case = round_beam_case(
        "circular",
        FOUR,
        frequency=(1.0e9, 1.5e9, 1.01e9),
        image_frequency=(1.0e9, 1.25e9, 1.5e9),
        offsets=[(0.006, -0.007), (0.0605, -0.007)],
    )
    edge = 0.0605 - (case.img_xds.l.values[0] - 0.2)
    assert case.aw_term_xds.BEAM_RADIUS[2] < edge < case.aw_term_xds.BEAM_RADIUS[0]
    images, expected = _against_the_reference("aw_projection", case)
    error, expected = _stokes(case, images - expected), _stokes(case, expected)
    for channel in (0, 2):
        assert _rms(error[channel]) < 1e-3 * _rms(expected[channel]), channel
    assert not images[1].any()
    # At this edge of the image only the second pointing has a beam.
    assert expected[0, 0, 0].any() and not expected[2, 0, 0].any()


def test_an_antenna_without_a_direction_has_no_visibilities():
    case = round_beam_case("circular", FOUR, (1.09e9, 1.11e9))
    ms_xdt, img_xds = case.ps_xdt["a"], case.img_xds
    shape = ms_xdt.VISIBILITY.shape
    ms_xdt.VISIBILITY[:] = random_samples(np.random.default_rng(3), shape)
    model = random_samples(np.random.default_rng(4), (1, 1, 4, 144, 156))
    arguments = (GRIDDERS["aw_projection"], ms_xdt, img_xds, case.aw_term_xds)
    has_antenna = np.any([a == 3 for a in baseline_antennas(ms_xdt)], axis=0)

    predicted = _degrid(*arguments, model, np.arange(4)).copy()
    predicted[1, has_antenna] = 7.0
    ms_xdt.WEIGHT_IMAGING[1, has_antenna] = np.nan
    expected = _grid(*arguments)
    ms_xdt.WEIGHT_IMAGING[1, has_antenna] = 1.0
    ms_xdt["tangent_plane_geometry_xds"].POINTING_LM[1, 3] = np.nan
    for found, wanted in zip(_grid(*arguments), expected, strict=True):
        np.testing.assert_array_equal(found, wanted)
    np.testing.assert_array_equal(_degrid(*arguments, model, np.arange(4)), predicted)


@pytest.mark.parametrize("mueller_selection", [None, range(16), (0, 5, 10, 15)])
def test_the_memory_is_known_before_the_data(mueller_selection, monkeypatch):
    """That of the uv planes from the pointings. The table is for any ``w``, so it may have a
    few times the size of this one. Two correlations have one plane each."""
    order = FOUR if mueller_selection is None else (0, 3)
    if mueller_selection is None:
        case = round_beam_case("circular", order, (1.09e9, 1.11e9))
        gcf_xds, n_element = case.aw_term_xds, 0
    else:
        case = make_case("circular", order=order)
        gcf_xds = make_table(case, mueller_selection=mueller_selection)
        n_element = len(mueller_selection)
    ms_xdt, img_xds = case.ps_xdt["a"], case.img_xds
    allocated = []
    allocate = aw_projection_image._allocate_uv_planes

    def record(*args):
        planes = allocate(*args)
        allocated.append(planes.nbytes)
        return planes

    monkeypatch.setattr(aw_projection_image, "_allocate_uv_planes", record)
    _grid(GRIDDERS["aw_projection"], ms_xdt, img_xds, gcf_xds, np.complex64)
    uv_planes, table = aw_projection_image.aw_projection_bytes(
        img_xds,
        ms_xdt["tangent_plane_geometry_xds"].POINTING_LM.values,
        [
            packed_model_at_channels(model, [0])
            for model in case.mosaic.response["beam_models"]
        ],
        len(order),
        np.complex64,
        n_element,
    )
    assert max(allocated) <= uv_planes <= 1.1 * max(allocated)
    if mueller_selection is None:
        assert table == 0 and gcf_xds.A_TERM.nbytes < 1e6
    else:
        assert gcf_xds.A_TERM.nbytes <= table <= 5 * gcf_xds.A_TERM.nbytes


@pytest.mark.parametrize("gridder", ["aw_projection", "a_projection"])
def test_a_point_spread_function_has_the_tangent_point_in_its_centre(gridder):
    """An image of the sky can be anywhere, as in all other tests."""
    case = round_beam_case("circular", FOUR, (1.09e9, 1.11e9))
    ms_xdt, img_xds = case.ps_xdt["a"], case.img_xds
    shape = (1, 1, 4)
    grid, normalization = np.zeros((*shape, 180, 192), complex), np.zeros(shape)
    with pytest.raises(
        ValueError, match="l = 0 at the pixel 72, its centre, got 0.204"
    ):
        GRIDDERS[gridder].grid_uv_sampling(
            ms_xdt, img_xds, GRIDDERS[gridder].make_gcf_xds(None, 1.2),
            ms_xdt.WEIGHT_IMAGING.values, np.zeros(ms_xdt.sizes["time"], int),
            get_frequency_map(img_xds, ms_xdt), np.arange(4), grid, normalization,
            "tangent_plane", 1.2, 1,
        )  # fmt: skip
    assert not grid.any() and not normalization.any()


def test_missing_products_and_a_model_with_other_planes_are_refused():
    case = round_beam_case("circular", FOUR, (1.09e9, 1.11e9))
    ms_xdt, gridder = case.ps_xdt["a"], GRIDDERS["aw_projection"]
    variables = list(ms_xdt.data_vars)
    model = np.zeros((1, 1, 5, 144, 156), complex)
    with pytest.raises(ValueError, match="It has 5 planes"):
        _degrid(gridder, ms_xdt, case.img_xds, case.aw_term_xds, model, np.arange(4))
    with pytest.raises(KeyError, match="needs gcf_xds.A_TERM, from make_wide_field"):
        _grid(gridder, ms_xdt, case.img_xds, gridder.make_gcf_xds(None, 1.2))
    del ms_xdt["tangent_plane_geometry_xds"]
    with pytest.raises(KeyError, match="needs tangent_plane_geometry_xds, from make"):
        _grid(gridder, ms_xdt, case.img_xds, case.aw_term_xds)
    assert set(ms_xdt.data_vars) == {*variables, "VISIBILITY_MODEL"}
