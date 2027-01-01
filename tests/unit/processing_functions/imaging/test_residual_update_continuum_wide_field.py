"""The whole setup and residual update of a continuum image with beam models: the sums over
the image channels against direct sums of exact residual visibilities."""

import functools

import numpy as np
import pytest
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.imaging.normalization import weight_matrix
from tests.unit.processing_functions.imaging import exact_small_continuum as continuum
from tests.unit.processing_functions.imaging import exact_small_field as field

# Two sources with a wrong flux; the third one is not there.
MODEL = tuple(
    (pixel, np.array(terms) * 0.8 + 0.01) for pixel, terms in continuum.SOURCES
)
MODEL = MODEL[:2]
AUTOCORRELATION = 7  # a baseline of the first Measurement Set


def _measurement_sets(
    basis="circular", name="frequency", sources=continuum.SOURCES, planes=(0, 1, 2, 3)
):
    """Two sets with other antennas, times and order of the correlations ``planes``. The
    second one has no data in the last image channel. A wrong sample has a flag, another one
    no weight, and one baseline of the first set is an autocorrelation."""
    correlations = [field.CORRELATIONS[basis][plane] for plane in planes]
    return [
        ms_xdt.isel(polarization=ms_xdt.polarization.isin(correlations)).copy(deep=True)
        for ms_xdt in _observed(basis, name, sources)
    ]


@functools.lru_cache
def _observed(basis, name, sources):
    first = continuum.observe(continuum.DATA_FREQUENCY, sources, basis, name, n_time=3)
    second = continuum.observe(
        continuum.DATA_FREQUENCY[1:5],
        sources,
        basis,
        name,
        n_time=2,
        beam_model_map=(1, 0, 1, 0, 1),
        order=(3, 1, 0, 2),
        seed=2,
    )
    first.FLAG.values[1, 2, 0, 3] = True
    first.WEIGHT.values[1, 4, 3] = 0.0
    antenna1, antenna2 = (first[f"baseline_antenna{i}_name"].values for i in (1, 2))
    antenna2[AUTOCORRELATION] = antenna1[AUTOCORRELATION]
    return [first, second]


def _spoil(measurement_sets):
    """The samples without a use get wrong values."""
    first = measurement_sets[0]
    first.VISIBILITY.values[1, 2, 0] = 100.0
    first.VISIBILITY.values[1, 4, 3] = np.nan
    first.VISIBILITY.values[:, AUTOCORRELATION] = 100.0
    return measurement_sets


def _direct_sums(prepared, residual_sets, basis, name, planes):
    """``b_t`` as its definition says, with the visibilities of ``residual_sets``."""
    normalization = prepared["config"]["setup_products"]["taylor_normalization_xds"]
    params = prepared["params"]
    n_terms = params["n_taylor_terms"]
    img_xds = field.empty_image(["I"])
    l, m = np.meshgrid(img_xds.l, img_xds.m, indexing="ij")  # noqa: E741
    n = np.sqrt(1.0 - l**2 - m**2)
    to_stokes = np.linalg.inv(field.TO_CORRELATIONS[basis][np.ix_(planes, planes)])
    correlations = [field.CORRELATIONS[basis][plane] for plane in planes]
    sums = np.zeros((n_terms, len(planes), *l.shape))
    for image_channel, beam in enumerate(normalization.CHANNEL_BEAM):
        image = np.zeros((len(planes), *l.shape), complex)
        total = moment = 0.0
        ps_xdt, _ = continuum.channels_of(residual_sets, params, image_channel)
        weighted, _ = prepared["channels"][image_channel]
        for ms_name, ms_xdt in ps_xdt.items():
            # The gridders have taken the autocorrelation out of the data.
            ms_xdt, with_weights = xr.align(
                *(
                    data.dataset.sel(polarization=correlations)
                    for data in (ms_xdt, weighted[ms_name])
                )
            )
            weight = with_weights.WEIGHT_IMAGING.values
            use = np.isfinite(weight) & (weight > 0) & ~ms_xdt.FLAG.values
            use &= (
                ms_xdt.baseline_antenna1_name != ms_xdt.baseline_antenna2_name
            ).values[:, None, None]
            weight = np.where(use, weight, 0.0)
            wavelength = SPEED_OF_LIGHT / ms_xdt.frequency.values
            u, v, w = np.moveaxis(ms_xdt.UVW.values[:, :, None], -1, 0) / wavelength
            total += weight.sum()
            moment += np.sum(weight * ms_xdt.frequency.values[:, None])
            samples = (weight * ms_xdt.VISIBILITY.values).reshape(-1, len(planes))
            phase = np.multiply.outer(u.ravel(), l) + np.multiply.outer(v.ravel(), m)
            phase += np.multiply.outer(w.ravel(), n - 1.0)
            image += np.einsum("ic,ilm->clm", samples, np.exp(-2j * np.pi * phase))
        # The gridder has the factor n in its image.
        stokes = np.einsum("pc,clm->plm", to_stokes, image).real * n
        beam = weight_matrix.values_at_points(beam, l.ravel(), m.ravel())
        stokes *= beam.reshape(l.shape)
        x = continuum.taylor_variable(moment / total, name)
        sums += x ** np.arange(n_terms)[:, None, None, None] * stokes
    return sums


@pytest.mark.parametrize(
    "basis, stokes, n_terms, name, single, limit",
    [
        ("circular", "IQUV", 3, "log_frequency", False, 1e-10),
        ("linear", "IQUV", 2, "frequency", True, 1e-6),
        # Of the parallel hands.
        ("circular", "IV", 2, "frequency", False, 1e-10),
    ],
)
def test_sums_are_those_of_exact_residual_visibilities(
    basis, stokes, n_terms, name, single, limit
):
    """Two or three channels of the data in each image channel."""
    planes = (0, 1, 2, 3) if stokes == "IQUV" else (0, 3)
    params = continuum.image_params(
        n_terms,
        continuum.IMAGE_FREQUENCY,
        taylor_variable=name,
        polarization_coords=list(stokes),
    )
    img_xds, prepared = continuum.prepare(
        _spoil(_measurement_sets(basis, name, planes=planes)),
        params,
        basis,
        single_precision_image=single,
    )
    difference = tuple(
        (pixel, tuple(map(tuple, np.array(terms) - dict(MODEL).get(pixel, 0.0))))
        for pixel, terms in continuum.SOURCES
    )
    for sky_xds, sources in (
        (None, continuum.SOURCES),
        (continuum.sky(img_xds, MODEL), difference),
    ):
        sums = continuum.update_residual(prepared, sky_xds)
        expected = _direct_sums(
            prepared,
            _measurement_sets(basis, name, sources, planes),
            basis,
            name,
            planes,
        )
        assert sums.polarization.values.tolist() == list(stokes)
        found = sums.TAYLOR_SKY_SUM.values[0]
        assert found.dtype == (np.float32 if single else np.float64)
        error = np.abs(found - expected).max() / np.abs(expected).max()
        assert error < limit


@pytest.mark.parametrize(
    "gridder, kernel, limit",
    [
        ("w_projection", None, 5e-6),
        # This gridder does not see the w term. The values of its function add up to 5.3.
        ("anti_alias", {"type": "prolate_spheroidal_casa"}, 4e-3),
    ],
)
def test_sums_of_two_tasks_and_of_other_gridders(gridder, kernel, limit, monkeypatch):
    """Each task adds one or two image channels, in two threads that take a few rows of the
    images at once. The products of its setup, and what follows from them, are the same too."""
    params = continuum.image_params(2, continuum.IMAGE_FREQUENCY)

    def make(**options):
        img_xds, prepared = continuum.prepare(
            _measurement_sets(), params, single_precision_image=False, **options
        )
        sums = continuum.update_residual(prepared, continuum.sky(img_xds, MODEL))
        return img_xds.merge(sums, compat="override", combine_attrs="override")

    expected = make()
    in_one_task = make(gridder=gridder, gridding_kernel_params=kernel)
    monkeypatch.setattr(weight_matrix, "_BLOCK_PIXELS", 5 * field.IMAGE_SIZE[1])
    in_two_tasks = make(
        gridder=gridder,
        gridding_kernel_params=kernel,
        n_tasks=2,
        processing_function_threads=2,
    )
    for name, image in in_one_task.data_vars.items():
        scale = np.abs(expected[name]).max().item()
        np.testing.assert_allclose(
            in_two_tasks[name], image, rtol=0, atol=1e-11 * scale, err_msg=name
        )
        np.testing.assert_allclose(
            image, expected[name], rtol=0, atol=limit * scale, err_msg=name
        )


def test_chi_squared_of_the_true_sky_is_that_of_the_noise():
    """Each valid correlation has two numbers with the variance 1 / WEIGHT."""
    ms_xdt = _measurement_sets(sources=continuum.SOURCES[:1])[0]
    img_xds, prepared = continuum.prepare(
        [ms_xdt], continuum.image_params(2, continuum.IMAGE_FREQUENCY)
    )
    sky_xds = continuum.sky(img_xds, continuum.SOURCES[:1])
    sums = continuum.update_residual(prepared, sky_xds)
    assert np.all(sums.CHI_SQUARED < 1e-18 * sums.N_VALID)
    data = [
        next(iter(ps_xdt.values())).VISIBILITY.values
        for ps_xdt, _ in prepared["channels"]
    ]
    exact = [values.copy() for values in data]
    # A sample has a flag in one correlation, another one has no weight.
    n_valid = 3 * 35 * 4 * np.array([3, 2, 2]) - [4, 4, 0]
    rng = np.random.default_rng(8)
    chi_squared, n_draws = np.zeros(3), 5
    for _ in range(n_draws):
        for (ps_xdt, _), values, truth in zip(
            prepared["channels"], data, exact, strict=True
        ):
            weight = next(iter(ps_xdt.values())).WEIGHT.values
            noise = rng.normal(size=(2, *truth.shape))
            sigma = np.where(weight > 0, weight, np.inf) ** -0.5
            values[...] = truth + (noise[0] + 1j * noise[1]) * sigma
        sums = continuum.update_residual(prepared, sky_xds)
        chi_squared += sums.CHI_SQUARED.values[0]
        np.testing.assert_array_equal(sums.N_VALID.values[0], n_valid)
    n_numbers = 2 * n_draws * n_valid.sum()
    assert abs(chi_squared.sum() / n_numbers - 1.0) < 4 * np.sqrt(2 / n_numbers)


@pytest.mark.parametrize("gridder", ["direct_fourier_transform", "aw_projection"])
def test_an_image_channel_without_data_adds_nothing(gridder):
    """All samples of the first image channel have a flag."""
    measurement_sets = _measurement_sets()
    for ms_xdt in measurement_sets:
        ms_xdt.FLAG.values[:, :, ms_xdt.frequency.values < 2.5e9] = True

    def make(image_frequency):
        params = continuum.image_params(2, image_frequency)
        # The second set has a data channel of the first image channel only.
        of_channels = [
            ms_xdt.isel(frequency=ms_xdt.frequency.values > 2.5e9)
            if len(image_frequency) == 2
            else ms_xdt
            for ms_xdt in measurement_sets
        ]
        img_xds, prepared = continuum.prepare(of_channels, params, gridder=gridder)
        return img_xds, continuum.update_residual(
            prepared, continuum.sky(img_xds, MODEL)
        )

    img_xds, sums = make(continuum.IMAGE_FREQUENCY)
    expected_xds, expected = make(continuum.IMAGE_FREQUENCY[1:])
    np.testing.assert_array_equal(sums.TAYLOR_SKY_SUM, expected.TAYLOR_SKY_SUM)
    assert sums.N_VALID.values[0, 0] == 0 and sums.CHI_SQUARED.values[0, 0] == 0
    np.testing.assert_array_equal(
        sums.CHI_SQUARED.isel(image_channel=slice(1, None)), expected.CHI_SQUARED
    )
    for name, image in expected_xds.data_vars.items():
        np.testing.assert_array_equal(img_xds[name], image, err_msg=name)


def test_a_sample_that_is_not_finite_counts_as_flagged():
    """In the setup, and in a residual update that gets the data loaded again, where each
    sample has an imaging weight."""
    params = continuum.image_params(1, continuum.IMAGE_FREQUENCY[1:2])
    without_flags = continuum.observe(continuum.GROUPS[1], n_time=2)
    without_flags.VISIBILITY.values[0, 4, 0, 2] = complex(0.0, np.nan)
    without_flags.VISIBILITY.values[1, 9, 1, 0] = np.inf
    without_flags.UVW.values[0, 7, 2] = np.nan
    without_flags.WEIGHT.values[1, 5, 0, 1] = np.inf
    with_flags = without_flags.copy(deep=True)
    for sample in ((0, 4, 0), (1, 9, 1), (0, 7), (1, 5, 0)):
        with_flags.FLAG.values[sample] = True
    found = []
    for ms_xdt in (without_flags, with_flags):
        img_xds, prepared = continuum.prepare([ms_xdt.copy(deep=True)], params)
        ((_, products),) = prepared["channels"]
        ms_xdt["WEIGHT_IMAGING"] = ms_xdt.WEIGHT.copy()
        ms_xdt.attrs["data_groups"]["base"]["weight_imaging"] = "WEIGHT_IMAGING"
        loaded_again, _ = continuum.channels_of([ms_xdt], params, 0)
        prepared["channels"] = [(loaded_again, products)]
        sums = continuum.update_residual(prepared, continuum.sky(img_xds, MODEL))
        found.append(img_xds.merge(sums, compat="override", combine_attrs="override"))
        assert all(np.isfinite(image).all() for image in found[-1].data_vars.values())
        assert found[-1].N_VALID.item() == 4 * (2 * 36 * 2 - 5)
    xr.testing.assert_equal(*found)


@pytest.mark.parametrize("single, atol", [(True, 1e-6), (False, 1e-13)])
def test_a_single_channel_has_the_same_weighted_sum_from_layers(
    monkeypatch, single, atol
):
    """Compare a streamed image with the sum of the four complex correlations."""
    from astroviper.processing_functions.imaging.gridders import measurement_sets
    from astroviper.processing_functions.imaging.utils.stokes_planes import StokesPlanes

    params = continuum.image_params(1, continuum.DATA_FREQUENCY[:1])
    weights = []
    original = StokesPlanes.correlation

    def take(self, plane, normalization=None):
        if self._weights is not None:
            weights.append(self._weights[tuple(plane)])
        return original(self, plane, normalization)

    def run():
        data = [_measurement_sets()[0].isel(frequency=slice(0, 1))]
        data[0].WEIGHT.values[:] *= np.array([1.0, 0.5, 2.0, 0.75])
        _, prepared = continuum.prepare(
            data, params, gridder="w_projection", single_precision_image=single
        )
        return continuum.update_residual(prepared).TAYLOR_SKY_SUM.values

    monkeypatch.setattr(StokesPlanes, "correlation", take)
    found = run()
    # Unequal input weights give a common imaging weight for all hands.
    assert len(weights) == 4 and weights[0] > 0
    np.testing.assert_array_equal(weights, np.full(4, weights[0]))
    monkeypatch.setattr(measurement_sets, "stokes_from_layers", lambda *args: False)
    expected = run()
    assert np.abs(expected).max() > 0
    np.testing.assert_allclose(
        found, expected, atol=atol * np.abs(expected).max(), rtol=0
    )
