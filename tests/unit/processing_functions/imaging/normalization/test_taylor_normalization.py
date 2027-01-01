"""Taylor terms with flat noise and flat sky against the full equations and the exact
interferometer."""

import numpy as np
import pytest
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT
from scipy.special import j1

from astroviper.processing_functions.imaging.normalization import weight_matrix
from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
    count_orthonormal_terms,
    count_taylor_terms,
    limit_terms_at_beam_ends,
    make_taylor_normalization,
    make_taylor_residual,
    normalization_at_restoring_beam,
    orthonormal_covariance_at,
    orthonormal_to_taylor_terms,
    point_source_width,
    principal_taylor_residual,
    taylor_factor,
    taylor_term_noise,
    taylor_to_orthonormal_terms,
    turn_taylor_residual,
)
from astroviper.processing_functions.imaging.normalization.weight_matrix import (
    make_normalization,
    make_weight_sums,
    values_at_points,
)
from tests.unit.processing_functions.imaging.normalization.test_weight_matrix import (
    CENTER,
    CORRELATIONS,
    STOKES,
    TO_CORRELATIONS,
    _axis_to_north,
    _direction,
    _image,
    _observation,
    _response,
)

BAND = np.linspace(2.05e9, 3.95e9, 6)
REFERENCE_FREQUENCY = 2.9e9


def _sums(
    frequency=BAND, basis="circular", planes=(0, 1, 2, 3), seed=5, raster_step=1e-3
):
    """Sums of weights on 6 x 5 nodes: round beams that scale with the wavelength, with a
    leakage that is the same in all channels. The largest value of the beams is at a node.
    Parallel and cross hands have other weights. ``planes`` are the correlations and the
    Stokes parameters. With the default ``raster_step`` the image goes down to 5 % of the
    beam."""
    rng = np.random.default_rng(seed)
    planes = list(planes)
    l_raster = (np.arange(6) - 2) * raster_step
    m_raster = (np.arange(5) - 1) * raster_step
    width = 1.6e-3 * 3e9 / np.array(frequency)[:, None, None]
    beam = np.exp(-(l_raster[:, None] ** 2 + m_raster**2) / (2 * width**2))
    leakage = np.eye(4) + 0.05 * rng.normal(size=(4, 4)) * (1 - np.eye(4))
    weight = rng.uniform(1, 3, (len(beam), 1)) * np.array([1.0, 1.3, 1.3, 0.8])[planes]
    n_plane, square = len(planes), np.ix_(planes, planes)
    matrix = np.einsum(
        "jc,jlm,cp,pq->jcqlm",
        weight,
        beam,
        TO_CORRELATIONS[basis][square],
        leakage[square],
    )
    noise = np.einsum("jc,cd,lm->jcdlm", weight, np.eye(n_plane), np.ones((6, 5)))
    axes, raster = ("time", "frequency", "correlation"), ("l_raster", "m_raster")
    correlations = [CORRELATIONS[basis][plane] for plane in planes]
    return xr.Dataset(
        {
            "WEIGHT_MATRIX_SUM": ((*axes, "stokes", *raster), matrix[None]),
            "NOISE_MATRIX_SUM": (
                (*axes, "correlation_in", *raster),
                noise[None].astype(complex),
            ),
            "SUM_OF_WEIGHTS": (axes, weight[None]),
            "FREQUENCY_SUM": (axes[:2], (weight.sum(axis=1) * frequency)[None]),
        },
        coords={
            "time": [0.0],
            "frequency": np.array(frequency),
            "correlation": correlations,
            "correlation_in": correlations,
            "stokes": [STOKES[plane] for plane in planes],
            "l_raster": l_raster,
            "m_raster": m_raster,
            "raster_step": raster_step,
            "n_margin_nodes": 0,
        },
        attrs={"to_correlations": TO_CORRELATIONS[basis][square]},
    )


def _normalization(
    sums, reference_frequency, n_taylor_terms, applies_beam=False, **terms
):
    """The normalization of these sums for the Taylor terms of the arguments."""
    terms = {
        "reference_frequency": reference_frequency,
        "n_taylor_terms": n_taylor_terms,
        "n_power": 0,
        "applies_beam": applies_beam,
        "taylor_variable": "frequency",
        **terms,
    }
    return make_taylor_normalization(sums.assign_attrs(taylor_terms=terms))


def _taylor_image(values, l, m, dtype=np.float64):  # noqa: E741
    """The image ``TAYLOR_SKY_SUM`` with ``values`` [n_taylor_terms, 4 | 2, n_l, n_m]."""
    values = np.array(values, dtype=dtype)[None]
    dims = ("time", "taylor_term", "polarization", "l", "m")
    stokes = STOKES if values.shape[2] == 4 else ["I", "V"]
    return xr.Dataset(
        {"TAYLOR_SKY_SUM": (dims, values)},
        coords={"time": [0.0], "polarization": stokes, "l": l, "m": m},
        attrs={"data_groups": {"residual": {"mask": "MASK"}}},
    )


def _image_of_nodes(sums, normalization, sky, dtype=np.float64):
    """The sums over the channels of the images that a gridder makes of sources with the
    Taylor terms ``sky`` [n_term, n_stokes]: at each node only its own source."""
    x = normalization.TAYLOR_VARIABLE.values
    values = np.einsum(
        "tj,jlm,pc,jcqlm,sj,sq->tplm",
        x ** np.arange(normalization.sizes["taylor_term"])[:, None],
        normalization.CHANNEL_BEAM.values[:, ::3, ::3].astype(np.float64),
        np.linalg.inv(sums.to_correlations),
        sums.WEIGHT_MATRIX_SUM.values[0],
        x ** np.arange(len(sky))[:, None],
        sky,
        optimize=True,
    ).real
    return _taylor_image(values, sums.l_raster.values, sums.m_raster.values, dtype)


def _solve(img_xds, normalization, n_threads=1):
    """``c`` and ``P S_t`` of the module docstring, [n_taylor_terms, n_stokes, n_l, n_m]."""
    make_taylor_residual(img_xds, normalization, processing_function_threads=n_threads)
    turn_taylor_residual(
        img_xds, normalization, True, processing_function_threads=n_threads
    )
    residual = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0]
    axes = img_xds.l.values, img_xds.m.values
    return residual, principal_taylor_residual(
        residual, *axes, normalization, n_threads
    )


@pytest.mark.parametrize("name", ["frequency", "log_frequency"])
@pytest.mark.parametrize(
    "n_terms, basis, planes, applies_beam",
    [
        (2, "linear", range(4), False),
        (4, "circular", range(4), False),
        (3, "circular", (0, 3), False),
        (3, "linear", range(4), True),
    ],
)
def test_solution_is_that_of_the_equations_of_all_terms(
    n_terms, basis, planes, applies_beam, name, monkeypatch
):
    """At every node, with the same regularization in the equations of all Taylor terms and
    Stokes parameters, which are made from the sums alone."""
    monkeypatch.setattr(weight_matrix, "_BLOCK_PIXELS", 10)
    sums = _sums(basis=basis, planes=planes)
    normalization = _normalization(
        sums,
        REFERENCE_FREQUENCY,
        n_terms,
        applies_beam=applies_beam,
        taylor_variable=name,
    )
    ratio = BAND / REFERENCE_FREQUENCY
    x = np.log(ratio) if name == "log_frequency" else ratio - 1.0
    np.testing.assert_allclose(normalization.TAYLOR_VARIABLE, x, atol=1e-15)
    sky = np.random.default_rng(2).normal(size=(n_terms, len(planes)))
    img_xds = _image_of_nodes(sums, normalization, sky)
    orthonormal, terms = _solve(img_xds, normalization, n_threads=2)
    primary_beam = normalization.PRIMARY_BEAM.values[0, 0, ::3, ::3]

    divide = np.linalg.inv(sums.to_correlations) / sums.SUM_OF_WEIGHTS.values[0].sum(0)
    matrix = np.einsum("pc,jcqlm->jlmpq", divide, sums.WEIGHT_MATRIX_SUM.values[0]).real
    of_channel = sums.SUM_OF_WEIGHTS.values[0, :, 0]
    beam = matrix[..., 0, 0] / (of_channel / of_channel.sum())[:, None, None]
    channel_beam = normalization.CHANNEL_BEAM.values[:, ::3, ::3].astype(np.float64)
    np.testing.assert_allclose(channel_beam, 1 if applies_beam else beam, atol=1e-7)
    matrix *= channel_beam[..., None, None]
    largest = matrix.sum(axis=0)[..., 0, 0].max()
    regularization = 1e-5 * largest * np.eye(len(planes))
    powers = x ** np.arange(2 * n_terms - 1)[:, None]
    order = np.add.outer(np.arange(n_terms), np.arange(n_terms))
    l, m = np.meshgrid(sums.l_raster, sums.m_raster, indexing="ij")  # noqa: E741
    factor, n_terms_there = taylor_factor(normalization, l.ravel(), m.ravel())
    assert set(n_terms_there) == {n_terms}
    for pixel, node in enumerate(np.ndindex(l.shape)):
        at_node = np.einsum("kj,jpq->kpq", powers, matrix[(slice(None), *node)])
        moments = at_node[:, 0, 0] / at_node[0, 0, 0]
        np.testing.assert_allclose(
            factor[pixel] @ factor[pixel].T, moments[order], atol=1e-14
        )
        right_side = np.einsum("tspq,sq->tp", at_node[order], sky)
        at_node = at_node + moments[:, None, None] * regularization
        equations = at_node[order].transpose(0, 2, 1, 3).reshape(sky.size, sky.size)
        expected = np.linalg.solve(equations, right_side.ravel()).reshape(sky.shape)
        found = terms[(..., *node)]
        np.testing.assert_allclose(found / primary_beam[node], expected, atol=1e-10)
        # At single pixels, here one Stokes parameter after the other.
        factors = np.repeat(factor[[pixel]], len(planes), axis=0)
        np.testing.assert_allclose(
            orthonormal_to_taylor_terms(factors, orthonormal[(..., *node)].T),
            found.T,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            taylor_to_orthonormal_terms(factors, found.T),
            orthonormal[(..., *node)].T,
            atol=1e-12,
        )


@pytest.mark.parametrize("basis, declination", [("circular", 1.4), ("linear", -0.35)])
def test_steps_on_the_residual_find_a_source_seen_by_exact_beams(basis, declination):
    """The antennas have beams with leakage and squint that change with the frequency, and
    their own pointing errors. Two or three channels of the data are one image channel, and
    the first one has data in its upper half only. The residual of the data is exact in
    every step. So the steps end at the source, to the last digits, and the first one is
    good to a part of it."""
    frequency = np.linspace(1.0e9, 1.5e9, 15)
    channel = np.repeat(np.arange(6), [4, 3, 2, 2, 2, 2])
    of_channel = np.array([frequency[channel == j].mean() for j in range(6)])
    observation = _observation(
        basis, declination, [0, 1, 1, 0], 2e-3, 4, tuple(frequency)
    )
    observation.ms_xdt.FLAG[:, :, :2] = True
    observation.weight_imaging[:, :, :2] = 0.0
    img_xds = _image([1.0, declination], 9, 6, 3e-3, of_channel)
    sums = make_weight_sums(
        {"a": observation.ms_xdt},
        img_xds,
        {"a": observation.response},
        "base",
        raster_frequency=frequency[-1],
        beam_frequency="image",
    )
    reference_frequency = 1.24e9
    normalization = _normalization(sums, reference_frequency, 3)
    weight = observation.weight_imaging.sum(axis=(0, 1, 3))
    mean = np.bincount(channel, weight * frequency) / np.bincount(channel, weight)
    np.testing.assert_allclose(normalization.MEAN_FREQUENCY, mean, rtol=1e-12)
    assert mean[0] > of_channel[0] + 3e7

    powers = (frequency / reference_frequency - 1.0) ** np.arange(3)[:, None]
    sky = np.array(
        [[1.0, 0.3, -0.2, 0.1], [-0.7, 0.5, 0.4, 0.2], [0.6, -0.5, 0.3, 0.1]]
    )
    from_correlations = np.linalg.inv(TO_CORRELATIONS[basis])
    # Three places are the diagonal of an image.
    l, m = img_xds.l.values[[4, 2, 0]], img_xds.m.values[[3, 4, 1]]  # noqa: E741
    seen = []
    for place in zip(l, m, strict=True):
        direction = _direction([1.0, declination], *place)
        seen.append(
            np.einsum(
                "pc,tbfc,tbfcq,qs->fps",
                from_correlations,
                observation.weight_imaging,
                _response(observation, direction),
                _axis_to_north([1.0, declination], direction),
                optimize=True,
            )
        )
    beam = values_at_points(normalization.CHANNEL_BEAM, l, m)[channel]
    x = normalization.TAYLOR_VARIABLE.values[channel]
    primary_beam = values_at_points(normalization.PRIMARY_BEAM, l, m)[0, 0]
    assert primary_beam.min() > 0.15
    model, errors = np.zeros((3, 3, 4)), []
    for _ in range(25):
        image = np.einsum("kfps,tf,kts->kfp", seen, powers, sky - model).real
        values = np.einsum("tf,fk,kfp->tpk", x ** np.arange(3)[:, None], beam, image)
        step = _taylor_image(values[..., None] * np.eye(3), l, m)
        terms = np.diagonal(_solve(step, normalization)[1], axis1=2, axis2=3)
        model += np.moveaxis(terms / primary_beam, -1, 0)
        errors.append(np.abs(model - sky)[:, 0].max())
    assert errors[0] < 0.3
    np.testing.assert_allclose(model - sky, 0.0, atol=1e-10)


def _noise_of_the_data(observation, channel, l, m, n_draw, rng):  # noqa: E741
    """The images at one place that a gridder makes of the noise of the visibilities,
    [n_draw, n_channel, 4]: each draw has its own noise."""
    weight, weight_imaging = observation.weight, observation.weight_imaging
    uvw = np.random.default_rng(6).uniform(-300.0, 300.0, weight.shape[:2] + (3,))
    path = uvw @ [l, m, np.sqrt(1.0 - l**2 - m**2) - 1.0]
    cycles = path[..., None] * observation.truth["frequency"] / 299792458.0
    of_sample = weight_imaging * np.exp(-2j * np.pi * cycles)[..., None]
    of_sample = of_sample * np.where(np.isfinite(weight), weight, 1.0) ** -0.5
    image = np.zeros((n_draw, channel.max() + 1, 4), complex)
    for data_channel, image_channel in enumerate(channel):
        noise = rng.normal(size=(2, n_draw, *weight.shape[:2], 4))
        noise = noise[0] + 1j * noise[1]
        image[:, image_channel] += np.einsum(
            "tbc,ntbc->nc", of_sample[:, :, data_channel], noise
        )
    return (image @ np.linalg.inv(observation.to_correlations).T).real


@pytest.mark.parametrize("weighting", ["natural", "random", "square of the frequency"])
def test_noise_of_the_terms(weighting):
    """Each pixel gets its own draw of the noise of the visibilities. The images are so
    small that all of their pixels see the same beam. As the calculation of the imaging
    weights makes them, they are the same for all correlations of a sample."""
    natural = weighting == "natural"
    frequency = np.linspace(1.0e9, 1.5e9, 8)
    channel = np.arange(8) // 2
    observation = _observation("circular", -0.35, [0, 1, 1], 1e-3, 4, tuple(frequency))
    ms_xdt = observation.ms_xdt
    used = observation.used.all(axis=-1, keepdims=True)
    ms_xdt.WEIGHT_IMAGING[:] = ms_xdt.WEIGHT_IMAGING.values[..., 2:3]
    if weighting != "random":
        ms_xdt.WEIGHT[:] = ms_xdt.WEIGHT.values[..., 2:3]
        square = 1.0 if natural else (frequency[:, None] / 1.2e9) ** 2
        ms_xdt.WEIGHT_IMAGING[:] = ms_xdt.WEIGHT.values * square
    weight = ms_xdt.WEIGHT_IMAGING
    ms_xdt.WEIGHT_IMAGING[:] = np.where(used, weight, 0.0)
    observation.weight = np.where(used, ms_xdt.WEIGHT, np.inf)
    observation.weight_imaging = ms_xdt.WEIGHT_IMAGING.values
    field = _image(CENTER, 9, 8, 3e-3, frequency.reshape(4, 2).mean(axis=1))
    # First a part of the image that is far from the pointing.
    for img_xds in (field.isel(l=slice(6, 9), m=slice(5, 8)), field):
        sums = make_weight_sums(
            {"a": ms_xdt}, img_xds, {"a": observation.response}, "base"
        )
        normalization = _normalization(sums, 1.2e9, 3)
        moments = normalization.TAYLOR_NOISE_MOMENTS, normalization.TAYLOR_MOMENTS
        same = np.allclose(*moments, rtol=0, atol=1e-6)
        assert same == natural
        weight = normalization.WEIGHT_AT_BEST_PLACE.item()
        of_noise = weight * normalization.SENSITIVITY.values[0, 0] ** 2
        assert (abs(of_noise - 1.0) < 2e-3) == natural
    nodes = np.meshgrid(normalization.l_raster, normalization.m_raster, indexing="ij")
    at_nodes = taylor_term_noise(normalization, *map(np.ravel, nodes))
    from astroviper.processing_functions.imaging.normalization.taylor_normalization import (
        taylor_covariance_plane,
    )

    for term, sigma in enumerate(at_nodes):
        plane = taylor_covariance_plane(
            normalization,
            normalization.l_raster.values,
            normalization.m_raster.values,
            term,
            term,
            processing_function_threads=2,
        )
        np.testing.assert_allclose(
            plane.ravel(), np.where(np.isfinite(sigma), sigma**2, np.nan), rtol=1e-8
        )
    np.testing.assert_allclose(
        normalization.SMALLEST_TERM_NOISE,
        at_nodes[:, normalization.PRIMARY_BEAM.values.ravel() >= 0.5].min(axis=1),
        rtol=1e-4,
    )
    sensitivity = normalization.SENSITIVITY.values
    x = normalization.TAYLOR_VARIABLE.values
    rng = np.random.default_rng(4)
    for l, m in [(0.0, 0.0), (-9e-3, 6e-3)]:  # noqa: E741
        place = np.array([l]), np.array([m])
        beam = values_at_points(normalization.CHANNEL_BEAM, *place)[:, 0]
        image = _noise_of_the_data(observation, channel, l, m, 9000, rng)
        values = np.einsum("tj,j,njp->tpn", x ** np.arange(3)[:, None], beam, image)
        axes = (np.arange(90) - 45) * 1e-9 + l, (np.arange(100) - 50) * 1e-9 + m
        img_xds = _taylor_image(values.reshape(3, 4, 90, 100), *axes)
        make_taylor_residual(img_xds, normalization)
        residual = img_xds.SKY_RESIDUAL.values[0].std(axis=(2, 3))
        np.testing.assert_allclose(residual[0, 0], sensitivity[0, 0], rtol=0.03)
        if l == m == 0.0:
            np.testing.assert_allclose(residual, sensitivity, rtol=0.05)
        turn_taylor_residual(img_xds, normalization, to_orthonormal=True)
        orthonormal = img_xds.SKY_RESIDUAL_ORTHONORMAL.values[0]
        inverse = np.linalg.inv(taylor_factor(normalization, *place)[0][0])
        moments = values_at_points(normalization.TAYLOR_NOISE_MOMENTS, *place)[:, 0]
        covariance = inverse @ moments[np.add.outer(range(3), range(3))] @ inverse.T
        noise = sensitivity[0, 0] * np.sqrt(np.diagonal(covariance))
        assert (noise <= normalization.LARGEST_ORTHONORMAL_NOISE * (1 + 1e-9)).all()
        np.testing.assert_allclose(orthonormal.std(axis=(2, 3))[:, 0], noise, rtol=0.05)
        if natural:
            np.testing.assert_allclose(noise, sensitivity[0, 0], rtol=1e-5)
            together = np.corrcoef(orthonormal[:, 0].reshape(3, -1))
            np.testing.assert_allclose(together, np.eye(3), atol=0.05)
        terms = principal_taylor_residual(orthonormal, *axes, normalization)
        np.testing.assert_allclose(
            terms.std(axis=(2, 3))[:, 0],
            taylor_term_noise(normalization, *place)[:, 0],
            rtol=0.05,
        )


def test_largest_noise_of_the_orthonormal_terms():
    """With natural weights, and with imaging weights that grow with the square of the
    frequency, against orthonormal polynomials at each node of the raster."""
    sums = _sums()
    normalization = _normalization(sums, REFERENCE_FREQUENCY, 3)
    image_noise = normalization.SENSITIVITY.values[0, 0]
    np.testing.assert_allclose(
        normalization.LARGEST_ORTHONORMAL_NOISE, image_noise, rtol=1e-6
    )
    # The noise of an image has the squares of the imaging weights over the weights.
    square = (BAND / REFERENCE_FREQUENCY) ** 2
    sums.NOISE_MATRIX_SUM[:] = np.einsum(
        "tj...,j->tj...", sums.NOISE_MATRIX_SUM, square
    )
    normalization = _normalization(sums, REFERENCE_FREQUENCY, 3)
    powers = normalization.TAYLOR_VARIABLE.values[:, None] ** np.arange(3)
    largest = np.zeros(3)
    for weight in normalization.TAYLOR_FIT_WEIGHT.values.reshape(len(BAND), -1).T:
        polynomials, _ = np.linalg.qr(np.sqrt(weight)[:, None] * powers)
        noise = np.sqrt(square @ polynomials**2 / (square @ weight))
        largest = np.maximum(largest, noise)
    image_noise = normalization.SENSITIVITY.values[0, 0]
    np.testing.assert_allclose(
        normalization.LARGEST_ORTHONORMAL_NOISE, largest * image_noise, rtol=1e-5
    )
    assert largest[0] == pytest.approx(1.0, abs=1e-6) and largest[1:].min() > 1.05


@pytest.mark.parametrize("n_used", [6, 4])
def test_terms_and_noise_at_a_restoring_beam(n_used):
    """The convolution of a residual changes the peak of a source and the variance of the noise
    by other factors in each channel: polynomials for six channels, any numbers for four."""
    sums = _sums()
    for variable in sums.data_vars.values():
        variable[{"frequency": slice(n_used, None)}] = 0.0
    normalization = _normalization(sums, REFERENCE_FREQUENCY, 3)
    x = normalization.TAYLOR_VARIABLE.values
    peak = 1.2 - 0.9 * x + 0.8 * x**2 - 0.5 * x**4
    variance = 1.1 - 0.7 * x + 0.3 * x**3
    if n_used < 6:
        peak, variance = np.random.default_rng(8).uniform(0.5, 1.5, (2, len(x)))
    powers = x ** np.arange(5)[:, None]
    of_channel = sums.SUM_OF_WEIGHTS.values[0, :, 0]
    of_channel = powers * of_channel / of_channel.sum()
    restored = normalization_at_restoring_beam(
        normalization, [of_channel @ peak, of_channel @ variance]
    )

    # A source at each node, and with natural weights the noise of the weights.
    axes = sums.l_raster.values, sums.m_raster.values
    nodes = [axis.ravel() for axis in np.meshgrid(*axes, indexing="ij")]
    weight = values_at_points(normalization.TAYLOR_FIT_WEIGHT, *nodes)
    sky = np.random.default_rng(9).normal(size=(3, 4))
    powers = powers[:3]
    curvature, moments, of_noise = (
        np.einsum("tj,jn,js->nts", powers, weight, of_channels)
        for of_channels in (
            peak[:, None] * powers.T,
            peak[:, None] * (powers.T @ sky),
            variance[:, None] * powers.T,
        )
    )
    factor, _ = taylor_factor(normalization, *nodes)
    shape = 3, 4, *map(len, axes)
    for from_moments, terms in (
        (True, moments),
        (False, np.linalg.solve(factor, moments)),
    ):
        residual = np.moveaxis(terms, 0, -1).reshape(shape)
        found = principal_taylor_residual(
            residual, *axes, restored, from_moments=from_moments
        )
        expected = np.broadcast_to(sky[..., None, None], shape)
        np.testing.assert_allclose(found, expected, atol=1e-10)

    inverse = np.linalg.inv(curvature)
    covariance = inverse @ of_noise @ inverse
    covariance *= normalization.SENSITIVITY.values[0, 0] ** 2
    np.testing.assert_allclose(
        taylor_term_noise(restored, *nodes).T,
        np.sqrt(np.einsum("ntt->nt", covariance)),
        rtol=1e-6,
    )
    found = orthonormal_covariance_at(
        restored,
        lambda name: values_at_points(restored[name], *nodes),
        np.moveaxis(factor, 0, -1),
    )
    expected = np.swapaxes(factor, 1, 2) @ covariance @ factor
    np.testing.assert_allclose(
        np.moveaxis(found, -1, 0), expected, atol=1e-6 * expected.max()
    )


@pytest.mark.parametrize("applies_beam", [False, True])
def test_one_channel_and_one_term_are_the_image_of_a_cube(applies_beam):
    """Also if there are more channels, but only one of them has data."""
    sums = _sums()
    one = sums.isel(frequency=[2])
    only_one = sums.where(sums.frequency == BAND[2], 0.0)
    expected = make_normalization(one, n_power=1, applies_beam=applies_beam)
    names = "FLAT_NOISE_MATRIX", "PRIMARY_BEAM", "SENSITIVITY", "WEIGHT_AT_BEST_PLACE"
    for case in (one, only_one):
        found = _normalization(case, REFERENCE_FREQUENCY, 1, applies_beam, n_power=1)
        for name in names:
            np.testing.assert_array_equal(found[name], expected[name])
        # The sums are not divided by their weights.
        values = np.ones((1, 4, 1, 1)) * float(sums.SUM_OF_WEIGHTS[0, 2, 0])
        img_xds = _taylor_image(values, np.zeros(1), np.zeros(1))
        make_taylor_residual(img_xds, found)
        factor = expected.FLAT_NOISE_MATRIX.values[0, 0, :, :, 6, 3]
        parts = np.array([1.0, 1 / 1.3, 1 / 1.3, 1 / 0.8])
        i_v = (parts[0] + parts[3]) / 2, (parts[0] - parts[3]) / 2
        divided = [i_v[0] + i_v[1], parts[1], parts[2], i_v[0] + i_v[1]]
        np.testing.assert_allclose(
            img_xds.SKY_RESIDUAL.values[0, 0, :, 0, 0], factor @ divided, rtol=1e-12
        )


def test_three_channels_have_three_terms():
    """The fourth term is left out, and does not change a bit of the other three."""
    sums = _sums(BAND[::2])
    sky = np.random.default_rng(3).normal(size=(3, 4))
    found = []
    for n_terms in (3, 4):
        normalization = _normalization(sums, REFERENCE_FREQUENCY, n_terms)
        img_xds = _image_of_nodes(sums, normalization, sky, np.float32)
        orthonormal, terms = _solve(img_xds, normalization)
        assert orthonormal.dtype == terms.dtype == np.float32
        found.append((normalization, orthonormal, terms))
    (three, *images_of_three), (four, *images_of_four) = found
    for image, expected in zip(images_of_four, images_of_three, strict=True):
        np.testing.assert_array_equal(image[:3], expected)
        assert not image[3].any()
        assert np.abs(expected[2]).min() > 0.0
    names = ["PRIMARY_BEAM", "SENSITIVITY", "SMALLEST_TERM_NOISE", "LARGEST_TERM_BEAM"]
    for name in names:
        values = four[name].values
        np.testing.assert_array_equal(values[: len(three[name])], three[name])
    assert four.SMALLEST_TERM_NOISE[3] == np.inf
    noise = taylor_term_noise(four, np.array([1e-3]), np.array([2e-3]))
    assert np.isfinite(noise[:3]).all() and noise[3] == np.inf
    primary_beam = np.ones((6, 5))
    axes = xr.Dataset(coords={"l": sums.l_raster.values, "m": sums.m_raster.values})
    assert count_taylor_terms(four, axes, primary_beam, 0.05).max() == 3


def test_a_term_is_left_out_where_its_beam_is_rounding_noise():
    """On a raster that goes far into the beams, against orthonormal polynomials at each of
    its points. Where only the lowest channels see the sky the last terms are left out, and
    the others and their noise are those of an image without them."""
    sums = _sums(raster_step=3e-3)
    normalizations = {
        n_terms: _normalization(sums, REFERENCE_FREQUENCY, n_terms)
        for n_terms in (1, 2, 3)
    }
    three = normalizations[3]
    l, m = np.meshgrid(three.l_raster, three.m_raster, indexing="ij")  # noqa: E741
    l, m = l.ravel(), m.ravel()  # noqa: E741
    powers = three.TAYLOR_VARIABLE.values[:, None] ** np.arange(3)
    weight = three.TAYLOR_FIT_WEIGHT.values.reshape(len(BAND), -1).T
    size = np.linalg.qr(np.sqrt(weight)[..., None] * powers, mode="r")
    size = np.abs(np.diagonal(size, axis1=1, axis2=2))
    beam = three.PRIMARY_BEAM.values.reshape(-1, 1) * size
    expected = np.cumprod(beam > 1e-3 * beam.max(axis=0), axis=1).sum(axis=1)

    factor, n_terms = taylor_factor(three, l, m)
    np.testing.assert_array_equal(n_terms, expected)
    assert np.bincount(n_terms)[1:].min() > 10
    axes = {"l": three.l_raster.values, "m": three.m_raster.values}
    img_xds = xr.Dataset(coords=axes)
    counted = count_orthonormal_terms(three, img_xds, processing_function_threads=3)
    np.testing.assert_array_equal(counted.ravel(), n_terms)
    noise = taylor_term_noise(three, l, m)
    for n, fewer in normalizations.items():
        there = n_terms == n
        found = factor[there]
        assert not found[:, n:].any() and not found[:, :, n:].any()
        assert np.isinf(noise[n:, there]).all()
        place = l[there], m[there]
        np.testing.assert_array_equal(found[:, :n, :n], taylor_factor(fewer, *place)[0])
        np.testing.assert_array_equal(
            noise[:n, there], taylor_term_noise(fewer, *place)
        )
    # A larger beam that changes all channels alike leaves the same terms.
    of_orders = three.CHANNEL_WEIGHT.values @ (
        three.TAYLOR_VARIABLE.values[:, None] ** np.arange(5)
    )
    restored = normalization_at_restoring_beam(three, [0.8 * of_orders, of_orders])
    np.testing.assert_allclose(
        taylor_term_noise(restored, l, m), noise / 0.8, rtol=1e-6
    )


@pytest.mark.parametrize("n_terms", [1, 3])
def test_the_width_of_a_point_source(n_terms):
    """One over the root of the mean of ``nu**2``: each channel has its weight times the
    square of the beam and of the spectrum there. A spectrum of 1 is ``c = L^T (1, 0, 0)``."""
    sums = _sums()
    normalization = _normalization(sums, REFERENCE_FREQUENCY, n_terms)
    nodes = [[0.0, 0.0], [-1e-3, 1e-3], [2e-3, -1e-3], [3e-3, 0.0]]
    l, m = np.repeat(nodes, 2, axis=0).T  # noqa: E741
    factor, _ = taylor_factor(normalization, l, m)
    terms = np.random.default_rng(3).normal(size=(len(l), n_terms))
    terms[::2] = factor[::2, 0]
    x = BAND / REFERENCE_FREQUENCY - 1.0
    spectrum = (
        orthonormal_to_taylor_terms(factor, terms) @ x ** np.arange(n_terms)[:, None]
    )
    beam = np.exp(-np.outer(l**2 + m**2, BAND**2) / (2 * (1.6e-3 * 3e9) ** 2))
    weight = sums.SUM_OF_WEIGHTS.values[0].sum(axis=1) * (beam * spectrum) ** 2
    square = weight @ BAND**2 / weight.sum(axis=1)
    width = point_source_width(normalization, l, m, terms)
    np.testing.assert_allclose(width, np.sqrt(square[0] / square), rtol=1e-6)
    assert width[0] == pytest.approx(1.0) and width[-2] > 1.2


@pytest.mark.parametrize("reference_frequency, expected", [(2.905e9, 3), (1.45e9, 2)])
def test_terms_of_a_narrow_band(reference_frequency, expected):
    """Far from the band all powers of the Taylor variable are nearly 1. In double precision
    two terms can still be told apart then, but not three."""
    sums = _sums(np.linspace(2.9e9, 2.91e9, 6))
    normalization = _normalization(sums, reference_frequency, 3)
    _, n_terms = taylor_factor(normalization, *np.zeros((2, 1)))
    assert n_terms == expected


def test_orthonormal_terms_do_not_depend_on_the_reference_frequency():
    """The sources and the noise of an image in single precision, at pixels between the
    nodes. Turned back, the image has its moments again."""
    sums = _sums()
    axes = np.linspace(-1.9e-3, 2.9e-3, 7), np.linspace(2.9e-3, -0.9e-3, 4)
    image = np.random.default_rng(1).normal(size=(len(BAND), 4, 7, 4))
    results = []
    for reference_frequency in (REFERENCE_FREQUENCY, 2.0e9):
        normalization = _normalization(sums, reference_frequency, 3)
        x = BAND / reference_frequency - 1.0
        values = np.einsum("tj,jplm->tplm", x ** np.arange(3)[:, None], image)
        img_xds = _taylor_image(values, *axes, np.float32)
        make_taylor_residual(img_xds, normalization)
        moments = img_xds.SKY_RESIDUAL.values.copy()
        memory = img_xds.SKY_RESIDUAL.values
        turn_taylor_residual(img_xds, normalization, to_orthonormal=True)
        assert list(img_xds.data_vars) == ["SKY_RESIDUAL_ORTHONORMAL"]
        assert img_xds.SKY_RESIDUAL_ORTHONORMAL.values is memory
        assert img_xds.attrs["data_groups"]["residual"] == {
            "mask": "MASK",
            "sky": "SKY_RESIDUAL_ORTHONORMAL",
        }
        results.append(memory.copy())
        turn_taylor_residual(img_xds, normalization, to_orthonormal=False)
        assert list(img_xds.data_vars) == ["SKY_RESIDUAL"]
        np.testing.assert_allclose(img_xds.SKY_RESIDUAL, moments, atol=1e-6)
        assert img_xds.attrs["data_groups"]["residual"] == {
            "mask": "MASK",
            "sky": "SKY_RESIDUAL",
        }
        # The same factors at single points as in the rows of the image.
        l, m = np.meshgrid(*axes, indexing="ij")  # noqa: E741
        factor, _ = taylor_factor(normalization, l.ravel(), m.ravel())
        orthonormal = results[-1][0].astype(np.float64)
        terms = principal_taylor_residual(orthonormal, *axes, normalization)
        np.testing.assert_allclose(
            orthonormal_to_taylor_terms(factor, orthonormal[:, 1].reshape(3, -1).T),
            terms[:, 1].reshape(3, -1).T,
            atol=1e-9,
        )
    np.testing.assert_array_equal(results[0][:, 0], moments[:, 0])
    scale = np.abs(results[0]).max()
    np.testing.assert_allclose(results[0], results[1], atol=1e-6 * scale)


def test_places_and_channels_without_data():
    """At the last nodes no channel sees the sky, and a channel has no data at all. Then a
    whole image has no data."""
    sums = _sums()
    sums.WEIGHT_MATRIX_SUM[..., -1, :] = 0.0
    with_all_channels = sums.copy(deep=True)
    for values in sums.data_vars.values():
        values[:, 3] = 0.0
    normalization = _normalization(sums, REFERENCE_FREQUENCY, 3)
    assert normalization.MEAN_FREQUENCY.values.tolist() == BAND.tolist()
    without = _normalization(
        with_all_channels.isel(frequency=[0, 1, 2, 4, 5]), REFERENCE_FREQUENCY, 3
    )
    for name in ("FLAT_NOISE_MATRIX", "PRIMARY_BEAM", "SENSITIVITY", "TAYLOR_MOMENTS"):
        np.testing.assert_allclose(normalization[name], without[name], rtol=1e-12)
    assert not normalization.TAYLOR_FIT_WEIGHT[3].any()
    np.testing.assert_allclose(
        normalization.TAYLOR_FIT_WEIGHT.sum("image_channel"), 1.0, rtol=1e-6
    )
    # What the regularization leaves of the beam there, as in an image cube.
    assert 0.0 < normalization.PRIMARY_BEAM[0, 0, -1].max() < 5e-3
    # A spline through the nodes swings below 0 beside them.
    beams_applied = _normalization(
        with_all_channels, REFERENCE_FREQUENCY, 3, applies_beam=True
    )
    assert beams_applied.TAYLOR_FIT_WEIGHT.min() >= 0.0

    empty = xr.zeros_like(sums)
    no_data = _normalization(empty, REFERENCE_FREQUENCY, 3)
    for name, case in {"a place": normalization, "all": no_data}.items():
        for variable in case.data_vars:
            if variable not in ("SENSITIVITY", "SMALLEST_TERM_NOISE"):
                assert np.isfinite(case[variable]).all(), variable
        values = np.ones((3, 4, 6, 5))
        img_xds = _taylor_image(values, sums.l_raster.values, sums.m_raster.values)
        orthonormal, terms = _solve(img_xds, case)
        assert np.isfinite(orthonormal).all() and np.isfinite(terms).all()
        n_terms = count_taylor_terms(
            case, img_xds, case.PRIMARY_BEAM.values[0, 0, ::3, ::3], 0.05
        )
        assert not n_terms[-1].any()
        if name == "all":
            assert not orthonormal.any() and not n_terms.any()
            assert np.isinf(case.SENSITIVITY).all()


def _grow(places, inside):
    """All pixels of ``inside`` that steps along the axes reach from ``places``."""
    area = places & inside
    for _ in range(area.size):
        wide = np.pad(area, 1)
        middle = wide[1:-1, 1:-1]
        along_l = wide[:-2, 1:-1] | wide[2:, 1:-1]
        along_m = wide[1:-1, :-2] | wide[1:-1, 2:]
        area = inside & (middle | along_l | along_m)
    return area


@pytest.mark.parametrize("reference_frequency", [2.9e9, 3.6e9])
def test_number_of_terms_that_are_good_enough(reference_frequency):
    """Against the noise of a fit of a polynomial to the channels at each node, in units of
    the noise of the image, with a primary beam that is cut on one side. At some nodes a
    term is good but not the one below it: with the higher reference frequency this is the
    first one. Then an area that touches no place with a small noise has no such term."""
    sums = _sums()
    normalization = _normalization(sums, reference_frequency, 3)
    x = BAND / reference_frequency - 1.0
    weight = sums.SUM_OF_WEIGHTS.values[0, :, 0]
    noise = np.zeros((3, 6, 5))
    for node in np.ndindex(6, 5):
        beam = (
            sums.WEIGHT_MATRIX_SUM.values[(0, slice(None), 0, 0, *node)].real / weight
        )
        design = np.sqrt(weight) * beam * x ** np.arange(3)[:, None]
        covariance = np.linalg.inv(design @ design.T) * (design[0] @ design[0])
        noise[(..., *node)] = np.sqrt(np.diagonal(covariance))
    l, m = np.meshgrid(sums.l_raster, sums.m_raster, indexing="ij")  # noqa: E741
    np.testing.assert_allclose(
        taylor_term_noise(normalization, l.ravel(), m.ravel()).reshape(3, 6, 5),
        noise * normalization.SENSITIVITY.values[0, 0],
        rtol=1e-6,
    )
    good = noise <= 4.0 * noise.min(axis=(1, 2), keepdims=True)
    lower = int(reference_frequency == 2.9e9)
    assert (good[lower + 1] & ~good[lower]).any()
    primary_beam = normalization.PRIMARY_BEAM.values[0, 0, ::3, ::3].copy()
    primary_beam[:, 0] = 0.0
    expected = np.zeros((6, 5), int)
    counts = primary_beam >= 0.02
    for of_term, noise_of_term in zip(good, noise, strict=True):
        counts = _grow(noise_of_term <= 1.5 * noise_of_term.min(), counts & of_term)
        expected += counts
    axes = xr.Dataset(coords={"l": sums.l_raster.values, "m": sums.m_raster.values})
    found = count_taylor_terms(normalization, axes, primary_beam, 0.02, 2)
    assert found.dtype == np.uint8
    np.testing.assert_array_equal(found, expected)


@pytest.mark.parametrize("n_poor_channels", [0, 6])
def test_no_term_counts_in_the_first_sidelobe(n_poor_channels):
    """Two pointings of dishes of 25 m, 2 to 4 GHz. Where the low channels are in their first
    null, the high ones see the sky with their first sidelobe, and the noise of all terms
    falls again: by the noise alone each pointing has a ring of three terms. The areas of
    both pointings count, although they do not touch. If the lowest channels have few data,
    the noise is smallest far away from both, and they still count."""
    frequency = np.linspace(2.06e9, 3.94e9, 16)
    pointings, arcmin = np.array([0.0, 60.0]), np.pi / 180 / 60
    l_raster, m_raster = np.arange(-20, 81) * arcmin, np.arange(-1, 2) * arcmin
    distance = np.hypot(l_raster[:, None] - pointings[:, None, None] * arcmin, m_raster)
    size = np.pi * 25 * frequency[:, None, None, None] / SPEED_OF_LIGHT * distance
    beam = np.square(2 * j1(size) / np.where(size > 0, size, np.inf)) + (size == 0)
    # At this node the beams of the helper are 1.
    sums = _sums(frequency, planes=(0, 3)).isel(l_raster=[2] * 101, m_raster=[1] * 3)
    sums = sums.assign_coords(l_raster=l_raster, m_raster=m_raster, raster_step=arcmin)
    sums.WEIGHT_MATRIX_SUM.values *= beam.sum(axis=1)[:, None, None]
    for values in sums.data_vars.values():
        values.values[:, :n_poor_channels] *= 0.01
    normalization = _normalization(sums, 3e9, 3)

    l = np.arange(-18, 78, 0.1) * arcmin  # noqa: E741
    noise = taylor_term_noise(normalization, l, 0.0 * l)
    primary_beam = values_at_points(normalization.PRIMARY_BEAM, l, 0.0 * l)[0, 0]
    distance = np.abs(l[:, None] / arcmin - pointings).min(axis=1)
    smallest = noise[:, distance < 8].min(axis=1, keepdims=True)
    good = (noise <= 4 * smallest) & (primary_beam >= 0.05)
    by_noise = np.cumprod(good, axis=0).sum(axis=0)
    axes = xr.Dataset(coords={"l": l, "m": m_raster[1:2]})
    found = count_taylor_terms(normalization, axes, primary_beam[:, None], 0.05)[:, 0]
    ring = distance > 14.5
    assert by_noise[ring].max() == (0 if n_poor_channels else 3)
    assert found[ring].max() == 0
    np.testing.assert_array_equal(found[~ring], by_noise[~ring])
    assert set(found[distance < 10]) == {3}
    is_far_away = (noise < 0.5 * smallest).any()
    assert is_far_away == bool(n_poor_channels)


@pytest.mark.parametrize(
    "n_taylor_terms, expected",
    [(1, [1, 1, 1, 1]), (2, [2, 2, 1, 0]), (3, [3, 1, 1, 0]), (4, [4, 1, 1, 0])],
)
def test_fewer_terms_are_good_at_the_ends_of_the_beams(n_taylor_terms, expected):
    lost = np.array([[5e-5, 5e-4, 2e-3, 5e-3, 2e-3]], dtype=np.float32)
    n_terms = np.array([[n_taylor_terms] * 4 + [0]], dtype=np.uint8)
    n_pixel = limit_terms_at_beam_ends(n_terms, 1.0 - lost, n_taylor_terms)
    np.testing.assert_array_equal(n_terms, [[*expected, 0]])
    assert n_pixel == np.count_nonzero(np.array(expected) < n_taylor_terms)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"n_taylor_terms": 0}, "n_taylor_terms must be at least 1, got 0"),
        ({"reference_frequency": 0.0}, "reference_frequency must be positive"),
        ({"taylor_variable": "wavelength"}, "got 'wavelength'"),
    ],
)
def test_wrong_parameters_are_refused(change, message):
    arguments = {"reference_frequency": 3e9, "n_taylor_terms": 2, **change}
    with pytest.raises(ValueError, match=message):
        _normalization(_sums(), **arguments)


def test_images_that_do_not_fit_are_refused_and_not_changed():
    sums = _sums()
    normalization = _normalization(sums, REFERENCE_FREQUENCY, 3)
    axes = sums.l_raster.values, sums.m_raster.values
    values = np.random.default_rng(1).normal(size=(3, 4, 6, 5))
    wide = axes[0], 1.01 * axes[1]
    wrong = [
        (
            _taylor_image(values[:2], *axes),
            r"must have the 3 Taylor terms .* got \(2, ",
        ),
        (
            _taylor_image(values, *axes).assign_coords(
                polarization=["I", "Q", "V", "U"]
            ),
            r"got \(3, \['I', 'Q', 'V', 'U'\]\)",
        ),
        (_taylor_image(values, *wide), "The axis m of img_xds must be inside"),
    ]
    for img_xds, message in wrong:
        before = img_xds.copy(deep=True)
        with pytest.raises(ValueError, match=message):
            make_taylor_residual(img_xds, normalization)
        xr.testing.assert_identical(img_xds, before)

    img_xds = _taylor_image(values, *axes)
    make_taylor_residual(img_xds, normalization)
    before = img_xds.copy(deep=True)
    with pytest.raises(ValueError, match="_ORTHONORMAL, got SKY_RESIDUAL."):
        turn_taylor_residual(img_xds, normalization, to_orthonormal=False)
    two_terms = _normalization(sums, REFERENCE_FREQUENCY, 2)
    with pytest.raises(ValueError, match="must have the 2 Taylor terms"):
        turn_taylor_residual(img_xds, two_terms, to_orthonormal=True)
    with pytest.raises(ValueError, match="The axis m of img_xds must be inside"):
        turn_taylor_residual(
            img_xds.assign_coords(m=wide[1]), normalization, to_orthonormal=True
        )
    xr.testing.assert_identical(img_xds, before)
    with pytest.raises(ValueError, match="The axis l of img_xds must be inside"):
        taylor_factor(normalization, np.array([1.0]), np.array([0.0]))
