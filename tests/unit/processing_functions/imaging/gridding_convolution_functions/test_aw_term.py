"""The table of the beams and the w term. That the gridder turns, exchanges and scales the
beams right is tested in ``gridders/aw_projection/test_aw_projection_grid.py``."""

import numpy as np
import pytest
import xarray as xr
from scipy.constants import speed_of_light
from scipy.special import j1

from astroviper.processing_functions.antenna_beams.beam_models import (
    airy_disk_model,
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.jones_beams import (
    pack_beam_models,
    sample_jones,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions import (
    aw_term,
)
from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
    beam_models_of_table,
    groups_of_tables,
    make_aw_term,
    radius_for_predictions,
    radius_of_beam_products,
    tables_beside,
)
from astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry import (
    add_tangent_plane_data_group,
    add_tangent_plane_geometry,
)
from astroviper.processing_functions.imaging.utils.fft_sizing import beam_grid_size
from tests.unit.processing_functions.imaging.mosaic_test_data import (
    CORRELATIONS,
    make_image,
    make_mosaic,
)
from tests.unit.processing_functions.simulation.synthetic_beam_models import (
    aperture_model,
    as_dataset,
)

ALL_ELEMENTS = {"mueller_selection": range(16)}


def _observation(
    basis="circular", image_frequency=(1.1e9,), beam_models=None, pixel=1e-3, **options
):
    """The first four arguments of ``make_aw_term``. ``beam_models`` are packed models in
    place of those of the mosaic."""
    tangent_point = np.array([0.4, 0.9])
    options = {"models": [aperture_model(1), aperture_model(2)], **options}
    mosaic = make_mosaic(
        basis, tangent_point, [(0.01, 0.0), (-0.01, 0.005)], n_time=1, **options
    )
    if beam_models is not None:
        mosaic.response["beam_models"] = beam_models
    ps_xdt, responses = {"a": mosaic.ms_xdt}, {"a": mosaic.response}
    img_xds = make_image(
        tangent_point, 60, 64, pixel, image_frequency, CORRELATIONS[basis]
    )
    add_tangent_plane_data_group(ps_xdt, img_xds)
    add_tangent_plane_geometry(ps_xdt, img_xds, responses)
    return ps_xdt, img_xds, responses, "tangent_plane"


def _table_on_its_axes(xds, table):
    """One table with the coordinates ``w``, ``x`` and ``y``, in wavelengths."""
    step = xds.TABLE_STEP.sel(table_axis=["w", "x", "y"]).values[table]
    middle = [0, xds.sizes["x"] // 2, xds.sizes["y"] // 2]
    if xds.sizes["y"] == 1:  # a round beam
        middle[1] = 0
    return xds.A_TERM[table].assign_coords(
        {
            axis: (np.arange(xds.sizes[axis]) - i) * h
            for axis, i, h in zip("wxy", middle, step, strict=True)
        }
    )


def test_the_look_up_of_a_gaussian_beam():
    """The table, interpolated linearly, against the transform of ``exp(-r**2 / (2 s**2) +
    pi i w r**2)``: ``2 pi c exp(-2 pi**2 nu**2 c)`` with ``1 / c = 1 / s**2 - 2 pi i w``. A
    third of the tolerance is for each axis, and one for what is beyond the support."""
    variance, tolerance = 0.01**2, 1e-3
    radius = np.linspace(0.0, 0.06, 3001)
    beam = np.exp(-(radius**2) / (2.0 * variance))
    xds = make_aw_term(
        *_observation(baseline_length=300.0),
        round_beam=(radius, beam[None]),
        tolerance=tolerance,
        n_w_layers=1,
    )
    table = _table_on_its_axes(xds, 0)[:, :, 0, 0]
    w = np.linspace(0.0, table.w.values[-1], 101)[:, None]
    nu = np.linspace(0.0, xds.SUPPORT.values[0].max(), 1001)
    c = 1.0 / (1.0 / variance - 2j * np.pi * w)
    expected = 2.0 * np.pi * c * np.exp(-2.0 * np.pi**2 * nu**2 * c)
    error = table.interp(w=w[:, 0], x=nu).values - expected
    # Equal weights for equal parts of the uv plane.
    rms, error = (np.sqrt(np.mean(nu * np.abs(x) ** 2)) for x in (expected, error))
    assert error < 0.5 * tolerance * rms
    lost = np.exp(-4.0 * np.pi**2 * xds.SUPPORT.values[0, 0] ** 2 * variance)
    assert np.sqrt(lost) < tolerance / 3.0


def _packed(model, beyond_valid_radius="zero"):
    return pack_beam_models([model], [1.1e9], beyond_valid_radius=beyond_valid_radius)


def _aperture_dataset(max_radius_1ghz):
    model = {**aperture_model(1), "max_radius_1ghz": max_radius_1ghz}
    return as_dataset(model, CORRELATIONS["circular"])


@pytest.mark.parametrize(
    "beam_models, options",
    [
        (_packed(_aperture_dataset(0.02), "extrapolate"), {"tolerance": 1e-4}),
        (_packed(_aperture_dataset(0.02)), {"n_w_layers": 1}),
        (_packed(airy_disk_model("vla_nvss", "casa_airy")), {"n_w_layers": 1}),
        (_packed(read_beam_polynomial_coefficients("EVLA_")), {"n_w_layers": 1}),
        (
            _packed({"func": "airy", "dish_diameter": 25.0, "max_rad_1GHz": 0.0149}),
            {"n_w_layers": 1, "beam_radius": np.array([0.02])},
        ),
    ],
    ids=["no edge", "aperture model", "casa_airy", "polynomial", "edge inside"],
)  # fmt: skip
def test_the_products_of_the_beams(beam_models, options):
    """The sum over the cells of a uv grid, with the table interpolated linearly to them,
    against the product of the beams, over the part of the beam that is not cut. The error
    is half of the tolerance. Without the solid angle, or without the correction for the
    interpolation along one of the axes, it is 0.7 or more. In a table for predictions, the
    beam of a model can end before the cut begins."""
    observation = _observation(
        beam_models=beam_models,
        beam_model_map=(0, 0, 0, 0),
        baseline_length=300.0,
        pixel=2e-4,
    )
    xds = make_aw_term(*observation, mueller_selection=[0, 5, 10, 15], **options)
    tolerance, beam_radius = xds.attrs["tolerance"], xds.attrs["beam_radius"]
    rng = np.random.default_rng(3)
    lm = rng.uniform(-0.8, 0.8, (400, 2)) * beam_radius
    lm = lm[np.hypot(*lm.T) < 0.8 * beam_radius]
    cosine = np.sqrt(1.0 - np.sum(lm**2, axis=-1))
    jones = sample_jones(beam_models[0], lm, np.array([1.1e9]), 0.0)
    jones = jones.reshape(len(lm), 2, 2)
    table = _table_on_its_axes(xds, 0)
    w = 0.4 * table.w.values[-1]
    wave = np.exp(-2j * np.pi * w * (cosine - 1.0))
    expected = np.einsum("nac,nbd,n->nabcd", jones.conj(), jones, wave / cosine)
    expected = expected.reshape(len(lm), 16)[:, xds.MUELLER_ELEMENT]
    support = np.interp(w, table.w, xds.SUPPORT.values[0])
    # The grid repeats the sky with three radii as period.
    cell = 1.0 / (3.0 * beam_radius)
    n = int(support / cell) + 1
    u, v = cell * (np.arange(-n, n + 1) + rng.uniform(size=(2, 1)))
    values = table.interp(w=w).interp(x=u, y=v, kwargs={"fill_value": 0.0}).values
    values[np.hypot(u[:, None], v) > support] = 0.0
    to_u, to_v = (
        cell * np.exp(-2j * np.pi * np.outer(x, nu))
        for x, nu in zip(lm.T, (u, v), strict=True)
    )
    found = np.einsum("nu,uve,nv->ne", to_u, values, to_v, optimize=True)
    rms, error = (
        np.sqrt(np.mean(np.abs(x) ** 2)) for x in (expected, found - expected)
    )
    assert error < 0.6 * tolerance * rms


@pytest.mark.parametrize("power_of_cosine", [None, 2])
def test_the_number_of_w_layers(power_of_cosine):
    """The smallest for which the table has 17 values of ``w'`` or fewer, and a support that
    grows by 4 cells of the uv grid or fewer. For the round beam these are 257 values and 16
    cells. The second Measurement Set has a smaller ``w``."""
    ps_xdt, img_xds, responses, group = _observation(baseline_length=48000.0)
    ps_xdt["b"], responses["b"] = ps_xdt["a"].copy(deep=True), responses["a"]
    ps_xdt["b"].UVW_TANGENT_PLANE[:] = 0.5 * ps_xdt["a"].UVW_TANGENT_PLANE
    options, most_cells, most_values = ALL_ELEMENTS, 4.0, 17
    if power_of_cosine:
        radius = np.linspace(0.0, 0.03, 301)
        power_beam = np.cos(0.5 * np.pi * radius / 0.03) ** power_of_cosine
        options = {"round_beam": (radius, power_beam[None])}
        most_cells, most_values = 16.0, 257

    def follows_the_rule(xds):
        pointing_lm = ps_xdt["a"]["tangent_plane_geometry_xds"].POINTING_LM.values
        n_u, n_v = beam_grid_size(img_xds, pointing_lm, xds.attrs["beam_radius"])
        wider = xds.SUPPORT - xds.SUPPORT.isel(w=0)
        n_cells = wider.max() * max(n_u, n_v) * 1e-3
        return n_cells <= most_cells and xds.sizes["w"] <= most_values

    xds = make_aw_term(ps_xdt, img_xds, responses, group, **options)
    largest_w = np.abs(ps_xdt["a"].UVW_TANGENT_PLANE.values[..., 2]).max()
    largest_w *= 1.1e9 / 299792458.0
    n_w_layers = round(largest_w / xds.attrs["w_layer_width"])
    assert n_w_layers > 2
    assert follows_the_rule(xds)
    fewer = make_aw_term(
        ps_xdt, img_xds, responses, group, n_w_layers=n_w_layers - 1, **options
    )
    assert not follows_the_rule(fewer)


def test_the_largest_table_of_a_channel(monkeypatch):
    """The table gets more w layers in place of too many values of ``w'``. If the number of
    w layers is given and too small, the error names the smallest number that works."""
    observation = _observation(beam_model_map=(0, 0, 0, 0), baseline_length=6000.0)
    options = {"mueller_selection": [0, 5, 10, 15]}
    xds = make_aw_term(*observation, **options)
    size = xds.A_TERM.nbytes // 3
    monkeypatch.setattr(aw_term, "MAX_TABLE_SIZE", size)
    smaller = make_aw_term(*observation, **options)
    assert smaller.attrs["w_layer_width"] < xds.attrs["w_layer_width"]
    # The limit is for the support at w' = 0.
    assert smaller.A_TERM.nbytes < 1.5 * size
    with pytest.raises(ValueError, match="n_w_layers=1 .* at least") as error:
        make_aw_term(*observation, n_w_layers=1, **options)
    least = int(str(error.value).split()[-1].strip("."))
    make_aw_term(*observation, n_w_layers=least, **options)
    with pytest.raises(ValueError, match="at least"):
        make_aw_term(*observation, n_w_layers=least - 1, **options)


def test_the_tables_of_two_channels():
    """There is no antenna with the second of the three beam models, and the data have one
    channel more than the image. A channel of the image has the tables that it gets if the
    data have only this channel."""
    options = {
        "models": [aperture_model(seed) for seed in (1, 2, 3)],
        "beam_model_map": (0, 2, 2, 0),
    }
    keywords = {**ALL_ELEMENTS, "n_w_layers": 1}
    xds = make_aw_term(
        *_observation(
            frequency=(1.1e9, 1.2e9, 1.3e9), image_frequency=(1.1e9, 1.3e9), **options
        ),
        **keywords,
    )
    np.testing.assert_array_equal(
        xds.TABLE_INDEX.values,
        [[
            [[0, -1, 1], [-1, -1, -1], [2, -1, 3]],
            [[4, -1, 5], [-1, -1, -1], [6, -1, 7]],
        ]],
    )  # fmt: skip
    np.testing.assert_array_equal(xds.TABLE_FREQUENCY, np.repeat([1.1e9, 1.3e9], 4))
    np.testing.assert_array_equal(xds.MUELLER_ELEMENT, np.arange(16))
    assert xds.A_TERM.dtype == np.complex64
    for channel, frequency in enumerate((1.1e9, 1.3e9)):
        alone = make_aw_term(
            *_observation(
                frequency=(frequency,), image_frequency=(frequency,), **options
            ),
            **keywords,
        )
        tables = slice(4 * channel, 4 * channel + 4)
        np.testing.assert_allclose(xds.TABLE_STEP[tables], alone.TABLE_STEP)
        # The larger table of the two channels gives the size of all.
        n_x, n_y = alone.sizes["x"], alone.sizes["y"]
        part = xds.A_TERM[tables, 1].isel(
            x=slice((xds.sizes["x"] - n_x) // 2, (xds.sizes["x"] + n_x) // 2),
            y=slice((xds.sizes["y"] - n_y) // 2, (xds.sizes["y"] + n_y) // 2),
        )
        expected = alone.A_TERM[:, 1].values
        np.testing.assert_allclose(part, expected, atol=1e-6 * np.abs(expected).max())


def test_only_pairs_that_a_baseline_has():
    """One antenna has the second beam model. So no baseline has it twice."""
    xds = make_aw_term(*_observation(beam_model_map=(0, 0, 0, 1)), **ALL_ELEMENTS)
    np.testing.assert_array_equal(xds.TABLE_INDEX.values[0, 0], [[0, 1], [2, -1]])
    assert xds.sizes["table"] == 3


@pytest.mark.parametrize("same_shape", [False, True])
def test_the_frequencies_of_the_tables_for_predictions(monkeypatch, same_shape):
    """Each channel of the data has a table whose beams are its own, with an error of less
    than a third of the tolerance (rms over the beam). The beams of an analytic model only
    get wider with the wavelength: one table is enough."""
    frequency, tolerance = 1.098e9 + 2e5 * np.arange(21), 1e-3
    model = as_dataset(aperture_model(1), CORRELATIONS["circular"])
    if same_shape:
        model = {"func": "airy", "dish_diameter": 14.0, "max_rad_1GHz": None}
    beam_models = pack_beam_models(
        [model], frequency, beyond_valid_radius="extrapolate"
    )
    ps_xdt, img_xds, responses, group = _observation(
        beam_models=beam_models,
        beam_model_map=(0, 0, 0, 0),
        frequency=frequency,
        baseline_length=30.0,
    )
    arguments = (ps_xdt, img_xds, responses, group, range(16), tolerance)
    groups = groups_of_tables(*arguments)
    if same_shape:
        np.testing.assert_array_equal(groups, [[frequency[10]]])
        return
    (tables,) = groups
    assert 3 <= tables.size < 10

    lm = np.random.default_rng(5).normal(scale=0.005, size=(200, 2))

    def products(channel, at_frequency):
        """The products of the beams of a channel, made wider or narrower."""
        scaled = lm * at_frequency / frequency[channel]
        jones = sample_jones(beam_models[0], scaled, frequency, 0.0)[:, channel]
        return np.einsum("pi,pj->pij", jones.conj(), jones)

    def error(channel, table):
        own = products(channel, frequency[channel])
        difference = products(table, frequency[channel]) - own
        return np.linalg.norm(difference) / np.linalg.norm(own)

    numbers = np.searchsorted(frequency, tables)
    for channel, f in enumerate(frequency):
        nearest = numbers[np.argmin(np.abs(tables - f))]
        assert error(channel, nearest) < 0.5 * tolerance
    assert error(0, 10) > 1.5 * tolerance

    xds = make_aw_term(
        *arguments[:4],
        mueller_selection=range(16),
        table_frequency=tables,
        tolerance=tolerance,
    )
    np.testing.assert_array_equal(xds.frequency, tables)
    np.testing.assert_array_equal(xds.IMAGE_CHANNEL, 0)
    np.testing.assert_array_equal(xds.TABLE_INDEX[0, :, 0, 0], np.arange(tables.size))
    # Memory for the tables at two of the frequencies.
    size = 2.2 * xds.A_TERM.nbytes / tables.size
    monkeypatch.setattr(aw_term, "MAX_TABLE_SIZE", int(size))
    fewer = groups_of_tables(*arguments)
    assert len(fewer[0]) == 2
    np.testing.assert_array_equal(np.concatenate(fewer), tables)


def test_the_frequencies_of_the_tables_for_an_interpolation(monkeypatch):
    """The beam model has a bend at 1.2 GHz, between two channels. Each channel takes the
    products of the beams from the two tables beside it, with an error of at most the
    tolerance."""
    frequency, tolerance = 1.122e9 + 4e6 * np.arange(40), 1e-3
    beam_models = pack_beam_models(
        [as_dataset(aperture_model(1), CORRELATIONS["circular"])],
        frequency,
        beyond_valid_radius="extrapolate",
    )
    ps_xdt, img_xds, responses, group = _observation(
        beam_models=beam_models,
        beam_model_map=(0, 0, 0, 0),
        frequency=frequency,
        baseline_length=30.0,
    )
    arguments = (ps_xdt, img_xds, responses, group, range(16), tolerance)
    (tables,) = groups_of_tables(*arguments, is_interpolated=True)
    numbers = np.searchsorted(frequency, tables)
    assert numbers[0] == 0 and numbers[-1] == 39 and {19, 20} <= set(numbers.tolist())
    n_nearest = np.concatenate(groups_of_tables(*arguments)).size
    assert numbers.size < min(20, n_nearest / 2)

    lm = np.random.default_rng(5).normal(scale=0.005, size=(200, 2))

    def products(table):
        """The products of the beams of a table at the places ``lm / wavelength``."""
        jones = sample_jones(
            beam_models[0], lm * 1.2e9 / frequency[table], frequency, 0.0
        )
        return np.einsum("pi,pj->pij", jones[:, table].conj(), jones[:, table])

    beside, factors, distance = tables_beside(tables, frequency)
    for channel, (pair, factor) in enumerate(
        zip(numbers[beside], factors, strict=True)
    ):
        own = products(channel)
        found = sum(f * products(table) for f, table in zip(factor, pair, strict=True))
        assert np.linalg.norm(found - own) < 1.5 * tolerance * np.linalg.norm(own)
        assert distance[channel] == np.abs(tables - frequency[channel]).min()

    # Memory for the tables at two of the frequencies, and for one.
    xds = make_aw_term(
        *arguments[:4],
        mueller_selection=range(16),
        table_frequency=tables,
        tolerance=tolerance,
        is_interpolated=True,
    )
    size = xds.A_TERM.nbytes / tables.size
    monkeypatch.setattr(aw_term, "MAX_TABLE_SIZE", int(2.2 * size))
    pairs = groups_of_tables(*arguments, is_interpolated=True)
    np.testing.assert_array_equal(pairs, np.stack([tables[:-1], tables[1:]], axis=1))
    monkeypatch.setattr(aw_term, "MAX_TABLE_SIZE", int(1.7 * size))
    with pytest.raises(ValueError, match="at two frequencies near 1.122 GHz"):
        groups_of_tables(*arguments, is_interpolated=True)
    # No channel is between two tables.
    of_two = _observation(
        beam_models=pack_beam_models(
            [as_dataset(aperture_model(1), CORRELATIONS["circular"])],
            frequency[:2],
            beyond_valid_radius="extrapolate",
        ),
        beam_model_map=(0, 0, 0, 0),
        frequency=frequency[:2],
        baseline_length=30.0,
    )
    groups = groups_of_tables(*of_two, range(16), tolerance, is_interpolated=True)
    np.testing.assert_array_equal(groups, frequency[:2, None])


def test_the_tables_beside_a_channel():
    """Also for channels at the frequency of a table, and beyond the first and the last."""
    tables, factors, distance = tables_beside(
        np.array([1.0, 3.0, 4.0]), np.array([0.5, 1.0, 1.5, 3.0, 3.75, 4.0, 6.0])
    )
    np.testing.assert_array_equal(
        tables, [[0, 0], [0, 0], [0, 1], [1, 1], [1, 2], [2, 2], [2, 2]]
    )
    np.testing.assert_array_equal(
        factors, [[1, 0], [1, 0], [0.75, 0.25], [1, 0], [0.25, 0.75], [1, 0], [1, 0]]
    )
    np.testing.assert_array_equal(distance, [0.5, 0.0, 0.5, 0.0, 0.25, 0.0, 2.0])


def test_an_antenna_without_a_direction_changes_nothing():
    """An antenna without data can have NaN as its direction."""
    observation = _observation(pointing_error=0.0)
    expected = make_aw_term(*observation, **ALL_ELEMENTS)
    geometry = observation[0]["a"]["tangent_plane_geometry_xds"]
    geometry.POINTING_LM[:, 3] = np.nan
    xr.testing.assert_identical(make_aw_term(*observation, **ALL_ELEMENTS), expected)


def test_the_beams_that_the_data_get_from_the_table():
    """Those of the channel next to that of the image, which can be in another Measurement
    Set. From there to the frequency of the data they only get wider or narrower."""
    img_xds = xr.Dataset(coords={"frequency": [1.1e9, 1.4e9]})
    frequency = {"a": [1.0e9, 1.08e9, 1.3e9], "b": [1.15e9, 1.37e9, 1.5e9]}
    of_table = {"a": [1.08e9, 1.08e9, 1.37e9], "b": [1.08e9, 1.37e9, 1.37e9]}
    beam_models = [
        as_dataset(aperture_model(1), CORRELATIONS["circular"]),
        read_beam_polynomial_coefficients("EVLA_"),
        airy_disk_model("aca"),
    ]
    ps_xdt = {
        name: xr.Dataset(coords={"frequency": channels})
        for name, channels in frequency.items()
    }
    responses = {
        name: {"beam_models": pack_beam_models(beam_models, np.array(channels))}
        for name, channels in frequency.items()
    }
    lm = 0.004 * np.array([[0.0, 0.0], [1.0, -2.0], [-0.5, 1.0]])
    for name, models in beam_models_of_table(ps_xdt, img_xds, responses).items():
        for i_model, model in enumerate(models):
            found = sample_jones(model, lm, frequency[name], 0.0)
            for channel, f in enumerate(frequency[name]):
                f_table = of_table[name][channel]
                packed = pack_beam_models([beam_models[i_model]], np.array([f_table]))
                expected = sample_jones(packed[0], lm * f / f_table, f_table, 0.0)
                np.testing.assert_allclose(
                    found[:, channel], expected[:, 0], rtol=0, atol=1e-13
                )
            # Only the shape of an analytic model is the same in all channels.
            own = responses[name]["beam_models"][i_model]
            change = np.abs(found - sample_jones(own, lm, frequency[name], 0.0)).max()
            assert change < 1e-13 if i_model == 2 else change > 1e-3


def test_the_radius_for_predictions():
    """Beyond it is less than a third of the tolerance, as the rms over the pixels of the
    image and the pointings, of what two antennas with Airy disks see together."""
    tolerance, diameter, frequency = 3e-3, 100.0, 1.1e9
    ps_xdt, img_xds, responses, group = _observation()
    airy = {"func": "airy", "dish_diameter": diameter, "max_rad_1GHz": None}
    responses["a"]["beam_models"] = pack_beam_models([airy, airy], [frequency])

    def product(offset):
        x = np.pi * diameter * frequency / speed_of_light * np.maximum(offset, 1e-9)
        return (2.0 * j1(x) / x) ** 2

    def cut(offset, radius):
        """The beams of the table fall to 0 from 0.8 of the radius on."""
        fall = np.clip((offset / radius - 0.8) / 0.2, 0.0, 1.0)
        return np.cos(0.5 * np.pi * fall) ** 2

    pointing = ps_xdt["a"]["tangent_plane_geometry_xds"].POINTING_LM.values
    pointing = pointing.reshape(-1, 1, 1, 2)
    l, m = np.meshgrid(img_xds.l, img_xds.m, indexing="ij")
    offset = np.hypot(l - pointing[..., 0], m - pointing[..., 1])
    seen = product(offset)

    def beyond(radius):
        missing = seen * (1.0 - cut(offset, radius))
        return np.sqrt(np.sum(missing**2) / np.sum(seen**2))

    (radius,) = radius_for_predictions(
        ps_xdt, img_xds, responses, [frequency], tolerance
    )
    # It is found in steps of 2 %.
    assert beyond(radius) < 1.05 * tolerance / 3.0
    assert beyond(radius / 1.02) > 0.95 * tolerance / 3.0
    of_images = radius_of_beam_products(ps_xdt, [frequency], responses, tolerance)
    assert radius > 3.0 * of_images
    # It is not smaller than the radius for images, also if all pixels are at the pointing.
    ps_xdt["a"]["tangent_plane_geometry_xds"].POINTING_LM[:] = 0.0
    middle = img_xds.isel(l=slice(30, 32), m=slice(32, 34))
    found = radius_for_predictions(ps_xdt, middle, responses, [frequency], tolerance)
    np.testing.assert_array_equal(found, of_images)
    # Also if no antenna has data, and so a pointing.
    ps_xdt["a"]["tangent_plane_geometry_xds"].POINTING_LM[:] = np.nan
    found = radius_for_predictions(ps_xdt, img_xds, responses, [frequency], tolerance)
    np.testing.assert_array_equal(found, of_images)

    # These beams are too narrow for the pixels of the image.
    arguments = {"beam_radius": 2.0 * found, **ALL_ELEMENTS}
    with pytest.raises(ValueError, match="must be smaller than 0.000984. rad"):
        make_aw_term(ps_xdt, img_xds, responses, group, **arguments)
    finer = img_xds.assign_coords(l=0.98 * img_xds.l, m=0.98 * img_xds.m)
    xds = make_aw_term(ps_xdt, finer, responses, group, **arguments)
    assert xds.attrs["beam_radius"] == 2.0 * found.item()


def test_without_the_w_term():
    xds = make_aw_term(*_observation(), w_term=False, **ALL_ELEMENTS)
    assert xds.sizes["w"] == 1
    assert xds.attrs["w_layer_width"] == np.inf


@pytest.mark.parametrize(
    "observation, options, error, message",
    [
        ({}, {}, ValueError, "either round_beam or mueller_selection"),
        ({}, {**ALL_ELEMENTS, "tolerance": 0.0}, ValueError, "tolerance"),
        ({}, {**ALL_ELEMENTS, "n_w_layers": 0}, ValueError, "n_w_layers"),
        ({}, {**ALL_ELEMENTS, "beam_radius": np.ones(2)}, ValueError, "beam_radius"),
        (
            {},
            {**ALL_ELEMENTS, "n_w_layers": 2, "w_term": False},
            ValueError,
            "n_w_layers",
        ),
        (
            {},
            {"round_beam": (np.arange(3.0), np.ones((2, 3)))},
            ValueError,
            "power_beam",
        ),
        # A beam with an edge, whose transform has no end.
        (
            {},
            {"round_beam": (np.linspace(0.0, 0.03, 301), np.ones((1, 301)))},
            ValueError,
            "round beam is wider than .* for tolerance=0.001",
        ),
        (
            {"beam_models": _packed(airy_disk_model("vla_nvss", "casa_airy"))},
            {**ALL_ELEMENTS, "tolerance": 3e-5},
            ValueError,
            r"2048 MB .* error is .\..e-04 for the beam model 0 \(casa_airy\), which ends at",
        ),
        (
            {},
            {**ALL_ELEMENTS, "beam_radius": np.array([1.05])},
            ValueError,
            r"0 \(aperture\) is too wide .* 1.1e\+09 Hz: .* 1.05 rad .*predict='dft'",
        ),
        (
            {},
            {
                "round_beam": (np.linspace(0.0, 0.03, 301), np.ones((1, 301))),
                "beam_radius": np.array([0.03]),
            },
            ValueError,
            "only for mueller_selection",
        ),
        (
            {"frequency": (1.1e9, 1.2e9), "image_frequency": (1.1e9, 1.2e9)},
            {**ALL_ELEMENTS, "table_frequency": np.array([1.1e9])},
            ValueError,
            "an image with one channel, got one with 2",
        ),
        ({}, {"mueller_selection": [0, 1]}, ValueError, r"which has no \[2\]"),
        (
            {"basis": "linear"},
            {"mueller_selection": [0, 5, 10, 15]},
            ValueError,
            "all 16 elements",
        ),
        (
            {"models": [aperture_model(1, (0.5, 1.3))]},
            ALL_ELEMENTS,
            ValueError,
            "depends on the elevation",
        ),
    ],
)
def test_errors(observation, options, error, message):
    observation = {"beam_model_map": (0, 0, 0, 0), **observation}
    with pytest.raises(error, match=message):
        make_aw_term(*_observation(**observation), **options)


def test_the_responses_must_belong_to_the_data():
    ps_xdt, img_xds, responses, group = _observation()
    with pytest.raises(KeyError, match="antenna_responses has no"):
        make_aw_term(ps_xdt, img_xds, {}, group, **ALL_ELEMENTS)
    ps_xdt["b"] = ps_xdt["a"]
    responses["b"] = {
        **responses["a"],
        "beam_models": responses["a"]["beam_models"][:1],
    }
    with pytest.raises(ValueError, match="numbers of beam models"):
        make_aw_term(ps_xdt, img_xds, responses, group, **ALL_ELEMENTS)
