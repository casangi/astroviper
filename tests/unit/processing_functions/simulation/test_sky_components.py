"""The unified sky-component interface: normalisation, registry, rasteriser and the simulator layers."""

import astropy.units as units
import numpy as np
import pytest
from astropy.coordinates import SkyCoord

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    inverse_sin_project,
    sin_project,
)
from astroviper.processing_functions.simulation import (
    COMPONENT_KINDS,
    calculate_visibilities,
    component_image,
    component_uv_response,
    normalize_sky_components,
    simulate_processing_set,
    sky_components_from_arrays,
    sky_model_image,
    stokes_sky_model_cube,
)
from astroviper.processing_functions.simulation.sky_components import (
    describe_sky_components,
    drawn_point_sources,
    normalize_sky_component,
    slice_sky_components,
    stokes_of_correlations,
    stokes_sky_model_images,
    total_stokes_flux,
)
from astroviper.processing_functions.simulation.telescope_layout import (
    read_telescope_layout,
)

ARCSEC = np.pi / (180 * 3600)
PC = np.array([[5.2337, 0.7109]])


@pytest.mark.parametrize(
    "correlations, stokes",
    [
        ("XX XY YX YY", "IQUV"),
        ("RR LL RL LR", "IQUV"),
        ("XX YY", "IQ"),
        ("RR LL", "IV"),
        ("XX", None),
        ("RL LR", None),
    ],
)
def test_stokes_of_correlations(correlations, stokes):
    found = stokes_of_correlations(correlations.split())
    assert found == (None if stokes is None else list(stokes))


def pf_kwargs(n_time=1, n_frequency=2):
    antenna_position = read_telescope_layout("vla.d").ANTENNA_POSITION.values[:6]
    times = np.array(
        [
            "2019-10-03T19:00:00.000",
            "2019-10-03T19:10:00.000",
            "2019-10-03T19:20:00.000",
        ]
    )[:n_time]
    return dict(
        time=times,
        frequency=np.linspace(1.5e9, 3.0e9, n_frequency),
        polarization=["RR", "LL"],
        antenna_position=antenna_position,
        site_position=antenna_position.mean(axis=0),
        phase_center_ra_dec=PC,
        beam_models=[{"func": "none", "dish_diameter": 25.0, "blockage_diameter": 0.0, "max_rad_1GHz": 0.0149}],
        beam_model_map=np.zeros(len(antenna_position), dtype=int),
    )  # fmt: skip


class TestNormalisation:
    def test_flux_and_position_forms(self):
        base = {"kind": "gaussian", "ra_dec": [5.2, 0.7], "major": 1e-4, "minor": 5e-5}
        scalar = normalize_sky_component({**base, "flux": 2.0})
        np.testing.assert_array_equal(scalar["flux"], [[[2.0, 0.0, 0.0, 2.0]]])
        assert scalar["ra_dec"].shape == (1, 2) and scalar["pa"] == 0.0
        four = normalize_sky_component({**base, "flux": [1, 0.1, 0.1, 0.5]})
        assert four["flux"].shape == (1, 1, 4)
        spectrum = normalize_sky_component(
            {**base, "flux": np.ones((3, 4))}, n_frequency=3
        )
        assert spectrum["flux"].shape == (1, 3, 4)
        cube = normalize_sky_component(
            {**base, "flux": np.ones((2, 3, 4))}, n_time=2, n_frequency=3
        )
        assert cube["flux"].shape == (2, 3, 4)
        with pytest.raises(ValueError, match="frequency axis"):
            normalize_sky_component({**base, "flux": np.ones((3, 4))}, n_frequency=2)
        moving = normalize_sky_component(
            {**base, "flux": 1.0, "ra_dec": np.zeros((2, 2))}, n_time=2
        )
        assert moving["ra_dec"].shape == (2, 2)
        coord = SkyCoord(ra="04h31m38.4s", dec="+18d13m57.7s", frame="icrs")
        sky = normalize_sky_component({**base, "flux": 1.0, "ra_dec": coord})
        np.testing.assert_allclose(sky["ra_dec"], [[coord.ra.rad, coord.dec.rad]])
        fk5 = normalize_sky_component(
            {**base, "flux": 1.0, "ra_dec": coord}, direction_frame="fk5"
        )
        assert (
            abs(fk5["ra_dec"][0, 0] - coord.ra.rad) < 1e-6
            and fk5["ra_dec"][0, 0] != coord.ra.rad
        )

    def test_angles_defaults_and_errors(self):
        component = normalize_sky_component(
            {"kind": "gaussian_ring", "flux": 1.0, "ra_dec": [1.0, 0.5], "radius": 2 * units.arcsec,
             "fwhm": 0.5 * units.arcsec, "inclination": 30 * units.deg}
        )  # fmt: skip
        np.testing.assert_allclose(component["radius"], 2 * ARCSEC)
        np.testing.assert_allclose(component["inclination"], np.deg2rad(30))
        assert component["pa"] == 0.0
        with pytest.raises(ValueError, match="unknown sky component kind"):
            normalize_sky_component({"kind": "blob", "flux": 1.0, "ra_dec": [1, 0.5]})
        with pytest.raises(ValueError, match="missing"):
            normalize_sky_component(
                {"kind": "disk", "flux": 1.0, "ra_dec": [1, 0.5], "major": 1e-4}
            )
        with pytest.raises(ValueError, match="unknown parameter"):
            normalize_sky_component(
                {"kind": "point", "flux": 1.0, "ra_dec": [1, 0.5], "major": 1e-4}
            )
        with pytest.raises(ValueError, match="inclination"):
            normalize_sky_component(
                {
                    "kind": "annulus",
                    "flux": 1.0,
                    "ra_dec": [1, 0.5],
                    "radius": 1e-4,
                    "inner_radius": 5e-5,
                    "inclination": 2.0,
                }
            )
        with pytest.raises(ValueError, match="expected an angle"):
            normalize_sky_component(
                {
                    "kind": "gaussian",
                    "flux": 1.0,
                    "ra_dec": [1, 0.5],
                    "major": 1 * units.Jy,
                    "minor": 1e-5,
                }
            )
        with pytest.raises(TypeError):
            normalize_sky_component(["point"])
        assert normalize_sky_components(None) == []
        assert (
            len(
                normalize_sky_components(
                    {"kind": "point", "flux": 1.0, "ra_dec": [1, 0.5]}
                )
            )
            == 1
        )

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ({"major": -1e-5}, "gaussian major must be non-negative; got -1e-05"),
            ({"minor": np.inf}, "gaussian minor must be finite; got inf"),
            ({"flux": [1.0, 0.1, 0.3, 1.0]}, "gaussian flux.*complex conjugates"),
            ({"ra_dec": [2.6, 40.0]}, "gaussian ra_dec.*declination.*got 40.0"),
            ({"ra_dec": [[2.6, 0.4], [2.6, -1.6]]}, "declination.*got -1.6"),
        ],
    )
    def test_impossible_values_are_refused(self, change, message):
        gaussian = {"kind": "gaussian", "flux": 1.0, "ra_dec": [2.6, -np.pi / 2],
                    "major": 2e-5, "minor": 0.0}  # fmt: skip
        assert normalize_sky_component(gaussian)["major"] == 2e-5
        no_time = {**gaussian, "ra_dec": np.zeros((0, 2))}
        assert normalize_sky_component(no_time, n_time=0)["ra_dec"].shape == (0, 2)
        with pytest.raises(ValueError, match=message):
            normalize_sky_component({**gaussian, **change})

    def test_registry_covers_every_kind(self):
        assert set(COMPONENT_KINDS) == {
            "point", "gaussian", "disk", "gaussian_ring", "m_ring", "crescent", "annulus",
            "exponential_disk", "tapered_power_law", "shapelet",
        }  # fmt: skip
        examples = {
            "point": {},
            "gaussian": {"major": 4e-5, "minor": 2e-5, "pa": 0.3},
            "disk": {"major": 4e-5, "minor": 3e-5, "limb_darkening": 1.0, "fwhm": 5e-6},
            "gaussian_ring": {"radius": 3e-5, "fwhm": 1e-5, "inclination": 0.4},
            "m_ring": {"radius": 3e-5, "beta": [0.2j], "fwhm": 1e-5},
            "crescent": {
                "radius": 3e-5,
                "inner_radius": 2e-5,
                "offset": 5e-6,
                "fwhm": 4e-6,
            },
            "annulus": {"radius": 3e-5, "inner_radius": 2e-5, "fwhm": 4e-6},
            "exponential_disk": {"scale_radius": 1e-5, "inclination": 0.5},
            "tapered_power_law": {"cutoff_radius": 2e-5, "index": 1.0},
            "shapelet": {"scale": 1e-5, "coefficients": [[1.0, 0.2], [0.1, 0.0]]},
        }
        u = np.array([0.0, 3e4, -2e4])
        v = np.array([0.0, 1e4, 5e4])
        w = np.array([0.0, 2e5, -1e5])
        # the centre, where the power law is infinite, is a corner of four pixels
        axis = (np.arange(256) - 127.5) * 1e-6
        l_grid, m_grid = np.meshgrid(axis, axis, indexing="ij")
        for kind, shape in examples.items():
            given = {"kind": kind, "flux": 1.0, "ra_dec": [1, 0.5], **shape}
            for size in COMPONENT_KINDS[kind].angle_parameters - {"pa", "inclination"}:
                with pytest.raises(ValueError, match=f"{kind} {size} .*radians.* 1.0"):
                    normalize_sky_component({**given, size: 1.0})
            component = normalize_sky_component(given)
            response = component_uv_response(component, u, v, w=w)
            assert response.shape == (3,)
            np.testing.assert_allclose(response[0], 1.0, atol=1e-13)
            if kind == "point":
                np.testing.assert_array_equal(response, 1.0)
                with pytest.raises(ValueError):
                    component_image(component, l_grid, m_grid)
                continue
            assert np.abs(response[1:]).max() < 1.0
            image = component_image(component, l_grid, m_grid)
            assert image.shape == l_grid.shape and np.isfinite(image).all()
            # samples miss 1 % of the flux in the cusp of the power law
            tolerance = 2e-2 if kind == "tapered_power_law" else 5e-3
            np.testing.assert_allclose(image.sum() * 1e-12, 1.0, atol=tolerance)


class TestLegacyArraysAndPoints:
    def test_bulk_arrays_equal_component_list(self):
        kwargs = pf_kwargs(n_time=2, n_frequency=2)
        sources = np.stack([PC[0] + 3e-3, PC[0] - 2e-3])[None]  # [1, 2, 2]
        fluxes = np.array([[[[2.0, 0, 0, 2.0]]], [[[0.7, 0, 0, 0.7]]]])
        shapes = np.array(
            [[600 * ARCSEC, 200 * ARCSEC, 0.8, 0.4], [0.0, 400 * ARCSEC, 0.0, 0.0]]
        )
        disk_shapes = np.array(
            [[300 * ARCSEC, 200 * ARCSEC, 0.4], [120 * ARCSEC, 120 * ARCSEC, 0.0]]
        )
        point_flux = np.array([[[[1.0, 0, 0, 1.0]]]])
        legacy, _ = simulate_processing_set(
            point_source_flux=point_flux, point_source_ra_dec=sources[:, :1],
            gaussian_source_flux=fluxes, gaussian_source_ra_dec=sources, gaussian_source_shape=disk_shapes,
            disk_source_flux=fluxes, disk_source_ra_dec=sources, disk_source_shape=disk_shapes,
            disk_source_limb_darkening=np.array([1.0, -0.5]),
            gaussian_ring_source_flux=fluxes, gaussian_ring_source_ra_dec=sources, gaussian_ring_source_shape=shapes,
            **kwargs,
        )  # fmt: skip
        components = (
            sky_components_from_arrays("point", point_flux, sources[:, :1])
            + sky_components_from_arrays("gaussian", fluxes, sources, disk_shapes)
            + sky_components_from_arrays(
                "disk", fluxes, sources, disk_shapes, [1.0, -0.5]
            )
            + sky_components_from_arrays("gaussian_ring", fluxes, sources, shapes)
        )
        assert [c["kind"] for c in components] == ["point"] + ["gaussian"] * 2 + [
            "disk"
        ] * 2 + ["gaussian_ring"] * 2
        assert (
            components[3]["limb_darkening"] == 1.0
            and components[4]["limb_darkening"] == -0.5
        )
        listed, _ = simulate_processing_set(
            point_source_flux=None,
            point_source_ra_dec=None,
            sky_components=components,
            **kwargs,
        )
        np.testing.assert_allclose(
            listed.VISIBILITY.values, legacy.VISIBILITY.values, rtol=1e-13, atol=1e-14
        )
        assert describe_sky_components(normalize_sky_components(components)) == (
            "1 point source(s), 2 Gaussian source(s), 2 limb-darkened disk source(s), 2 Gaussian ring source(s)"
        )
        with pytest.raises(ValueError, match="shape"):
            sky_components_from_arrays("gaussian", fluxes, sources, shapes[:1])

    def test_point_components_are_grouped_by_layout(self):
        kwargs = pf_kwargs(n_time=2, n_frequency=2)
        positions = PC[0] + np.array([[1e-3, 0.0], [0.0, -2e-3], [2e-3, 1e-3]])
        # one time-dependent, one frequency-dependent and one constant point source
        fluxes = [
            np.array([[[1, 0, 0, 1]], [[2, 0, 0, 2]]]),
            np.array([[[1, 0, 0, 1], [3, 0, 0, 3]]]),
            0.5,
        ]
        components = [
            {"kind": "point", "flux": flux, "ra_dec": pos}
            for flux, pos in zip(fluxes, positions, strict=True)
        ]
        listed, _ = simulate_processing_set(
            point_source_flux=None,
            point_source_ra_dec=None,
            sky_components=components,
            **kwargs,
        )
        expected = np.zeros_like(listed.VISIBILITY.values)
        for component in components:
            flux = normalize_sky_component(component)["flux"]
            one, _ = simulate_processing_set(
                point_source_flux=flux[None],
                point_source_ra_dec=np.asarray(component["ra_dec"])[None, None],
                **kwargs,
            )
            expected += one.VISIBILITY.values
        np.testing.assert_allclose(
            listed.VISIBILITY.values, expected, rtol=1e-13, atol=1e-14
        )
        # no sources at all: zero visibilities
        empty, _ = simulate_processing_set(
            point_source_flux=None, point_source_ra_dec=None, **kwargs
        )
        assert not np.any(empty.VISIBILITY.values)

    def test_slice_sky_components(self):
        flux = np.arange(4 * 6 * 4.0).reshape(4, 6, 4)
        flux[..., 2] = flux[..., 1]
        components = normalize_sky_components(
            [{"kind": "point", "flux": flux, "ra_dec": np.zeros((4, 2))},
             {"kind": "point", "flux": 1.0, "ra_dec": [0.0, 0.0]}],
            n_time=4, n_frequency=6,
        )  # fmt: skip
        chunk = slice_sky_components(components, slice(1, 3), slice(4, 6))
        assert chunk[0]["flux"].shape == (2, 2, 4) and chunk[0]["ra_dec"].shape == (
            2,
            2,
        )
        np.testing.assert_array_equal(chunk[0]["flux"], components[0]["flux"][1:3, 4:6])
        checked_again = normalize_sky_components(chunk, n_time=2, n_frequency=2)
        assert np.shares_memory(checked_again[0]["flux"], flux)  # no copy anywhere
        assert chunk[1]["flux"].shape == (1, 1, 4) and chunk[1]["ra_dec"].shape == (
            1,
            2,
        )


class TestSkyModelImage:
    def test_rasterises_points_and_extended_components(self):
        n = 200
        cell = 0.5 * ARCSEC
        l_axis = (
            -(np.arange(n) - n // 2) * cell
        )  # l decreasing with pixel index (east to the left)
        m_axis = (np.arange(n) - n // 2) * cell
        ring_position = inverse_sin_project(
            PC[0], np.array([[-10 * ARCSEC, 5 * ARCSEC]])
        )[0]
        point_position = inverse_sin_project(
            PC[0], np.array([[20 * ARCSEC, -15 * ARCSEC]])
        )[0]
        components = [
            {"kind": "point", "flux": [1.0, 0, 0, 3.0], "ra_dec": point_position},
            {"kind": "gaussian_ring", "flux": [[[0.5, 0, 0, 0.5]], [[0.25, 0, 0, 0.25]]], "ra_dec": ring_position,
             "radius": 8 * ARCSEC, "fwhm": 3 * ARCSEC, "inclination": 0.5, "pa": 0.3},
            {"kind": "point", "flux": 7.0, "ra_dec": inverse_sin_project(PC[0], np.array([[500 * ARCSEC, 0.0]]))[0]},
        ]  # fmt: skip
        image = sky_model_image(components, l_axis, m_axis, PC[0])
        assert image.shape == (n, n)
        i_l, i_m = n // 2 - 40, n // 2 - 30  # (20'', -15'') -> pixel offsets (-40, -30)
        np.testing.assert_allclose(
            image[i_l, i_m], 2.0
        )  # Stokes I of the first point source
        assert np.isclose(
            image.sum() - 2.0, 0.5, atol=1e-9
        )  # the ring (t=0); the far point is off the grid
        second = sky_model_image(
            components, l_axis, m_axis, PC[0], time_index=1, correlation=3
        )
        np.testing.assert_allclose(second[i_l, i_m], 3.0)
        assert np.isclose(second.sum() - 3.0, 0.25, atol=1e-9)
        with pytest.raises(ValueError, match="phase_center_ra_dec.*got 40.0"):
            sky_model_image(components, l_axis, m_axis, [150.0, 40.0])
        # the ring peaks around its own centre
        l0, m0 = sin_project(PC[0], ring_position)
        ring_only = sky_model_image(components[1:2], l_axis, m_axis, PC[0])
        i_peak = np.unravel_index(np.argmax(ring_only), ring_only.shape)
        assert (
            abs(l_axis[i_peak[0]] - l0) < 12 * ARCSEC
            and abs(m_axis[i_peak[1]] - m0) < 12 * ARCSEC
        )


def test_the_point_sources_that_an_image_holds():
    """At their exact places with the flux of their pixels: no extended source, and none
    beside the image or behind it."""
    cell = 0.5 * ARCSEC
    axes = -cell * (np.arange(60) - 30), cell * (np.arange(50) - 25)
    rng = np.random.default_rng(4)
    places = inverse_sin_project(PC[0], cell * rng.uniform(-24, 24, (7, 2)))
    flux = rng.normal(size=(7, 3, 4))  # [source, channel, correlation]
    flux[..., 2] = flux[..., 1]
    components = [
        {"kind": "point", "flux": f, "ra_dec": place}
        for f, place in zip(flux, places, strict=True)
    ]
    moving = np.stack([places[1], places[0]])
    components[0] = {
        "kind": "point",
        "flux": np.stack([0 * flux[0], flux[0]]),
        "ra_dec": moving,
    }
    components += [
        {
            "kind": "gaussian",
            "flux": 1.0,
            "ra_dec": PC[0],
            "major": 3e-6,
            "minor": 2e-6,
        },
        {"kind": "point", "flux": 9.0, "ra_dec": PC[0] + [0.0, 1e-3]},
        {"kind": "point", "flux": 9.0, "ra_dec": [PC[0, 0] + np.pi, -PC[0, 1]]},
    ]
    drawing = (*axes, PC[0], "circular", ["V", "I"], 3)
    listed, ra_dec = drawn_point_sources(components, *drawing, time_index=1)
    np.testing.assert_allclose(ra_dec, places, rtol=0, atol=1e-15)
    rr, ll = flux[..., 0].T, flux[..., 3].T
    expected = 0.5 * np.stack([rr - ll, rr + ll], axis=1)  # [channel, V and I, source]
    np.testing.assert_allclose(listed, expected, rtol=0, atol=1e-15)
    points = [part for part in components if part["kind"] == "point"]
    cube = stokes_sky_model_cube(points, *drawing, time_index=1)
    np.testing.assert_allclose(cube.sum(axis=(2, 3)), listed.sum(axis=2), atol=1e-14)
    assert np.count_nonzero(cube[0, 0]) == 7
    nothing = drawn_point_sources(components[7:], *drawing)
    assert [x.shape for x in nothing] == [(3, 2, 0), (0, 2)]


class TestKernelInterface:
    def test_calculate_visibilities_accepts_components_only(self):
        uvw = np.array([[[300.0, 100.0, 30.0], [-600.0, 400.0, -20.0]]])
        kwargs = dict(
            antenna1=np.array([0, 0]), antenna2=np.array([1, 2]), frequency=np.array([1.0e9, 2.0e9]),
            polarization=["RR", "LL"], phase_center_ra_dec=PC, pointing_ra_dec=None,
            beam_model_map=np.zeros(3, dtype=int),
            packed_beam_models=[{"kind": "analytic", "func": "none", "dish_diameter": 25.0, "blockage_diameter": 0.0, "max_rad_1GHz": 1.0}],
            zenith_direction=np.broadcast_to([0.0, 0.0, 1.0], (1, 3, 3)),
            mueller_selection=np.array([0, 5, 10, 15]), implementation="numpy",
        )  # fmt: skip
        component = {
            "kind": "exponential_disk",
            "flux": [2.0, 0, 0, 1.0],
            "ra_dec": PC[0] + 1e-3,
            "scale_radius": 3e-4,
        }
        visibility = calculate_visibilities(
            uvw,
            point_source_flux=None,
            point_source_ra_dec=None,
            sky_components=[component],
            **kwargs,
        )
        assert visibility.shape == (1, 2, 2, 2)
        point = calculate_visibilities(
            uvw,
            point_source_flux=np.array([[[[2.0, 0, 0, 1.0]]]]),
            point_source_ra_dec=(PC + 1e-3)[None],
            **kwargs,
        )
        from astroviper.processing_functions.simulation.calculate_visibilities import (
            source_frame_uvw,
        )

        u, v, w = source_frame_uvw(uvw, kwargs["frequency"], PC, PC + 1e-3)
        response = component_uv_response(normalize_sky_component(component), u, v, w=w)
        np.testing.assert_allclose(visibility, point * response[..., None], rtol=1e-12)
        assert np.abs(response).min() < 0.99


class TestComplexCrossHandFluxes:
    """Circular polarisation with linear feeds (or linear polarisation with circular
    feeds) needs complex cross hands: XY = U + iV, YX = U - iV."""

    STOKES = np.array([2.0, 0.3, -0.4, 0.25])  # I, Q, U, V

    def linear_flux(self):
        i, q, u, v = self.STOKES
        return np.array([i + q, u + 1j * v, u - 1j * v, i - q])

    def test_components_keep_complex_fluxes(self):
        flux = self.linear_flux()
        component = normalize_sky_component(
            {"kind": "point", "flux": flux, "ra_dec": PC[0]}
        )
        assert component["flux"].dtype == np.complex128
        assert component["flux"].shape == (1, 1, 4)
        legacy = sky_components_from_arrays(
            "point", flux[None, None, None, :], PC[None, :, :]
        )
        assert legacy[0]["flux"].dtype == np.complex128

    @pytest.mark.parametrize("shape", [(4,), (3, 4), (2, 3, 4)])
    def test_the_stokes_parameters_of_a_source(self, shape):
        """They take the place of the flux, with the same axes."""
        stokes = np.arange(1.0, 7.0).reshape(2, 3, 1) * self.STOKES
        stokes = stokes[tuple([0] * (3 - len(shape)))]
        i, q, u, v = np.moveaxis(stokes, -1, 0)
        assert stokes.shape == shape
        for basis, flux in (
            ("linear", [i + q, u + 1j * v, u - 1j * v, i - q]),
            ("circular", [i + v, q + 1j * u, q - 1j * u, i - v]),
        ):
            of_stokes, of_flux = (
                normalize_sky_component(
                    {"kind": "point", "ra_dec": PC[0], **given}, 2, 3, "icrs", basis
                )
                for given in ({"stokes": stokes}, {"flux": np.stack(flux, axis=-1)})
            )
            assert of_stokes.keys() == of_flux.keys()
            np.testing.assert_array_equal(of_stokes["flux"], of_flux["flux"])

    @pytest.mark.parametrize(
        "given, basis, message",
        [
            ({}, "linear", "point component needs either 'flux'"),
            ({"flux": 1.0, "stokes": STOKES}, "linear", "either 'flux'"),
            (
                {"stokes": STOKES},
                None,
                "point stokes.*'linear' or 'circular'; got None",
            ),
            ({"stokes": 1.0}, "linear", r"four real values \[I, Q, U, V\]"),
            ({"stokes": STOKES[:2]}, "linear", r"shape \(2,\)"),
            ({"stokes": STOKES + 0j}, "circular", "got complex128"),
            ({"stokes": [np.nan, 0, 0, 0]}, "circular", "finite"),
        ],
    )
    def test_wrong_stokes_parameters(self, given, basis, message):
        with pytest.raises(ValueError, match=message):
            normalize_sky_component(
                {"kind": "point", "ra_dec": PC[0], **given}, polarization_basis=basis
            )

    @pytest.mark.parametrize("implementation", ["numpy", "cpp"])
    def test_visibilities_carry_the_cross_hands(self, implementation):
        """A source at the phase centre without a beam: every visibility equals the correlation flux."""
        kwargs = pf_kwargs(n_time=2, n_frequency=2)
        kwargs["polarization"] = ["XX", "XY", "YX", "YY"]
        flux = self.linear_flux()
        xds, _ = simulate_processing_set(
            **kwargs,
            point_source_flux=None,
            point_source_ra_dec=None,
            sky_components=[{"kind": "point", "stokes": self.STOKES, "ra_dec": PC[0]}],
            implementation=implementation,
        )
        visibility = xds.VISIBILITY.values  # [time, baseline, frequency, polarization]
        np.testing.assert_allclose(
            visibility, np.broadcast_to(flux, visibility.shape), atol=1e-12
        )
        # the legacy bulk arrays take the same complex fluxes
        bulk, _ = simulate_processing_set(
            **kwargs,
            point_source_flux=flux[None, None, None, :],
            point_source_ra_dec=PC[None, :, :],
            implementation=implementation,
        )
        np.testing.assert_allclose(bulk.VISIBILITY.values, visibility, atol=1e-14)

    def test_truth_image_stokes_planes(self):
        l_axis = (np.arange(16) - 8) * -2e-5
        m_axis = (np.arange(16) - 8) * 2e-5
        position = inverse_sin_project(PC[0], np.array([l_axis[5], m_axis[11]]))
        component = {"kind": "point", "flux": self.linear_flux(), "ra_dec": position}
        of_stokes = {"kind": "point", "stokes": self.STOKES, "ra_dec": position}
        planes, same = (
            stokes_sky_model_images(
                [given], l_axis, m_axis, PC[0], "linear", ["I", "Q", "U", "V"]
            )
            for given in (component, of_stokes)
        )
        np.testing.assert_array_equal(same, planes)
        assert planes.dtype == np.float64
        np.testing.assert_allclose(planes[:, 5, 11], self.STOKES, atol=1e-15)
        assert np.count_nonzero(planes) == 4
        gaussian = {**component, "kind": "gaussian", "major": 6e-5, "minor": 3e-5}
        np.testing.assert_allclose(
            stokes_sky_model_images([gaussian], l_axis, m_axis, PC[0], "linear", "QV"),
            self.STOKES[[1, 3], None, None]
            * sky_model_image([{**gaussian, "flux": 1.0}], l_axis, m_axis, PC[0]),
            atol=1e-15,
        )
        # the cross-hand correlation planes themselves are complex, the parallel hands real
        xy = sky_model_image([component], l_axis, m_axis, PC[0], correlation=1)
        assert xy.dtype == np.complex128
        assert xy[5, 11] == self.STOKES[2] + 1j * self.STOKES[3]
        assert (
            sky_model_image([component], l_axis, m_axis, PC[0], correlation=0).dtype
            == np.float64
        )
        assert sky_model_image([component], l_axis, m_axis, PC[0]).dtype == np.float64
        # circular feeds: RL = Q + iU
        i, q, u, v = self.STOKES
        circular = {"kind": "point", "ra_dec": position,
                    "flux": [i + v, q + 1j * u, q - 1j * u, i - v]}  # fmt: skip
        planes = stokes_sky_model_images(
            [circular], l_axis, m_axis, PC[0], "circular", ["I", "Q", "U", "V"]
        )
        np.testing.assert_allclose(planes[:, 5, 11], self.STOKES, atol=1e-15)

    def test_cube_has_the_flux_of_each_channel(self):
        """100 channels: they are added to the cube in more than one block."""
        spectrum = np.linspace(1.0, 3.0, 100)
        components = [
            {"kind": "gaussian", "flux": spectrum[:, None] * [1.0, 0, 0, 0.5], "ra_dec": PC[0],
             "major": 1e-4, "minor": 1e-4},
            {"kind": "point", "stokes": self.STOKES, "ra_dec": PC[0]},
        ]  # fmt: skip
        grid = -(np.arange(64) - 32) * 1e-5, (np.arange(70) - 35) * 1e-5, PC[0]
        cube = stokes_sky_model_cube(components, *grid, "linear", "IQUV", 100)
        truth = spectrum[:, None] * [0.75, 0.25, 0, 0] + self.STOKES
        np.testing.assert_allclose(cube.sum((2, 3)), truth, atol=1e-9)
        images = stokes_sky_model_images(
            components, *grid, "linear", "IQUV", frequency_index=70
        )
        np.testing.assert_allclose(cube[70], images, atol=1e-15)

    @pytest.mark.parametrize("size", [None, 0.1 * ARCSEC])
    def test_time_and_channel_of_a_moving_source(self, size):
        """All of its flux is in one pixel, also that of a Gaussian of a tenth of a pixel."""
        l_axis, m_axis = (np.arange(12) - 6) * -ARCSEC, (np.arange(10) - 5) * ARCSEC
        pixels = np.array([[2, 3], [9, 7]])  # at the two times
        lm = np.stack([l_axis[pixels[:, 0]], m_axis[pixels[:, 1]]], axis=-1)
        stokes = 1.0 + np.arange(24.0).reshape(2, 3, 4)  # [time, channel, (I, Q, U, V)]
        i, q, u, v = np.moveaxis(stokes, -1, 0)
        source = {
            "kind": "gaussian" if size else "point",
            "flux": np.stack([i + q, u + 1j * v, u - 1j * v, i - q], axis=-1),
            "ra_dec": inverse_sin_project(PC[0], lm),
            **({"major": size, "minor": size} if size else {}),
        }
        truth = np.zeros((3, 4, 12, 10))  # of the second time
        truth[:, :, 9, 7] = stokes[1]
        grid = [source], l_axis, m_axis, PC[0]
        at = {"time_index": 1, "frequency_index": 2}
        planes = stokes_sky_model_images(*grid, "linear", "IQUV", **at)
        cube = stokes_sky_model_cube(*grid, "linear", "IQUV", 3, time_index=1)
        total = total_stokes_flux([source], "linear", "IQUV", 3, time_index=1)
        for got, expected in [
            (sky_model_image(*grid, **at), truth[2, 0]),
            (planes, truth[2]),
            (cube, truth),
            (total, stokes[1]),
        ]:
            np.testing.assert_allclose(got, expected, atol=1e-9)

    def test_total_stokes_flux(self):
        """The total flux per channel and Stokes parameter of the components,
        the sum of the Stokes images they make without the pixelisation."""
        i, q, u, v = self.STOKES
        position = inverse_sin_project(PC[0], np.array([1e-4, -5e-5]))
        linear = {"kind": "point", "stokes": self.STOKES, "ra_dec": position}
        # a frequency dependent unpolarised Gaussian: I = 1, 2, 3 Jy over 3 channels
        gaussian = {
            "kind": "gaussian",
            "flux": [[1.0, 0, 0, 1.0], [2.0, 0, 0, 2.0], [3.0, 0, 0, 3.0]],
            "ra_dec": PC[0],
            "major": 5e-5,
            "minor": 3e-5,
            "pa": 0.4,
        }
        total = total_stokes_flux(
            [linear, gaussian], "linear", ["I", "Q", "U", "V"], n_frequency=3
        )
        np.testing.assert_allclose(
            total, [[i + 1, q, u, v], [i + 2, q, u, v], [i + 3, q, u, v]], atol=1e-12
        )
        # the Stokes images hold the same flux (the Gaussian is well inside them)
        l_axis = (np.arange(64) - 32) * -1e-5
        m_axis = (np.arange(64) - 32) * 1e-5
        planes = stokes_sky_model_images(
            [linear, gaussian], l_axis, m_axis, PC[0], "linear", ["I", "Q", "U", "V"],
            frequency_index=1,
        )  # fmt: skip
        np.testing.assert_allclose(planes.sum(axis=(1, 2)), total[1], rtol=1e-6)
        circular = {"kind": "point", "ra_dec": position,
                    "flux": [i + v, q + 1j * u, q - 1j * u, i - v]}  # fmt: skip
        np.testing.assert_allclose(
            total_stokes_flux([circular], "circular", ["V", "I"], n_frequency=2),
            [[v, i], [v, i]],
            atol=1e-12,
        )
        with pytest.raises(ValueError, match="unknown Stokes"):
            total_stokes_flux([circular], "circular", ["X"], n_frequency=1)
