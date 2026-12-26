"""Sky components of the simulator: one registry and one interface for every source kind.

A **sky component** is a dictionary::

    {"kind": "gaussian", "flux": 0.5, "ra_dec": [ra, dec], "major": 2e-5, "minor": 1e-5, "pa": 0.3}

with the keys

``kind``
    One of :data:`COMPONENT_KINDS` (``"point"``, ``"gaussian"``, ``"disk"``,
    ``"gaussian_ring"``, ``"m_ring"``, ``"crescent"``, ``"annulus"``,
    ``"exponential_disk"``, ``"tapered_power_law"``, ``"shapelet"``).
``flux``
    Integrated flux in Jy: a scalar (Stokes I, put into both parallel-hand
    correlations), ``[4]`` (the four instrumental correlations ``RR, RL, LR,
    LL`` or ``XX, XY, YX, YY``), ``[n_frequency | 1, 4]`` (a spectrum) or
    ``[n_time | 1, n_frequency | 1, 4]`` (time and frequency dependent).
    Linear feeds see ``XX = I + Q``, ``XY = U + iV``, ``YX = U - iV``,
    ``YY = I - Q``; circular feeds ``RR = I + V``, ``RL = Q + iU``,
    ``LR = Q - iU``, ``LL = I - V``: the cross hands are complex conjugates
    of each other
    (:func:`~astroviper.processing_functions.visibility_prediction.component_flux.as_correlation_flux`).
``stokes``
    In place of ``flux``: the Stokes parameters ``[I, Q, U, V]`` in Jy, with
    the same axes of the frequency and the time before them. The correlations
    of the data follow from them as above.
``ra_dec``
    Right ascension and declination in radians, ``[2]`` or ``[n_time | 1, 2]``
    (a moving source), or an :class:`astropy.coordinates.SkyCoord`.
shape parameters
    The kind's own parameters (table below); angles in radians or as astropy
    angle :class:`~astropy.units.Quantity` objects.  Missing optional
    parameters take their defaults.
``name``
    An optional label, for the report and for the error of a response.

===================  ==========================================================
kind                 shape parameters (required, *optional = default*)
===================  ==========================================================
point                (none)
gaussian             major, minor, *pa = 0* (FWHM diameters)
disk                 major, minor, *pa = 0*, *limb_darkening = 0*, *fwhm = 0*
gaussian_ring        radius, fwhm, *inclination = 0*, *pa = 0*
m_ring               radius, beta, *fwhm = 0*, *inclination = 0*, *pa = 0*
crescent             radius, inner_radius, offset, *pa = 0*, *floor = 0*, *fwhm = 0*
annulus              radius, inner_radius, *inclination = 0*, *pa = 0*, *fwhm = 0*
exponential_disk     scale_radius, *inclination = 0*, *pa = 0*
tapered_power_law    cutoff_radius, index, *inclination = 0*, *pa = 0*
shapelet             scale, coefficients, *pa = 0*
===================  ==========================================================

The frame of a component has its origin at the component and its axes ``l`` and
``m`` along the east and the north there.  Every kind has in this frame, for a
unit flux, an analytic visibility ``T(u, v, w)`` **including the w term**
(:func:`component_uv_response`) and a surface brightness
(:func:`component_image`).  Position angles are measured from the north at the
component through the east; inclinations are ``0`` face-on with the minor axis
``cos(inclination)`` times the major axis.

:func:`sky_model_image` draws a list of components in Jy/pixel.  Away from the
centre of an image, the north at a component is not parallel to ``+m`` and the
component is foreshortened; the image shows both, as the visibilities do
(:mod:`~astroviper.processing_functions.simulation.component_pixel_flux`).

The ``<kind>_source_flux / _ra_dec / _shape`` array parameters of the
simulator (point, Gaussian, disk and Gaussian-ring sources) remain supported
as a bulk interface and are converted with :func:`sky_components_from_arrays`;
:func:`normalize_sky_components` validates either form once, in the
distributed application, and the node tasks and processing functions consume
the normalised list.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from astroviper.processing_functions.visibility_prediction.component_flux import (
    as_correlation_flux,
    check_direction,
    normalize_flux,
    normalize_ra_dec,
)

REQUIRED = object()


@dataclass(frozen=True)
class ComponentKind:
    """Description of one component kind: its parameters and analytic functions."""

    name: str
    label: str
    parameters: dict[str, Any]  # parameter -> default (REQUIRED for mandatory ones)
    angle_parameters: frozenset
    uv_response: str | None  # "module:function" (imported lazily)
    image: str | None
    flux_profile: str | None

    def required(self):
        return [p for p, d in self.parameters.items() if d is REQUIRED]


_SIM = "astroviper.processing_functions.simulation."

COMPONENT_KINDS: dict[str, ComponentKind] = {
    kind.name: kind
    for kind in [
        ComponentKind("point", "point", {}, frozenset(), None, None, None),
        ComponentKind(
            "gaussian",
            "Gaussian",
            {"major": REQUIRED, "minor": REQUIRED, "pa": 0.0},
            frozenset({"major", "minor", "pa"}),
            _SIM + "gaussian_source:elliptical_gaussian_uv_response",
            _SIM + "gaussian_source:elliptical_gaussian_image",
            _SIM + "component_pixel_flux:gaussian_profile",
        ),
        ComponentKind(
            "disk",
            "limb-darkened disk",
            {"major": REQUIRED, "minor": REQUIRED, "pa": 0.0, "limb_darkening": 0.0, "fwhm": 0.0},
            frozenset({"major", "minor", "pa", "fwhm"}),
            _SIM + "limb_darkened_disk:limb_darkened_disk_uv_response",
            _SIM + "limb_darkened_disk:limb_darkened_disk_image",
            _SIM + "component_pixel_flux:disk_profile",
        ),
        ComponentKind(
            "gaussian_ring",
            "Gaussian ring",
            {"radius": REQUIRED, "fwhm": REQUIRED, "inclination": 0.0, "pa": 0.0},
            frozenset({"radius", "fwhm", "inclination", "pa"}),
            _SIM + "gaussian_ring:gaussian_ring_uv_response",
            _SIM + "gaussian_ring:gaussian_ring_image",
            _SIM + "component_pixel_flux:gaussian_ring_profile",
        ),
        ComponentKind(
            "m_ring",
            "m-ring",
            {"radius": REQUIRED, "beta": REQUIRED, "fwhm": 0.0, "inclination": 0.0, "pa": 0.0},
            frozenset({"radius", "fwhm", "inclination", "pa"}),
            _SIM + "m_ring:m_ring_uv_response",
            _SIM + "m_ring:m_ring_image",
            _SIM + "component_pixel_flux:m_ring_profile",
        ),
        ComponentKind(
            "crescent",
            "crescent",
            {"radius": REQUIRED, "inner_radius": REQUIRED, "offset": REQUIRED, "pa": 0.0, "floor": 0.0, "fwhm": 0.0},
            frozenset({"radius", "inner_radius", "offset", "pa", "fwhm"}),
            _SIM + "crescent:crescent_uv_response",
            _SIM + "crescent:crescent_image",
            _SIM + "component_pixel_flux:crescent_profile",
        ),
        ComponentKind(
            "annulus",
            "annulus",
            {"radius": REQUIRED, "inner_radius": REQUIRED, "inclination": 0.0, "pa": 0.0, "fwhm": 0.0},
            frozenset({"radius", "inner_radius", "inclination", "pa", "fwhm"}),
            _SIM + "annulus:annulus_uv_response",
            _SIM + "annulus:annulus_image",
            _SIM + "component_pixel_flux:annulus_profile",
        ),
        ComponentKind(
            "exponential_disk",
            "exponential disk",
            {"scale_radius": REQUIRED, "inclination": 0.0, "pa": 0.0},
            frozenset({"scale_radius", "inclination", "pa"}),
            _SIM + "exponential_disk:exponential_disk_uv_response",
            _SIM + "exponential_disk:exponential_disk_image",
            _SIM + "component_pixel_flux:exponential_disk_profile",
        ),
        ComponentKind(
            "tapered_power_law",
            "tapered power-law",
            {"cutoff_radius": REQUIRED, "index": REQUIRED, "inclination": 0.0, "pa": 0.0},
            frozenset({"cutoff_radius", "inclination", "pa"}),
            _SIM + "tapered_power_law:tapered_power_law_uv_response",
            _SIM + "tapered_power_law:tapered_power_law_image",
            _SIM + "component_pixel_flux:tapered_power_law_profile",
        ),
        ComponentKind(
            "shapelet",
            "shapelet",
            {"scale": REQUIRED, "coefficients": REQUIRED, "pa": 0.0},
            frozenset({"scale", "pa"}),
            _SIM + "shapelet:shapelet_uv_response",
            _SIM + "shapelet:shapelet_image",
            _SIM + "component_pixel_flux:shapelet_profile",
        ),
    ]
}  # fmt: skip

# columns of the ``<kind>_source_shape`` arrays
_SHAPE_COLUMNS = {
    "gaussian": ("major", "minor", "pa"),
    "disk": ("major", "minor", "pa"),
    "gaussian_ring": ("radius", "fwhm", "inclination", "pa"),
}


def _resolve(path: str):
    module_name, function_name = path.split(":")
    import importlib

    return getattr(importlib.import_module(module_name), function_name)


def _as_angle(value, name, kind):
    """Angle in radians from a float or an astropy angle Quantity (scalar or array)."""
    if hasattr(value, "unit"):
        import astropy.units as units

        try:
            value = value.to_value(units.rad)
        except units.UnitConversionError as error:
            raise ValueError(
                f"{kind} {name}: expected an angle, got {value.unit}."
            ) from error
    array = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{kind} {name} must be finite; got {array}.")
    return float(array) if array.ndim == 0 else array


def _flux_from_stokes(stokes, kind, polarization_basis):
    """The correlations of the data, [..., 4], for the Stokes parameters [..., 4]."""
    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        CIRCULAR_STOKES_TO_CORR,
        LINEAR_STOKES_TO_CORR,
    )

    of_basis = {"linear": LINEAR_STOKES_TO_CORR, "circular": CIRCULAR_STOKES_TO_CORR}
    if polarization_basis not in of_basis:
        raise ValueError(
            f"{kind} stokes becomes the correlations of the data: polarization_basis must "
            f"be 'linear' or 'circular'; got {polarization_basis!r}."
        )
    stokes = np.asarray(stokes)
    if stokes.ndim == 0 or stokes.shape[-1] != 4 or np.iscomplexobj(stokes):
        raise ValueError(
            f"{kind} stokes must have the four real values [I, Q, U, V] on its last axis; "
            f"got {stokes.dtype} of shape {stokes.shape}."
        )
    return stokes @ of_basis[polarization_basis].T


def normalize_sky_component(
    component,
    n_time=None,
    n_frequency=None,
    direction_frame="icrs",
    polarization_basis=None,
):
    """Validate one component dictionary and return it in canonical form.

    Parameters
    ----------
    component : dict
        ``{"kind", "flux" or "stokes", "ra_dec", <shape parameters>, ["name"]}``
        (module docstring).
    n_time, n_frequency : int, optional
        Simulated axis lengths the flux / position arrays must be compatible with.
    direction_frame : str
        Frame of ``ra_dec`` (``SkyCoord`` inputs are transformed to it).
    polarization_basis : {"linear", "circular"} or None
        Correlations of the data (:func:`polarization_basis_of`), which a component
        with ``stokes`` needs.

    Returns
    -------
    dict
        ``kind`` (str), ``flux`` (``[n_time|1, n_frequency|1, 4]``, float64
        or complex128 when the cross hands are complex),
        ``ra_dec`` (float64 ``[n_time|1, 2]``), every shape parameter of the
        kind as a float / array, and ``name``.

    Raises
    ------
    TypeError
        The component is not a dictionary.
    ValueError
        A key is missing or unknown, ``flux`` and ``stokes`` are both given, or a value
        has a wrong shape or is not possible: not finite, a size that is negative or not
        below 1 radian, a declination beyond ``pi / 2``, cross hands that are not complex
        conjugates.
    """
    if not isinstance(component, dict):
        raise TypeError(
            f"a sky component must be a dict; got {type(component).__name__}."
        )
    try:
        kind_name = component["kind"]
    except KeyError as error:
        raise ValueError("a sky component needs a 'kind'.") from error
    if kind_name not in COMPONENT_KINDS:
        raise ValueError(
            f"unknown sky component kind {kind_name!r}; expected one of {sorted(COMPONENT_KINDS)}."
        )
    kind = COMPONENT_KINDS[kind_name]
    allowed = {"kind", "flux", "stokes", "ra_dec", "name", *kind.parameters}
    unknown = set(component) - allowed
    if unknown:
        raise ValueError(
            f"{kind_name} component has unknown parameter(s) {sorted(unknown)}; "
            f"allowed: {sorted(allowed)}."
        )
    if ("flux" in component) == ("stokes" in component):
        raise ValueError(
            f"{kind_name} component needs either 'flux', a scalar or the correlations of the "
            "data, or 'stokes', [I, Q, U, V]."
        )
    missing = [p for p in ("ra_dec", *kind.required()) if p not in component]
    if missing:
        raise ValueError(f"{kind_name} component is missing {missing}.")

    flux = component.get("flux")
    if "stokes" in component:
        flux = _flux_from_stokes(component["stokes"], kind_name, polarization_basis)
    out = {"kind": kind_name, "name": component.get("name")}
    out["flux"] = normalize_flux(flux, kind_name, n_time, n_frequency)
    out["ra_dec"] = normalize_ra_dec(
        component["ra_dec"], kind_name, n_time, direction_frame
    )
    for parameter, default in kind.parameters.items():
        value = component.get(parameter, default)
        if parameter in kind.angle_parameters:
            value = _as_angle(value, parameter, kind_name)
            if parameter not in ("pa", "inclination"):
                if np.min(value) < 0:
                    raise ValueError(
                        f"{kind_name} {parameter} must be non-negative; got {value}."
                    )
                if np.max(value) >= 1:
                    raise ValueError(
                        f"{kind_name} {parameter} must be below 1 (sizes are in radians); "
                        f"got {value}."
                    )
            if parameter == "scale":
                value = np.atleast_1d(value)
            elif np.ndim(value) != 0:
                raise ValueError(f"{kind_name} {parameter} must be a scalar angle.")
        elif parameter == "beta":
            value = np.atleast_1d(np.asarray(value, dtype=np.complex128)).ravel()
        elif parameter == "coefficients":
            value = np.atleast_2d(np.asarray(value, dtype=np.float64))
        else:
            value = float(value)
        out[parameter] = value
    if (
        kind.uv_response is not None
    ):  # let the analytic function validate its own ranges
        _resolve(kind.uv_response)(np.zeros(1), np.zeros(1), **_shape_parameters(out))
    return out


def normalize_sky_components(
    components,
    n_time=None,
    n_frequency=None,
    direction_frame="icrs",
    polarization_basis=None,
):
    """Validate a list of component dictionaries (see :func:`normalize_sky_component`)."""
    if components is None:
        return []
    if isinstance(components, dict):
        components = [components]
    return [
        normalize_sky_component(
            component, n_time, n_frequency, direction_frame, polarization_basis
        )
        for component in components
    ]


def sky_components_from_point_source_list(img_xds, image_data_group_name="model"):
    """The listed point sources of a sky model as sky components.

    They can be the ``sky_components`` of another run of the imager with ``beam_models``,
    which subtracts them from the data, or sources of the simulator.

    Parameters
    ----------
    img_xds : xarray.Dataset
        Image with a list of point sources
        (:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`),
        with one time.
    image_data_group_name : str, optional
        Data group of the sky model.

    Returns
    -------
    list of dict
        One component of the kind ``"point"`` for each place, by right ascension and
        declination: ``stokes``, ``[n_frequency, 4]`` in Jy with Q and U relative to north,
        for the channels of the image (0 where the source is not in the list of the
        channel), and ``ra_dec`` in the frame of the image. Empty without a list.

    Raises
    ------
    ValueError
        For an image with more than one time, or a source that is not finite.
    """
    from astroviper.processing_functions.visibility_prediction.point_source_list import (
        point_sources_of_channel,
    )

    if img_xds.sizes["time"] != 1:
        raise ValueError(
            "Known sources are the same at all times: the image must have one time, got "
            f"{img_xds.sizes['time']}."
        )
    n_frequency = img_xds.sizes["frequency"]
    of_channels = [
        point_sources_of_channel(img_xds, (0, channel), image_data_group_name)
        for channel in range(n_frequency)
    ]
    places, place_of_source = np.unique(
        np.concatenate([sources.ra_dec for sources in of_channels]),
        axis=0,
        return_inverse=True,
    )
    channel_of_source = np.repeat(
        np.arange(n_frequency), [len(sources.flux) for sources in of_channels]
    )
    stokes = np.zeros((len(places), n_frequency, 4))
    np.add.at(
        stokes,
        (np.ravel(place_of_source), channel_of_source),
        np.concatenate([sources.flux for sources in of_channels]),
    )
    return [
        {"kind": "point", "stokes": of_place, "ra_dec": place}
        for of_place, place in zip(stokes, places, strict=True)
    ]


def _shape_parameters(component):
    kind = COMPONENT_KINDS[component["kind"]]
    return {p: component[p] for p in kind.parameters}


def component_uv_response(component, u, v, w=0.0):
    """Unit-flux analytic visibility ``T(u, v, w)`` of a (normalised) component in its own frame.

    ``u, v, w`` in wavelengths, rotated into the frame of the component
    (:func:`~astroviper.processing_functions.simulation.calculate_visibilities.source_frame_uvw`).
    A point source returns ones.  ``ValueError`` if the response of a baseline
    cannot be calculated.
    """
    kind = COMPONENT_KINDS[component["kind"]]
    if kind.uv_response is None:
        return np.ones(np.broadcast(u, v, w).shape)
    try:
        return _resolve(kind.uv_response)(u, v, w=w, **_shape_parameters(component))
    except ValueError as error:
        raise ValueError(
            f"{kind.name} component (name: {component.get('name')}): {error} If the phases are "
            "too large, a smaller component, shorter baselines or a blur (fwhm) helps."
        ) from error


def component_radius(component):
    """Radius (rad) about its centre that holds the flux of a normalised component."""
    kind = COMPONENT_KINDS[component["kind"]]
    if kind.flux_profile is None:
        return 0.0
    # As narrow as it is: the scale of a pixel of 0.2 micro-arcseconds.
    profiles = _resolve(kind.flux_profile)(
        **_shape_parameters(component), smallest=1e-12
    )
    return max(profile.support + np.hypot(*profile.centre) for profile in profiles)


def component_image(component, l, m):  # noqa: E741
    """Unit-flux surface brightness of a (normalised) extended component, per ``dl dm``.

    ``l, m`` are offsets (radians) from the centre in the frame of the component
    (module docstring).  :func:`sky_model_image` integrates the brightness over
    the pixels of an image.  Point sources have no surface brightness
    (``ValueError``).
    """
    kind = COMPONENT_KINDS[component["kind"]]
    if kind.image is None:
        raise ValueError(
            "a point source has no surface brightness; see sky_model_image."
        )
    return _resolve(kind.image)(l, m, **_shape_parameters(component))


def _component_tiles(components, l_axis, m_axis, phase_center_ra_dec, time_index):
    """Images of normalised components of unit flux, tile by tile.

    Yields ``(component, tile, flux)``: the slices of a part of the image and the
    flux in its pixels.  The tiles of a component can overlap: add them.
    """
    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        calculate_uvw_rotation,
        sin_project,
    )
    from astroviper.processing_functions.simulation.component_pixel_flux import (
        pixel_flux,
        pixel_sides,
    )
    from astroviper.processing_functions.visibility_prediction.point_source_list import (
        nearest_pixels,
    )

    l_axis, m_axis = (np.asarray(a, dtype=np.float64) for a in (l_axis, m_axis))
    phase_center = np.asarray(phase_center_ra_dec, dtype=np.float64).reshape(2)
    check_direction(phase_center, "phase_center_ra_dec")
    sides = pixel_sides(l_axis, "l_axis"), pixel_sides(m_axis, "m_axis")
    smallest_step = min(abs(axis[1] - axis[0]) for axis in (l_axis, m_axis))
    for component in components:
        ra_dec = _at_time(component["ra_dec"], time_index)
        rotation, _ = calculate_uvw_rotation(phase_center, ra_dec)
        kind = COMPONENT_KINDS[component["kind"]]
        if kind.flux_profile is None:
            # The direction cosine n of a source that is behind the image is negative.
            place = sin_project(phase_center, ra_dec)
            (pixel,), (is_inside,) = nearest_pixels(l_axis, m_axis, place[None])
            if is_inside and rotation[2, 2] > 0:
                yield component, tuple(slice(i, i + 1) for i in pixel), np.ones((1, 1))
            continue
        profiles = _resolve(kind.flux_profile)(
            **_shape_parameters(component), smallest=1e-6 * smallest_step
        )
        for tile, flux in pixel_flux(profiles, rotation, *sides):
            yield component, tile, flux


def _at_time(values, time_index):
    """The part of the flux or the direction of a component at a time; an axis of length 1
    holds for all."""
    return values[time_index if values.shape[0] > 1 else 0]


def _correlation_row(component, time_index, frequency_index):
    """The four correlations of a normalised component at one time and channel."""
    flux = component["flux"]
    return flux[
        time_index if flux.shape[0] > 1 else 0,
        frequency_index if flux.shape[1] > 1 else 0,
    ]


def component_flux(component, time_index=0, frequency_index=0, correlation=None):
    """Flux of a normalised component at one time / channel: Stokes I (``(c0 + c3) / 2``) or one correlation."""
    row = _correlation_row(component, time_index, frequency_index)
    if correlation is None:
        return np.real(0.5 * (row[0] + row[3]))
    return row[int(correlation)]


def sky_model_image(
    components,
    l_axis,
    m_axis,
    phase_center_ra_dec,
    time_index=0,
    frequency_index=0,
    correlation=None,
):
    """Rasterise a component list on a SIN-projected grid, in Jy/pixel.

    The value of a pixel is the integral of the brightness over the pixel, so
    the sum over an image that holds the components is their flux, however
    small they are.  The Fourier transform of the image is the visibility of
    the components for ``w = 0`` times ``sinc(u dl) sinc(v dm)``, the
    transform of a pixel.

    Parameters
    ----------
    components : list of dict
        Sky components (normalised or not; see :func:`normalize_sky_components`), with
        ``flux``: ``stokes`` needs the correlations of the data.
    l_axis, m_axis : numpy.ndarray, [n_l], [n_m], radians
        Regular direction-cosine axes of the image (the ``l`` and ``m``
        coordinates of an AstroVIPER image, ``l`` increasing to the east).
    phase_center_ra_dec : array_like, [2], radians
        Direction of the tangent point of the grid.
    time_index, frequency_index : int
        Which time / channel of time- or frequency-dependent fluxes and positions.
    correlation : int, optional
        Instrumental correlation (0..3) to rasterise; ``None`` gives Stokes I.

    Returns
    -------
    numpy.ndarray, [n_l, n_m]
        Point sources are added to the nearest pixel.  What is outside the
        image or more than 90 degrees from its centre is not drawn.  No
        primary beam is applied.  Real, except for a cross-hand correlation
        of components with complex fluxes, which is complex.

    Raises
    ------
    ValueError
        An axis is not regular, or a component cannot be drawn
        (:func:`~astroviper.processing_functions.simulation.component_pixel_flux.pixel_flux`).
    """
    components = normalize_sky_components(components)
    # only a cross hand of complex fluxes (XY = U + iV, ...) makes a complex plane
    complex_plane = correlation in (1, 2) and any(
        np.iscomplexobj(component["flux"]) for component in components
    )
    image = np.zeros(
        (len(l_axis), len(m_axis)),
        dtype=np.complex128 if complex_plane else np.float64,
    )
    for component, tile, share in _component_tiles(
        components, l_axis, m_axis, phase_center_ra_dec, time_index
    ):
        flux = component_flux(component, time_index, frequency_index, correlation)
        image[tile] += (flux if complex_plane else np.real(flux)) * share
    return image


# Coefficients of the four instrumental correlations ([XX, XY, YX, YY] or
# [RR, RL, LR, LL], the order of a component's flux vector) that make each
# Stokes parameter: I = (XX + YY)/2, Q = (XX - YY)/2, U = (XY + YX)/2,
# V = (XY - YX)/(2i) for linear feeds; I = (RR + LL)/2, V = (RR - LL)/2,
# Q = (RL + LR)/2, U = (RL - LR)/(2i) for circular feeds.
_STOKES_FROM_CORRELATIONS = {
    "linear": {
        "I": (0.5, 0, 0, 0.5),
        "Q": (0.5, 0, 0, -0.5),
        "U": (0, 0.5, 0.5, 0),
        "V": (0, -0.5j, 0.5j, 0),
    },
    "circular": {
        "I": (0.5, 0, 0, 0.5),
        "Q": (0, 0.5, 0.5, 0),
        "U": (0, -0.5j, 0.5j, 0),
        "V": (0.5, 0, 0, -0.5),
    },
}


def _stokes_from_correlations(polarization_basis, stokes):
    """Matrix ``[n_stokes, 4]`` from the instrumental correlations to the ``stokes`` parameters."""
    table = _STOKES_FROM_CORRELATIONS[polarization_basis]
    stokes = [str(label).upper() for label in stokes]
    unknown = [label for label in stokes if label not in table]
    if unknown:
        raise ValueError(
            f"unknown Stokes parameters {unknown}; expected a subset of I, Q, U, V."
        )
    return np.array([table[label] for label in stokes]).reshape(-1, 4)


def polarization_basis_of(polarization):
    """``"linear"`` for ``XX/XY/YX/YY`` labels, ``"circular"`` for ``RR/RL/LR/LL``."""
    labels = {str(label).upper() for label in polarization}
    if labels and labels <= {"XX", "XY", "YX", "YY"}:
        return "linear"
    if labels and labels <= {"RR", "RL", "LR", "LL"}:
        return "circular"
    raise ValueError(
        f"polarization labels {sorted(labels)} are not one instrumental basis."
    )


def stokes_of_correlations(polarization):
    """The Stokes parameters that a set of correlations holds.

    Parameters
    ----------
    polarization : iterable of str
        ``XX``, ``XY``, ... or ``RR``, ``RL``, ...

    Returns
    -------
    list of str or None
        All four for the four correlations, ``["I", "Q"]`` for ``XX`` and ``YY``, ``["I",
        "V"]`` for ``RR`` and ``LL``; ``None`` where Stokes I cannot be formed.
    """
    labels = {str(label).upper() for label in polarization}
    if labels >= {"XX", "XY", "YX", "YY"} or labels >= {"RR", "RL", "LR", "LL"}:
        return ["I", "Q", "U", "V"]
    if labels >= {"XX", "YY"}:
        return ["I", "Q"]
    if labels >= {"RR", "LL"}:
        return ["I", "V"]
    return None


def stokes_sky_model_images(
    components,
    l_axis,
    m_axis,
    phase_center_ra_dec,
    polarization_basis,
    stokes,
    time_index=0,
    frequency_index=0,
):
    """Rasterise a component list into the Stokes planes of one channel, in Jy/pixel.

    The images are those of :func:`sky_model_image`, with the flux of each
    component in each Stokes parameter: linear feeds ``I = (XX + YY)/2``,
    ``Q = (XX - YY)/2``, ``U = (XY + YX)/2``, ``V = (XY - YX)/(2i)``; circular
    feeds ``I = (RR + LL)/2``, ``V = (RR - LL)/2``, ``Q = (RL + LR)/2``,
    ``U = (RL - LR)/(2i)``.  ``V`` for linear feeds and ``U`` for circular
    feeds need complex cross hands
    (:func:`~astroviper.processing_functions.visibility_prediction.component_flux.as_correlation_flux`).

    Parameters
    ----------
    components, l_axis, m_axis, phase_center_ra_dec, time_index, frequency_index
        As for :func:`sky_model_image`, which also has the errors. A component can have
        ``stokes``.
    polarization_basis : str
        ``"linear"`` or ``"circular"`` (:func:`polarization_basis_of`).
    stokes : list of str
        Stokes parameters to produce, a subset of ``["I", "Q", "U", "V"]``.

    Returns
    -------
    numpy.ndarray, [n_stokes, n_l, n_m]
    """
    channel = slice_sky_components(
        normalize_sky_components(components, polarization_basis=polarization_basis),
        slice(None),
        [frequency_index],
    )
    return stokes_sky_model_cube(
        channel,
        l_axis,
        m_axis,
        phase_center_ra_dec,
        polarization_basis,
        stokes,
        n_frequency=1,
        time_index=time_index,
    )[0]


def stokes_sky_model_cube(
    components,
    l_axis,
    m_axis,
    phase_center_ra_dec,
    polarization_basis,
    stokes,
    n_frequency,
    time_index=0,
):
    """Rasterise a component list into the Stokes planes of all channels, in Jy/pixel.

    The planes are those of :func:`stokes_sky_model_images`.  Each component is
    drawn once and added to every channel with its flux there.

    Parameters
    ----------
    components, l_axis, m_axis, phase_center_ra_dec, time_index
        As for :func:`stokes_sky_model_images`.
    polarization_basis, stokes
        As for :func:`stokes_sky_model_images`.
    n_frequency : int
        Number of channels; frequency independent fluxes are broadcast.

    Returns
    -------
    numpy.ndarray, [n_frequency, n_stokes, n_l, n_m]
    """
    matrix = _stokes_from_correlations(polarization_basis, stokes)
    cube = np.zeros((n_frequency, len(matrix), len(l_axis), len(m_axis)))
    for component, tile, share in _component_tiles(
        normalize_sky_components(
            components, n_frequency=n_frequency, polarization_basis=polarization_basis
        ),
        l_axis,
        m_axis,
        phase_center_ra_dec,
        time_index,
    ):
        flux = np.real(_at_time(component["flux"], time_index) @ matrix.T)
        flux = np.broadcast_to(flux, cube.shape[:2])
        n_block = max(1, 2**18 // share.size)  # channels at a time: 2 MB
        for i in np.flatnonzero(flux.any(axis=0)):
            for start in range(0, n_frequency, n_block):
                block = slice(start, start + n_block)
                cube[(block, i, *tile)] += flux[block, i, None, None] * share
    return cube


def drawn_point_sources(
    components,
    l_axis,
    m_axis,
    phase_center_ra_dec,
    polarization_basis,
    stokes,
    n_frequency,
    time_index=0,
):
    """The point sources that :func:`stokes_sky_model_cube` adds to pixels, at their exact
    places.

    Parameters
    ----------
    components, l_axis, m_axis, phase_center_ra_dec, time_index
        As for :func:`sky_model_image`.
    polarization_basis, stokes
        As for :func:`stokes_sky_model_images`.
    n_frequency : int
        Number of channels; frequency independent fluxes are broadcast.

    Returns
    -------
    flux : numpy.ndarray, [n_frequency, n_stokes, n_source], Jy
        What the pixels have of each source.
    ra_dec : numpy.ndarray, [n_source, 2], rad
        Right ascension and declination.
    """
    matrix = _stokes_from_correlations(polarization_basis, stokes)
    points = [
        component
        for component in normalize_sky_components(
            components, n_frequency=n_frequency, polarization_basis=polarization_basis
        )
        if component["kind"] == "point"
    ]
    drawn = [
        component
        for component, _, _ in _component_tiles(
            points, l_axis, m_axis, phase_center_ra_dec, time_index
        )
    ]
    flux = np.empty((n_frequency, len(matrix), len(drawn)))
    for index, component in enumerate(drawn):
        flux[:, :, index] = np.real(_at_time(component["flux"], time_index) @ matrix.T)
    places = [_at_time(component["ra_dec"], time_index) for component in drawn]
    return flux, np.reshape(places, (-1, 2))


def total_stokes_flux(
    components, polarization_basis, stokes, n_frequency, time_index=0
):
    """Total flux of a component list per channel and Stokes parameter, ``[n_frequency, n_stokes]`` in Jy.

    The sum over the components of their fluxes, combined into Stokes
    parameters as in :func:`stokes_sky_model_images` (the flux of the image
    those make, without its pixelisation). No primary beam is applied.

    Parameters
    ----------
    components : list of dict
        Sky components (normalised or not; see :func:`normalize_sky_components`).
    polarization_basis : str
        ``"linear"`` or ``"circular"`` (:func:`polarization_basis_of`).
    stokes : list of str
        Stokes parameters, a subset of ``["I", "Q", "U", "V"]``.
    n_frequency : int
        Number of channels; frequency independent fluxes are broadcast.
    time_index : int, optional
        Which time of time dependent fluxes. Default 0.

    Returns
    -------
    numpy.ndarray, [n_frequency, n_stokes]
    """
    matrix = _stokes_from_correlations(polarization_basis, stokes)
    total = np.zeros((n_frequency, len(matrix)), dtype=np.float64)
    for component in normalize_sky_components(
        components, polarization_basis=polarization_basis
    ):
        total += np.real(_at_time(component["flux"], time_index) @ matrix.T)
    return total


def sky_components_from_arrays(kind, flux, ra_dec, shape=None, limb_darkening=None):
    """Convert the bulk ``<kind>_source_flux / _ra_dec / _shape`` arrays into component dicts.

    Parameters
    ----------
    kind : {"point", "gaussian", "disk", "gaussian_ring"}
    flux : array_like, [n_source, n_time | 1, n_frequency | 1, 4]
    ra_dec : array_like, [n_time | 1, n_source, 2]
    shape : array_like, [n_source, n_columns], optional
        ``[major, minor, pa]`` (gaussian, disk) or ``[radius, fwhm, inclination, pa]``
        (gaussian_ring).
    limb_darkening : array_like, [n_source], optional
        Disk limb-darkening exponents (default 0).

    Returns
    -------
    list of dict (not yet normalised).
    """
    flux = as_correlation_flux(flux, f"{kind}_source_flux")
    ra_dec = np.asarray(ra_dec, dtype=np.float64)
    if flux.ndim != 4 or ra_dec.ndim != 3 or flux.shape[0] != ra_dec.shape[1]:
        raise ValueError(
            f"{kind}_source_flux must be [n_source, n_time|1, n_frequency|1, 4] and "
            f"{kind}_source_ra_dec [n_time|1, n_source, 2]; got {flux.shape} and {ra_dec.shape}."
        )
    n_source = flux.shape[0]
    components = []
    for i_source in range(n_source):
        component = {
            "kind": kind,
            "flux": flux[i_source],
            "ra_dec": ra_dec[:, i_source, :],
        }
        if kind in _SHAPE_COLUMNS:
            columns = _SHAPE_COLUMNS[kind]
            shape_array = np.asarray(shape, dtype=np.float64)
            if shape_array.shape != (n_source, len(columns)):
                raise ValueError(
                    f"{kind}_source_shape must have shape [n_source, {len(columns)}]; got {shape_array.shape}."
                )
            component.update(zip(columns, shape_array[i_source], strict=True))
            if kind == "disk" and limb_darkening is not None:
                component["limb_darkening"] = float(
                    np.asarray(limb_darkening, dtype=np.float64)[i_source]
                )
        components.append(component)
    return components


def slice_axis(array, axis, index):
    """``array`` cut along ``axis``; an axis of length 1 broadcasts and stays."""
    if array is None or array.shape[axis] == 1:
        return array
    return array[(slice(None),) * axis + (index,)]


def slice_sky_components(components, time_slice, frequency_slice):
    """Cut the time / frequency axes of normalised components to one chunk (:func:`slice_axis`)."""
    return [
        {
            **component,
            "flux": slice_axis(
                slice_axis(component["flux"], 0, time_slice), 1, frequency_slice
            ),
            "ra_dec": slice_axis(component["ra_dec"], 0, time_slice),
        }
        for component in components
    ]


def describe_sky_components(components):
    """``"3 point source(s), 1 m-ring source(s)"`` for the MSv4 description."""
    counts: dict[str, int] = {}
    for component in components:
        counts[component["kind"]] = counts.get(component["kind"], 0) + 1
    return ", ".join(
        f"{count} {COMPONENT_KINDS[kind].label} source(s)"
        for kind, count in counts.items()
    )
