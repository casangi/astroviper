"""Visibilities of point sources and of analytic extended components.

Point sources go through the direct sum of
:mod:`~astroviper.processing_functions.visibility_prediction.point_source_visibilities`,
which has the equation: every antenna has its own Jones matrix, pointing and
parallactic angle, and the w term is exact.

Extended sources (Gaussians, limb-darkened disks, Gaussian rings, m-rings,
crescents, annuli, exponential disks, tapered power laws and shapelets -- the
kinds of :mod:`~astroviper.processing_functions.simulation.sky_components`)
are point sources whose visibilities are multiplied by the analytic
visibility ``T(u', v', w')`` of their unit-flux sky profile
(:func:`~astroviper.processing_functions.simulation.sky_components.component_uv_response`).
The point-source kernel supplies the phase of the component centre, with its w
term; the response is evaluated at the baseline coordinates **rotated into the
frame of the component** (:func:`source_frame_uvw`, so ``(u', v', w')`` are
relative to the component centre) and **includes the w term** of the extended
structure through the paraxial expansion ``w' (n' - 1) ~ -w' r'^2 / 2``.
Neither approximation of the tangent-plane treatment (phase-centre ``(u, v)``,
no w) is made; what remains is second order in the component size
(``pi w' theta^4 / 4`` and ``theta^2 / 2``, negligible below a degree).  The
antenna beams are sampled at the source centre (valid for sources much smaller
than the primary beam).
"""

from __future__ import annotations

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.jones_beams import (
    check_beam_model_map,
    check_receptors,
    mueller_elements,
)
from astroviper.processing_functions.coordinates.calculate_parallactic_angles import (
    calculate_elevations,
    calculate_parallactic_angles,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    calculate_uvw_rotation,
)
from astroviper.processing_functions.visibility_prediction.component_flux import (
    as_correlation_flux,
)
from astroviper.processing_functions.visibility_prediction.point_source_visibilities import (
    calculate_visibilities_numpy,
)
from astroviper.utils.polarization_labels import (
    polarization_basis,
    polarization_index,
)


def source_frame_uvw(uvw, frequency, phase_center_ra_dec, source_ra_dec):
    """Baseline coordinates in wavelengths, rotated into the frame of a source.

    The phase-centre ``uvw`` (``w`` towards the phase centre) are rotated so
    that ``w'`` points at the source: ``uvw' = uvw @ R`` with the rotation of
    :func:`~astroviper.processing_functions.coordinates.coordinate_transforms.calculate_uvw_rotation`.
    For a source at the phase centre the rotation is the identity.

    Parameters
    ----------
    uvw : np.ndarray, [n_time, n_baseline, 3], metres
    frequency : np.ndarray, [n_frequency], Hz
    phase_center_ra_dec : np.ndarray, [n_time | 1, 2], radians
    source_ra_dec : np.ndarray, [n_time | 1, 2], radians

    Returns
    -------
    u, v, w : np.ndarray, [n_time, n_baseline, n_frequency], wavelengths
    """
    uvw = np.asarray(uvw, dtype=np.float64)
    inverse_wavelength = np.asarray(frequency, dtype=np.float64) / SPEED_OF_LIGHT
    of_times = (uvw.shape[0], 2)
    phase_center = np.asarray(phase_center_ra_dec, dtype=np.float64).reshape(-1, 2)
    source = np.asarray(source_ra_dec, dtype=np.float64).reshape(-1, 2)
    phase_center = np.broadcast_to(phase_center, of_times)
    source = np.broadcast_to(source, of_times)
    rotated = np.empty_like(uvw)
    for i_time in range(uvw.shape[0]):
        rotation, _ = calculate_uvw_rotation(phase_center[i_time], source[i_time])
        rotated[i_time] = uvw[i_time] @ rotation
    u = rotated[:, :, 0, None] * inverse_wavelength
    v = rotated[:, :, 1, None] * inverse_wavelength
    w = rotated[:, :, 2, None] * inverse_wavelength
    return u, v, w


def calculate_visibilities(
    uvw: np.ndarray,
    antenna1: np.ndarray,
    antenna2: np.ndarray,
    frequency: np.ndarray,
    polarization: list[str],
    point_source_flux: np.ndarray,
    point_source_ra_dec: np.ndarray,
    phase_center_ra_dec: np.ndarray,
    pointing_ra_dec: np.ndarray | None,
    beam_model_map: np.ndarray,
    packed_beam_models: list[dict],
    zenith_direction: np.ndarray,
    mueller_selection: np.ndarray,
    antenna_receptor_angle: np.ndarray | None = None,
    processing_function_threads: int = 1,
    implementation: str = "cpp",
    gaussian_source_flux: np.ndarray | None = None,
    gaussian_source_ra_dec: np.ndarray | None = None,
    gaussian_source_shape: np.ndarray | None = None,
    disk_source_flux: np.ndarray | None = None,
    disk_source_ra_dec: np.ndarray | None = None,
    disk_source_shape: np.ndarray | None = None,
    disk_source_limb_darkening: np.ndarray | None = None,
    gaussian_ring_source_flux: np.ndarray | None = None,
    gaussian_ring_source_ra_dec: np.ndarray | None = None,
    gaussian_ring_source_shape: np.ndarray | None = None,
    sky_components: list | None = None,
) -> np.ndarray:
    """Simulate the visibilities of point sources and analytic extended components for one in-memory chunk.

    Parameters
    ----------
    uvw : np.ndarray, [n_time, n_baseline, 3], metres
    antenna1, antenna2 : np.ndarray, [n_baseline] int
    frequency : np.ndarray, [n_frequency], Hz
    polarization : list of str
        Correlations of the output, from ``RR, RL, LR, LL`` or ``XX, XY, YX, YY``.
    point_source_flux : np.ndarray, [n_source, n_time | 1, n_frequency | 1, 4], Jy, or None
        Flux of each point source in the four instrumental correlations, with Q
        and U relative to north at the source (``None``: no bulk point sources;
        give sources through ``sky_components``).
    point_source_ra_dec : np.ndarray, [n_time | 1, n_source, 2], radians, or None
    phase_center_ra_dec : np.ndarray, [n_time | 1, 2], radians
    pointing_ra_dec : np.ndarray, [n_time | 1, n_antenna | 1, 2], radians, or None
        Antenna pointing directions; ``None`` means every antenna points at the
        phase centre.
    beam_model_map : np.ndarray, [n_antenna] int
        Index into ``packed_beam_models`` for each antenna.
    packed_beam_models : list of dict
        From :func:`~astroviper.processing_functions.antenna_beams.jones_beams.pack_beam_models`,
        for ``frequency``.
    zenith_direction : np.ndarray, [n_time, n_antenna, 3]
        Unit vector to the zenith of each antenna, the direction of its azimuth
        axis, from
        :func:`~astroviper.processing_functions.coordinates.calculate_parallactic_angles.calculate_zenith_directions`.
        It gives the parallactic angle and the elevation of each antenna.
    mueller_selection : np.ndarray of int
        Row-major indices of the Mueller elements to apply.
    antenna_receptor_angle : np.ndarray, [n_antenna], radians, optional
        Angle of receptor X, or of the reference direction of the receptors R
        and L, on each antenna: from the direction of increasing elevation
        towards decreasing azimuth, the sense in which the position angle
        increases. ``None``: 0.
    processing_function_threads : int
        Threads used by the C++ kernel (ignored by the NumPy implementation).
    implementation : {"numpy", "cpp"}
    gaussian_source_flux : np.ndarray, [n_gaussian, n_time | 1, n_frequency | 1, 4], Jy, optional
        Integrated flux of each Gaussian source in the four instrumental
        correlations.  ``None`` (default) simulates no Gaussian sources.
    gaussian_source_ra_dec : np.ndarray, [n_time | 1, n_gaussian, 2], radians, optional
        Right ascension and declination of the Gaussian sources.
    gaussian_source_shape : np.ndarray, [n_gaussian, 3], radians, optional
        ``[major, minor, position angle]`` FWHM shape of each Gaussian source,
        in the convention of the imaging clean beam
        (:func:`astroviper.processing_functions.imaging.imaging_conclude.restore.elliptical_gaussian_uv_taper`).
    disk_source_flux : np.ndarray, [n_disk, n_time | 1, n_frequency | 1, 4], Jy, optional
        Integrated flux of each limb-darkened disk source in the four
        instrumental correlations; singleton time/frequency axes broadcast.
        ``None`` (default) simulates no disk sources.
    disk_source_ra_dec : np.ndarray, [n_time | 1, n_disk, 2], radians, optional
        Right ascension and declination of the disk sources (per time or fixed).
    disk_source_shape : np.ndarray, [n_disk, 3], radians, optional
        ``[major, minor, position angle]`` outer diameters and orientation of
        each (inclined) disk, in the Gaussian-source / clean-beam position-angle
        convention
        (:func:`astroviper.processing_functions.simulation.limb_darkened_disk.limb_darkened_disk_uv_response`).
    disk_source_limb_darkening : np.ndarray, [n_disk] float, optional
        Power-law limb-darkening exponent ``alpha`` of each disk
        (``I ~ mu**alpha``, Hestroffer 1997): ``0`` uniform disk (the default
        when ``None``), ``> 0`` darker towards the limb, ``-2 < alpha < 0``
        limb brightened, ``-2`` an infinitely thin ring.
    gaussian_ring_source_flux : np.ndarray, [n_ring, n_time | 1, n_frequency | 1, 4], Jy, optional
        Integrated flux of each Gaussian-broadened ring source.
    gaussian_ring_source_ra_dec : np.ndarray, [n_time | 1, n_ring, 2], radians, optional
        Right ascension and declination of the ring sources.
    gaussian_ring_source_shape : np.ndarray, [n_ring, 4], radians, optional
        ``[radius, fwhm, inclination, position angle]`` of each ring.
    sky_components : list of dict, optional
        Sky components of any kind (point, gaussian, disk, gaussian_ring,
        m_ring, crescent, annulus, exponential_disk, tapered_power_law,
        shapelet): ``{"kind", "flux", "ra_dec", <shape parameters>}`` as
        described in :mod:`~astroviper.processing_functions.simulation.sky_components`
        (validated with
        :func:`~astroviper.processing_functions.simulation.sky_components.normalize_sky_components`).
        The ``<kind>_source_*`` arrays above are the bulk form of the same
        components and may be combined with this list.

    Returns
    -------
    np.ndarray, [n_time, n_baseline, n_frequency, n_polarization] complex128

    Notes
    -----
    Every extended component is a point source whose visibilities are
    multiplied by the analytic visibility of its unit-flux sky profile
    (:func:`~astroviper.processing_functions.simulation.sky_components.component_uv_response`;
    for Gaussians that is the imaging restore module's
    :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.elliptical_gaussian_uv_taper`
    at ``w = 0``), so it shares the beam response, phase and kernel
    implementations of the point sources and its integrated flux equals its
    ``flux``.  All responses are evaluated at the source-frame
    ``(u', v', w')`` of :func:`source_frame_uvw` and include the w term
    (module docstring).  Point components of ``sky_components`` are grouped
    with the bulk point sources into as few kernel calls as their array
    shapes allow.
    """
    from astroviper.processing_functions.simulation.sky_components import (
        component_uv_response,
        normalize_sky_components,
        sky_components_from_arrays,
    )

    uvw = np.asarray(uvw, dtype=np.float64)
    frequency = np.asarray(frequency, dtype=np.float64)
    n_time = uvw.shape[0]
    n_frequency = frequency.shape[0]

    basis = polarization_basis(polarization)
    correlation_index = polarization_index(polarization)
    beam_model_map = check_beam_model_map(
        beam_model_map, len(packed_beam_models), np.size(beam_model_map)
    )
    mueller_selection = np.unique(mueller_elements(mueller_selection))
    for i_model in np.unique(beam_model_map):
        check_receptors(packed_beam_models[i_model], basis)
    phase_center = np.asarray(phase_center_ra_dec, dtype=np.float64).reshape(-1, 2)
    pointing = (
        phase_center[:, None]
        if pointing_ra_dec is None
        else np.asarray(pointing_ra_dec, dtype=np.float64)
    )
    n_antenna = beam_model_map.size
    if np.shape(zenith_direction) != (n_time, n_antenna, 3):
        raise ValueError(
            "zenith_direction must have shape [n_time, n_antenna, 3] = "
            f"[{n_time}, {n_antenna}, 3], got {np.shape(zenith_direction)}."
        )
    if phase_center.shape[0] not in (1, n_time):
        raise ValueError(
            f"phase_center_ra_dec must have shape [n_time | 1, 2] = [{n_time} | 1, 2], "
            f"got {np.shape(phase_center_ra_dec)}."
        )
    if (
        pointing.ndim != 3
        or pointing.shape[0] not in (1, n_time)
        or pointing.shape[1] not in (1, n_antenna)
        or pointing.shape[2] != 2
    ):
        raise ValueError(
            "pointing_ra_dec must have shape [n_time | 1, n_antenna | 1, 2] = "
            f"[{n_time} | 1, {n_antenna} | 1, 2], got {pointing.shape}."
        )
    if antenna_receptor_angle is None:
        antenna_receptor_angle = np.zeros(n_antenna)
    if np.shape(antenna_receptor_angle) != (n_antenna,):
        raise ValueError(
            f"antenna_receptor_angle must have shape [n_antenna] = [{n_antenna}], "
            f"got {np.shape(antenna_receptor_angle)}."
        )
    # [n_time, n_antenna] each, in the direction in which the antenna points
    parallactic_angle = calculate_parallactic_angles(zenith_direction, pointing)
    elevation = calculate_elevations(zenith_direction, pointing)
    # the position angles of the receptors there, and at the phase centre
    receptor_position_angle = parallactic_angle + antenna_receptor_angle
    corrected_angle = (
        calculate_parallactic_angles(zenith_direction, phase_center[:, None])
        + antenna_receptor_angle
    )

    def kernel(flux, ra_dec):
        return _calculate_point_source_visibilities(
            uvw,
            antenna1,
            antenna2,
            frequency,
            correlation_index,
            flux,
            ra_dec,
            phase_center,
            pointing,
            beam_model_map,
            packed_beam_models,
            parallactic_angle,
            elevation,
            receptor_position_angle,
            corrected_angle,
            basis,
            mueller_selection,
            processing_function_threads=processing_function_threads,
            implementation=implementation,
        )

    # All sources as one normalised component list: the bulk arrays are converted
    # (points are kept as bulk groups so the kernel sees them in one call).
    components = []
    for kind, flux, ra_dec, shape, extra in [
        ("gaussian", gaussian_source_flux, gaussian_source_ra_dec, gaussian_source_shape, None),
        ("disk", disk_source_flux, disk_source_ra_dec, disk_source_shape, disk_source_limb_darkening),
        ("gaussian_ring", gaussian_ring_source_flux, gaussian_ring_source_ra_dec, gaussian_ring_source_shape, None),
    ]:  # fmt: skip
        if flux is not None:
            components += sky_components_from_arrays(kind, flux, ra_dec, shape, extra)
    components = normalize_sky_components(
        components, n_time, n_frequency
    ) + normalize_sky_components(sky_components, n_time, n_frequency)

    point_groups = []
    if point_source_flux is not None:
        point_source_flux = as_correlation_flux(point_source_flux, "point_source_flux")
        point_source_ra_dec = np.asarray(point_source_ra_dec, dtype=np.float64)
        n_source = point_source_flux.shape[0]
        if point_source_ra_dec.shape not in ((1, n_source, 2), (n_time, n_source, 2)):
            raise ValueError(
                "point_source_ra_dec must have shape [n_time | 1, n_source, 2] = "
                f"[{n_time} | 1, {n_source}, 2] for the sources of point_source_flux, got "
                f"{point_source_ra_dec.shape}."
            )
        if n_source > 0:
            point_groups.append((point_source_flux, point_source_ra_dec))
    # point components: stack those with identical time/frequency layouts
    by_layout = {}
    for component in components:
        if component["kind"] == "point":
            key = (component["flux"].shape, component["ra_dec"].shape)
            by_layout.setdefault(key, []).append(component)
    for group in by_layout.values():
        point_groups.append(
            (
                np.stack([c["flux"] for c in group]),
                np.stack([c["ra_dec"] for c in group], axis=1),
            )
        )

    n_baseline = uvw.shape[1]
    visibility = np.zeros(
        (n_time, n_baseline, n_frequency, correlation_index.size), dtype=np.complex128
    )
    for flux, ra_dec in point_groups:
        visibility += kernel(flux, ra_dec)

    for component in components:
        if component["kind"] == "point":
            continue
        ra_dec = component["ra_dec"]
        # baseline coordinates in the frame of this source, in wavelengths
        # per channel: [n_time, n_baseline, n_frequency]
        u, v, w = source_frame_uvw(uvw, frequency, phase_center_ra_dec, ra_dec)
        source_visibility = kernel(component["flux"][None], ra_dec[:, None, :])
        source_visibility *= component_uv_response(component, u, v, w=w)[..., None]
        visibility += source_visibility

    return visibility


def _calculate_point_source_visibilities(
    *arguments, processing_function_threads, implementation
):
    """Dispatch one point-source kernel evaluation (numpy or C++)."""
    if implementation == "numpy":
        return calculate_visibilities_numpy(*arguments)
    if implementation == "cpp":
        from astroviper.processing_functions.visibility_prediction.calculate_visibilities_cpp import (
            calculate_visibilities_cpp,
        )

        return calculate_visibilities_cpp(*arguments, processing_function_threads)
    raise ValueError(
        f"implementation must be 'numpy' or 'cpp', got {implementation!r}."
    )
