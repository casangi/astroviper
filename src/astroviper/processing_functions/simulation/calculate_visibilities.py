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

from astroviper.processing_functions.coordinates.coordinate_transforms import (
    calculate_uvw_rotation,
    direction_offset,
)
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    make_antenna_response,
    select_antenna_response,
)
from astroviper.processing_functions.visibility_prediction.component_flux import (
    as_correlation_flux,
)
from astroviper.processing_functions.visibility_prediction.point_source_visibilities import (
    add_point_source_visibilities,
)
from astroviper.utils.polarization_labels import normalize_polarization
from astroviper.utils.value_checks import require_shape

# Memory for a block of the sources that a correlator does not measure on a baseline.
UNMEASURED_BLOCK_BYTES = 32 << 20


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


def _measured_parts(
    uvw, antenna1, antenna2, flux, ra_dec, antenna_response, largest_delay
):
    """The sums over point sources that together are the data of a correlator that measures
    delays up to ``largest_delay`` (s).

    Yields for each sum its baselines as an index of ``uvw``, their first and second antennas,
    the ``flux``, the ``ra_dec`` and the ``antenna_response``. The first one has all baselines
    and all sources. Each other one takes out what the correlator does not measure on one
    baseline: it has the sources that have too long a delay there at any time, with the opposite
    flux at these times and 0 at the others. These sources come in blocks, because their fluxes
    then have an axis of the times."""
    yield np.s_[:, :], (antenna1, antenna2), flux, ra_dec, antenna_response
    if largest_delay == np.inf:
        return
    phase_center = antenna_response["phase_center_ra_dec"]
    largest_path = largest_delay * SPEED_OF_LIGHT
    longest = np.linalg.norm(uvw, axis=-1).max(axis=0)
    # Of a source at one time: the offsets and the path, and two copies of the flux.
    n_bytes = 100 + 128 * flux.shape[2]
    n_block = max(1, UNMEASURED_BLOCK_BYTES // (n_bytes * len(uvw)))
    for start in range(0, len(flux), n_block):
        offset = direction_offset(
            phase_center[:, None], ra_dec[:, start : start + n_block]
        )
        farthest = np.linalg.norm(offset, axis=-1).max()
        for baseline in np.flatnonzero(longest * farthest >= largest_path):
            path = np.sum(uvw[:, None, baseline] * offset, axis=-1)  # [n_time, n_block]
            is_too_long = np.abs(path) >= largest_path
            sources = np.flatnonzero(is_too_long.any(axis=0))
            if sources.size == 0:
                continue
            sign = np.where(is_too_long[:, sources].T, -1.0, 0.0)
            antennas = np.array([antenna1[baseline], antenna2[baseline]])
            yield (
                np.s_[:, baseline : baseline + 1],
                (np.array([0]), np.array([1])),
                flux[start + sources] * sign[..., None, None],
                ra_dec[:, start + sources],
                select_antenna_response(antenna_response, antennas=antennas),
            )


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
    *,
    measurement_effects: dict | None = None,
    corrected_angle: np.ndarray | None = None,
    largest_delay: float = np.inf,
    kernels: str | dict | None = None,
) -> np.ndarray:
    """Simulate the visibilities of point sources and analytic extended components for one in-memory chunk.

    Parameters
    ----------
    uvw : np.ndarray, [n_time, n_baseline, 3], metres
        With the ``array_velocity`` of ``measurement_effects`` they have the scale of
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.scale_uvw_by_aberration`.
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
        The kernel for the point sources. ``kernels`` applies to ``"cpp"`` only.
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
    measurement_effects : dict, optional
        Effects of measured data, as
        :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`
        takes them. The means over a channel and an integration are those of a point source
        at the centre of an extended component. ``None``: none.
    corrected_angle : np.ndarray, [n_time, n_antenna], radians, optional
        Position angle of the receptors at the phase centre for which the data are
        corrected. ``None``: that of ``zenith_direction``.
    largest_delay : float, s, optional
        The largest delay that the correlator measures. A source has no signal on a baseline
        while it reaches the two antennas with this difference or a larger one, against a
        source at the phase centre. An extended component has the delay of its centre.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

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
        polarization_basis_of,
        sky_components_from_arrays,
    )

    uvw = np.asarray(uvw, dtype=np.float64)
    frequency = np.asarray(frequency, dtype=np.float64)
    n_time = uvw.shape[0]
    n_frequency = frequency.shape[0]

    require_shape(
        "zenith_direction",
        zenith_direction,
        "n_time, n_antenna, 3",
        n_time=n_time,
        n_antenna=np.size(beam_model_map),
    )
    antenna_response = make_antenna_response(
        polarization,
        phase_center_ra_dec,
        pointing_ra_dec,
        zenith_direction,
        beam_model_map,
        packed_beam_models,
        mueller_selection,
        antenna_receptor_angle,
        measurement_effects,
    )
    if corrected_angle is not None:
        require_shape(
            "corrected_angle",
            corrected_angle,
            "n_time, n_antenna",
            n_time=n_time,
            n_antenna=np.size(beam_model_map),
        )
        antenna_response["corrected_angle"] = np.asarray(corrected_angle, np.float64)
    visibility_shape = (n_time, uvw.shape[1], n_frequency, len(polarization))

    def kernel(flux, ra_dec):
        """The sum over a group of point sources, in an array of its own."""
        visibility = np.zeros(visibility_shape, dtype=np.complex128)
        for baselines, antennas, its_flux, its_ra_dec, its_response in _measured_parts(
            uvw, antenna1, antenna2, flux, ra_dec, antenna_response, largest_delay
        ):
            add_point_source_visibilities(
                visibility[baselines],
                uvw[baselines],
                *antennas,
                frequency,
                its_flux,
                its_ra_dec,
                its_response,
                processing_function_threads=processing_function_threads,
                implementation=implementation,
                kernels=kernels,
            )
        return visibility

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
    ) + normalize_sky_components(
        sky_components,
        n_time,
        n_frequency,
        polarization_basis=polarization_basis_of(normalize_polarization(polarization)),
    )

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

    visibility = np.zeros(visibility_shape, dtype=np.complex128)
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
