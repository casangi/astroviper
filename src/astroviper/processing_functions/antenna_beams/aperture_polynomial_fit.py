"""Zernike aperture coefficients fitted to holography samples.

The coefficients are fitted to the raw samples of holography maps (no gridding
and no aperture-plane step): each sample of each channel is compared with the
exact transform of the polynomials on the disc of radius ``zernike_radius`` at
its wavelength
(:func:`~astroviper.processing_functions.antenna_beams.zernike_polynomials.zernike_transform`),
the transform that the simulator evaluates.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.aperture_models import (
    make_aperture_model_xds,
)
from astroviper.processing_functions.antenna_beams.zernike_polynomials import (
    zernike_transform,
)

_ASTROHACK_DIM_NAMES = {"chan": "frequency", "pol": "polarization"}
# Polynomials that describe the beam of one channel of a map: all radial orders to 10.
_LOBE_INDEX = np.arange(66)
# Largest offset of a main lobe from the direction of the antenna, in wavelengths over
# the diameter of the disc. The polynomials describe the beam up to there.
_LOBE_SEARCH = 2.0
# Largest standard error of the fitted beam in units of that of one sample.
_MAX_NOISE_OF_BEAM = 3.0
# Smallest eigenvalue of a least-squares problem relative to its largest one. The error
# of a combination of the polynomials that the samples do not fix comes from it.
_MIN_EIGENVALUE = 1e-10


def fit_aperture_polynomial_coefficients(
    maps: Sequence[xr.Dataset],
    dish_diameter: float,
    telescope_name: str,
    zernike_radius: float | None = None,
    n_frequency: int = 1,
    n_coefficient: int = 66,
) -> xr.Dataset:
    """Fit an aperture model with the full Jones matrix to holography maps.

    The visibilities of a map are ``g_p J_pq(lm - centre)``. The gain ``g_p`` of
    receptor ``p`` in each channel is ``pp`` at the centre of the beam of ``p``, that
    of a 2-D Gaussian fitted to its main lobe, and the centre of the map is the mean
    of the centres of both receptors. Maps with different pointing offsets and gains
    can then be fitted together: the coefficients of each correlation and channel
    group solve the weighted linear least-squares problem over the samples of all
    maps. A channel whose samples do not fix its gain, because those around the centre
    have no weight, is not used.

    Parameters
    ----------
    maps : sequence of xr.Dataset
        Holography maps of identical antennas, each with
        ``DIRECTIONAL_COSINES[time, lm]``, ``VIS[time, frequency, polarization]``
        and optionally ``WEIGHT`` (as ``VIS``), on the same frequencies and
        polarizations. The samples surround the main lobe of every receptor, which
        is within 2 wavelengths over the diameter of the disc of the direction of
        the antenna, and are not farther apart than about one.
        ``DIRECTIONAL_COSINES`` is the direction of the source
        from the direction in which the antenna points, ``l`` towards
        increasing azimuth and ``m`` towards increasing elevation, and ``VIS``
        of ``pq`` the response of receptor ``p`` of the antenna to polarization
        ``q``. Samples without weight are not used. The maps of astrohack
        ``extract_holog`` have this form, with the names ``chan`` and ``pol`` of
        the dimensions. Up to version 1.2.0 they hold ``qp`` in the place of
        ``pq`` for a mapping antenna that is the second one of its baselines.
    dish_diameter : float, m
    telescope_name : str
    zernike_radius : float, m, optional
        Radius of the disc of the polynomials; half of ``dish_diameter`` by
        default.
    n_frequency : int
        Number of contiguous channel groups. The illumination is the same in all
        channels of a group, and its frequency is their weighted mean.
    n_coefficient : int
        Number of polynomials, those with the lowest OSA/ANSI indices. 66 are
        all radial orders to 10.

    Returns
    -------
    xr.Dataset
        An aperture model
        (:mod:`~astroviper.processing_functions.antenna_beams.aperture_models`)
        in units of the gain of each receptor. Its ``max_radius_1ghz`` is the radius
        of the circle around the centre inscribed in the 1-99 percentile extent of
        the samples with weight, times the frequency over 1 GHz: the smallest of all
        maps, correlations and channel groups.

    Raises
    ------
    ValueError
        If a map does not have the variables or samples with weight around the
        main lobe of every receptor, if the maps have different frequencies or
        polarizations, or if the samples do not fix the coefficients: the beam
        between them would have more than 3 times the noise of a sample.
    """
    maps = [_normalize_map_names(m) for m in maps]
    frequency = np.asarray(maps[0].frequency.values, dtype=np.float64)
    polarization = [str(p) for p in maps[0].polarization.values]
    missing = sorted({2 * p[0] for p in polarization} - set(polarization))
    if missing:
        raise ValueError(
            f"The gains of the receptors need {missing}; the maps have {polarization}."
        )
    for holog_map in maps[1:]:
        if (
            not np.array_equal(holog_map.frequency.values, frequency)
            or [str(p) for p in holog_map.polarization.values] != polarization
        ):
            raise ValueError(
                "The holography maps have different frequencies or polarizations."
            )
    if zernike_radius is None:
        zernike_radius = dish_diameter / 2
    index = np.arange(n_coefficient)
    # the parallel hand of the receptor of each correlation
    hands, hand_of = np.unique([2 * p[0] for p in polarization], return_inverse=True)
    parallel = [polarization.index(hand) for hand in hands]

    normal = np.zeros(
        (n_frequency, len(polarization), n_coefficient, n_coefficient), complex
    )
    rhs = np.zeros((n_frequency, len(polarization), n_coefficient), complex)
    n_sample, sample_weight = np.zeros((2, n_frequency, len(polarization)))
    channel_weight = np.zeros(frequency.size)
    raster_radius = np.full((n_frequency, len(polarization)), np.inf)
    groups = np.array_split(np.arange(frequency.size), n_frequency)
    for holog_map in maps:
        lm, vis, weight = _samples(holog_map)
        centre, gains = _centre_and_gains(
            lm, vis[..., parallel], weight[..., parallel], frequency, zernike_radius
        )
        lm, gains = lm - centre, gains[:, hand_of]
        weight = np.where(gains == 0.0, 0.0, weight)
        weight_of_jones = weight * np.abs(gains) ** 2
        channel_weight += weight_of_jones.sum(axis=(0, 2))
        for i_group, group in enumerate(groups):
            sample_weight[i_group] += weight_of_jones[:, group].sum(axis=(0, 1))
            n_sample[i_group] += (weight[:, group] > 0).sum(axis=(0, 1))
            for i_pol, used in enumerate(weight[:, group].any(axis=1).T):
                if used.any():
                    low, high = np.percentile(lm[used], [1, 99], axis=0)
                    raster_radius[i_group, i_pol] = min(
                        raster_radius[i_group, i_pol], *-low, *high
                    )
            for i_chan in group:
                k = 2.0 * np.pi * zernike_radius * frequency[i_chan] / SPEED_OF_LIGHT
                design = zernike_transform(index, *(k * lm.T))
                for i_pol, gain in enumerate(gains[i_chan]):
                    model = gain * design
                    weighted = model.conj().T * weight[:, i_chan, i_pol]
                    normal[i_group, i_pol] += weighted @ model
                    rhs[i_group, i_pol] += weighted @ vis[:, i_chan, i_pol]

    if not n_sample.all():
        raise ValueError(
            f"A correlation of {polarization} has no sample with weight and a gain in a "
            "channel group."
        )
    group_frequency = np.array(
        [np.average(frequency[g], weights=channel_weight[g]) for g in groups]
    )
    k_max = 2.0 * np.pi * zernike_radius / SPEED_OF_LIGHT
    k_max = k_max * group_frequency[:, None] * raster_radius
    if np.any(k_max < np.pi):  # the wavelength over the diameter of the disc
        raise ValueError("A holography map does not surround its main lobe.")
    for i_group, i_pol in np.ndindex(raster_radius.shape):
        noise = _noise_of_beam(
            index,
            normal[i_group, i_pol],
            sample_weight[i_group, i_pol] / n_sample[i_group, i_pol],
            k_max[i_group, i_pol],
        )
        if not noise <= _MAX_NOISE_OF_BEAM:
            raise ValueError(
                f"The samples do not fix {n_coefficient} coefficients of "
                f"{polarization[i_pol]}: the beam between them has {noise:.1e} times the "
                "noise of a sample. Fit fewer coefficients."
            )
    return make_aperture_model_xds(
        np.linalg.solve(normal, rhs[..., None])[..., 0],
        group_frequency,
        polarization,
        index,
        zernike_radius,
        dish_diameter,
        np.min(raster_radius * group_frequency[:, None]) / 1e9,
        telescope_name,
        provenance={
            "method": "fit_aperture_polynomial_coefficients of AstroVIPER",
            "number_of_maps": len(maps),
        },
    )


def _normalize_map_names(holog_map: xr.Dataset) -> xr.Dataset:
    """Rename the ``chan`` and ``pol`` dimensions of astrohack holography maps, and
    put the channels in the order of increasing frequency."""
    holog_map = holog_map.rename(
        {k: v for k, v in _ASTROHACK_DIM_NAMES.items() if k in holog_map.dims}
    )
    for name in ("DIRECTIONAL_COSINES", "VIS"):
        if name not in holog_map:
            raise ValueError(f"Holography map is missing {name}.")
    return holog_map.sortby("frequency")


def _samples(holog_map: xr.Dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Directions ``[time, 2]``, visibilities and weights ``[time, frequency,
    polarization]`` of a map, zero where it has no value or no weight."""
    lm = np.asarray(holog_map.DIRECTIONAL_COSINES.values, dtype=np.float64)
    vis = np.asarray(holog_map.VIS.values, dtype=np.complex128)
    weight = (
        np.asarray(holog_map.WEIGHT.values, dtype=np.float64)
        if "WEIGHT" in holog_map
        else np.ones(vis.shape)
    )
    has_direction = np.isfinite(lm).all(axis=1)
    used = has_direction[:, None, None] & np.isfinite(vis) & (weight > 0)
    return (
        np.where(has_direction[:, None], lm, 0.0),
        np.where(used, vis, 0.0),
        np.where(used, weight, 0.0),
    )


def _centre_and_gains(
    lm: np.ndarray,
    vis: np.ndarray,
    weight: np.ndarray,
    frequency: np.ndarray,
    zernike_radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Centre ``[2]`` of a map and gains ``[n_frequency, n_receptor]`` of its receptors.

    ``vis`` and ``weight`` ``[time, frequency, receptor]`` are those of the parallel
    hands. A main lobe may hold only a few samples, with noise. All samples together
    fix the beam between them, because the illumination ends at the edge of the disc:
    the polynomials are fitted to every channel and give its beam on a fine grid, with
    its variance. The gain of a channel is its beam at the centre, and zero when its
    samples do not fix it there. The centre is that of a 2-D Gaussian fitted to the
    mean of the channels, each divided by its gain and with the weight of its variance,
    where the amplitude is above a quarter of the maximum.
    """
    if not weight.any(axis=(0, 1)).all():
        raise ValueError(
            "A holography map has no sample with weight in a parallel hand."
        )
    n_frequency, n_receptor = vis.shape[1:]
    k = 2.0 * np.pi * zernike_radius * frequency / SPEED_OF_LIGHT
    unit = np.pi / k.mean()  # the wavelength over the diameter of the disc
    # Coefficients, and the root of their covariance, of every channel with weight.
    fits = {}
    # Sum over the channels of the amplitude of the fitted beam at the samples, in
    # units of their noise.
    amplitude = np.zeros((len(lm), n_receptor))
    for i_chan in range(n_frequency):
        design = zernike_transform(_LOBE_INDEX, *(k[i_chan] * lm.T))
        for i in np.flatnonzero(weight[:, i_chan].any(axis=0)):
            weighted = design.conj().T * weight[:, i_chan, i]
            root = _root_of_covariance(weighted @ design)
            zpc = root @ (root.conj().T @ (weighted @ vis[:, i_chan, i]))
            fits[i, i_chan] = zpc, root
            amplitude[:, i] += np.sqrt(weight[:, i_chan, i]) * np.abs(design @ zpc)
    centres = lm[np.argmax(amplitude, axis=0)]

    def beam(i, channels, directions):
        """Fitted beam ``[n_direction, n_channel]`` of receptor ``i``, its variance."""
        value, variance = np.zeros((2, len(directions), len(channels)), complex)
        for j, i_chan in enumerate(channels):
            design = zernike_transform(_LOBE_INDEX, *(k[i_chan] * directions.T))
            zpc, root = fits[i, i_chan]
            value[:, j] = design @ zpc
            variance[:, j] = (np.abs(design @ root) ** 2).sum(axis=1)
        return value, variance.real

    grid = np.stack(np.meshgrid(*[np.linspace(-1.0, 1.0, 21)] * 2), -1).reshape(-1, 2)
    grid = grid[np.hypot(*grid.T) < 1.002]  # 1.0 is the radius of some points
    gains = np.zeros((n_frequency, n_receptor), dtype=np.complex128)
    for i in range(n_receptor):
        channels = np.array([i_chan for j, i_chan in fits if j == i])
        used_weight = weight[:, channels, i]
        sample_variance = np.count_nonzero(used_weight, axis=0) / used_weight.sum(
            axis=0
        )
        for _ in range(3):  # the grid moves to the centre
            (gain,), (variance,) = beam(i, channels, centres[i, None])
            fixed = variance <= _MAX_NOISE_OF_BEAM**2 * sample_variance
            if not fixed.any():
                raise ValueError(
                    "The samples of a holography map do not fix the beam at its centre "
                    "in any channel."
                )
            gain = gain[fixed]
            gains[:, i] = 0.0
            gains[channels[fixed], i] = gain
            value, variance = beam(i, channels[fixed], centres[i] + unit * grid)
            mean = (value * gain.conj() / variance).sum(axis=1)
            mean /= (np.abs(gain) ** 2 / variance).sum(axis=1)
            amplitude = np.abs(mean) / np.abs(mean).max()
            x, y = grid[amplitude > 0.25], amplitude[amplitude > 0.25]
            # The logarithm of a Gaussian is a parabola in l and m.
            parabola = np.concatenate([np.ones((len(x), 1)), x, x**2], axis=1)
            fitted = np.linalg.lstsq(parabola * y[:, None], y * np.log(y))[0]
            centres[i] -= unit * fitted[1:3] / (2.0 * fitted[3:])
        if not np.all(fitted[3:] < 0.0) or np.hypot(*centres[i]) > _LOBE_SEARCH * unit:
            raise ValueError(
                "A holography map has no main lobe within "
                f"{_LOBE_SEARCH * unit:.2e} rad of the direction of the antenna."
            )
    return centres.mean(axis=0), gains


def _root_of_covariance(normal: np.ndarray) -> np.ndarray:
    """``R`` with ``R R^H`` the inverse of ``normal``, the matrix of a least-squares
    problem: the covariance of the solution."""
    eigenvalue, vector = np.linalg.eigh(normal)
    return vector / np.sqrt(np.maximum(eigenvalue, _MIN_EIGENVALUE * eigenvalue[-1]))


def _noise_of_beam(
    index: np.ndarray, normal: np.ndarray, sample_weight: float, k_max: float
) -> float:
    """Largest standard error of the fitted beam for ``k`` up to ``k_max``, in units of
    that of a sample with the weight ``sample_weight``; ``normal`` is the matrix of the
    least-squares problem."""
    # Circles that are half a wavelength over the diameter of the disc apart.
    radius = np.linspace(0.0, k_max, int(np.ceil(k_max / (np.pi / 2))) + 1)
    k, phi = np.meshgrid(radius, np.arange(90) * np.pi / 45)
    design = zernike_transform(
        index, (k * np.cos(phi)).ravel(), (k * np.sin(phi)).ravel()
    )
    variance = (np.abs(design @ _root_of_covariance(normal)) ** 2).sum(axis=1)
    return float(np.sqrt(sample_weight * variance.max()))
