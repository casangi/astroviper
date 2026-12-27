"""Thermal (additive Gaussian) noise for simulated visibilities."""

from __future__ import annotations

import numpy as np

from astroviper.utils.value_checks import require_finite_real

BOLTZMANN_CONSTANT = 1.380649e-23  # J/K
T_CMB = 2.725  # K

DEFAULT_NOISE_PARAMS = {
    "mode": "tsys-manual",
    "t_atmos": 250.0,
    "tau": 0.1,
    "ant_efficiency": 0.8,
    "spill_efficiency": 0.85,
    "corr_efficiency": 0.88,
    "quantization_efficiency": 0.96,
    "t_receiver": 50.0,
    "t_cmb": T_CMB,
    "random_seed": None,
}


def resolve_noise_params(noise_params: dict | None) -> dict | None:
    """Fill missing noise parameters with :data:`DEFAULT_NOISE_PARAMS` (``None`` stays
    ``None``), and refuse unknown names and impossible values."""
    if noise_params is None:
        return None
    unknown = sorted(set(noise_params) - set(DEFAULT_NOISE_PARAMS))
    if unknown:
        raise ValueError(f"noise_params: unknown keys {unknown}.")
    params = {**DEFAULT_NOISE_PARAMS, **noise_params}
    if params["mode"] != "tsys-manual":
        raise ValueError("Only noise_params['mode'] = 'tsys-manual' is implemented.")
    seed = params["random_seed"]
    if seed is not None and (not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError(
            "noise_params['random_seed'] must be None or an integer of at least 0; "
            f"got {seed!r}."
        )
    for name, value in params.items():
        if name in ("mode", "random_seed"):
            continue
        is_efficiency = name.endswith("efficiency")
        require_finite_real(
            f"noise_params[{name!r}]", value, positive=is_efficiency, scalar=True
        )
        if value < 0.0:
            raise ValueError(f"noise_params[{name!r}] is negative: {value}.")
        if is_efficiency and value > 1.0:
            raise ValueError(f"noise_params[{name!r}] is above 1: {value}.")
    return params


def calculate_noise_sigma(
    dish_diameter_per_antenna: np.ndarray,
    antenna1: np.ndarray,
    antenna2: np.ndarray,
    channel_width: float,
    integration_time: float,
    noise_params: dict,
) -> np.ndarray:
    """Per-baseline RMS noise (Jy) of the real or the imaginary part of a cross correlation.

    Follows ``casatools.simulator.setnoise(mode="tsys-manual")``::

        A_eff = eta_ant * pi * D1 * D2 / 4
        T_sys = T_receiver + T_atmos * (1 - eta_spill) + T_cmb
        sigma = sqrt(2) k_B T_sys 1e26 / (eta_corr eta_q A_eff sqrt(channel_width * integration_time))

    The zenith opacity ``tau`` is accepted but not applied: the system
    temperature does not depend on the elevation.

    Parameters
    ----------
    dish_diameter_per_antenna : np.ndarray, [n_antenna], metres
    antenna1, antenna2 : np.ndarray, [n_baseline]
    channel_width : float, Hz
    integration_time : float, s
    noise_params : dict
        See :data:`DEFAULT_NOISE_PARAMS`.

    Returns
    -------
    np.ndarray, [n_baseline]

    Raises
    ------
    ValueError
        A dish diameter, the channel width, the integration time or the system
        temperature is not finite and positive.
    """
    params = resolve_noise_params(noise_params)
    t_sys = (
        params["t_receiver"]
        + params["t_atmos"] * (1 - params["spill_efficiency"])
        + params["t_cmb"]
    )
    for name, value in [
        ("channel_width", channel_width),
        ("integration_time (time_delta)", integration_time),
        ("The system temperature of noise_params", t_sys),
    ]:
        require_finite_real(name, value, positive=True, scalar=True)
    d = require_finite_real(
        "dish_diameter_per_antenna (ANTENNA_DISH_DIAMETER)",
        dish_diameter_per_antenna,
        positive=True,
    )
    a_eff = params["ant_efficiency"] * np.pi * d[antenna1] * d[antenna2] / 4.0
    sigma = (
        np.sqrt(2.0)
        * BOLTZMANN_CONSTANT
        * t_sys
        * 1e26
        / (
            params["corr_efficiency"]
            * params["quantization_efficiency"]
            * a_eff
            * np.sqrt(channel_width * integration_time)
        )
    )
    return sigma


def _correlation_order(polarization_index, n_polarization: int) -> list[int]:
    """``polarization_index`` of :func:`calculate_noise`, checked, with its default filled in."""
    if polarization_index is None:
        if n_polarization != 4:
            raise ValueError(
                f"the noise of autocorrelations with {n_polarization} of the four "
                "correlations needs polarization_index."
            )
        return [0, 1, 2, 3]
    order = np.ravel(polarization_index).tolist()
    different = set(order)
    if not len(order) == len(different) == n_polarization or different - {0, 1, 2, 3}:
        raise ValueError(
            f"polarization_index must be {n_polarization} different numbers of 0 .. 3; "
            f"got {order}."
        )
    return order


def calculate_noise(
    visibility_shape: tuple[int, int, int, int],
    dish_diameter_per_antenna: np.ndarray,
    antenna1: np.ndarray,
    antenna2: np.ndarray,
    channel_width: float,
    integration_time: float,
    noise_params: dict,
    auto_correlations: bool = False,
    random_seed: int | None = None,
    time_index_offset: int = 0,
    frequency_index_offset: int = 0,
    polarization_index: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gaussian noise realisation plus matching ``WEIGHT`` and ``SIGMA``.

    A correlation is the mean of ``v1 conj(v2)`` over ``N = channel_width *
    integration_time`` samples of the voltages of two receivers with the noise
    powers ``S1`` and ``S2`` (Jy).  Its noise follows from this mean:

    * Two different receivers: complex, with the variance ``S1 S2 / (2 N)`` in
      the real and in the imaginary part (:func:`calculate_noise_sigma`,
      squared).  These are all the correlations of a baseline between two
      antennas, and the cross hands of an autocorrelation.  The latter are
      made of the same two voltages, so ``YX = conj(XY)``.
    * A receiver with itself, the parallel hands of an autocorrelation: real,
      with the variance ``S1^2 / N``, twice as large.  Its mean, the noise
      power ``S1``, is not added.

    Parameters
    ----------
    visibility_shape : tuple
        ``(n_time, n_baseline, n_frequency, n_polarization)``.
    dish_diameter_per_antenna : np.ndarray, [n_antenna], metres
    antenna1, antenna2 : np.ndarray, [n_baseline]
    channel_width : float, Hz
    integration_time : float, s
    noise_params : dict
    auto_correlations : bool
        Whether there are baselines of an antenna with itself.
    random_seed : int or None
        Seed of the noise; ``None`` draws a fresh seed.
    time_index_offset, frequency_index_offset : int
        Indices of the first time and channel in the full time and frequency
        axes.  Every (time, channel) draws from its own stream, keyed by the
        seed and its two indices, so a block of the axes gets the noise it has
        in a draw of the whole.
    polarization_index : np.ndarray, [n_polarization], optional
        Which correlation each polarization is, ``0 .. 3`` in the order ``RR,
        RL, LR, LL`` or ``XX, XY, YX, YY``
        (:func:`~astroviper.utils.polarization_labels.polarization_index`).
        It has an effect on autocorrelations only.  ``None``: all four in this
        order.

    Returns
    -------
    noise : np.ndarray, complex128, ``visibility_shape``
    weight : np.ndarray, float64, ``visibility_shape``
        ``1 / sigma^2``.
    sigma : np.ndarray, float64, ``visibility_shape``
        Standard deviation of the real part of the noise, and of the imaginary
        part where there is one.

    Raises
    ------
    ValueError
        There are autocorrelations, and ``polarization_index`` is missing for
        fewer than four polarizations or is not a different number for each.
    """
    n_time, n_baseline, n_chan, n_pol = visibility_shape
    sigma_bl = calculate_noise_sigma(
        dish_diameter_per_antenna,
        antenna1,
        antenna2,
        channel_width,
        integration_time,
        noise_params,
    )
    sigma = np.broadcast_to(sigma_bl[None, :, None, None], visibility_shape).astype(
        np.float64
    )
    entropy = np.random.SeedSequence(random_seed).entropy
    noise_re = np.empty(visibility_shape)
    noise_im = np.empty(visibility_shape)
    for i in range(n_time):
        for j in range(n_chan):
            index = (time_index_offset + i, frequency_index_offset + j)
            rng = np.random.default_rng(
                np.random.SeedSequence(entropy, spawn_key=index)
            )
            noise_re[i, :, j], noise_im[i, :, j] = rng.standard_normal(
                (2, n_baseline, n_pol)
            )
    noise_re *= sigma
    noise_im *= sigma
    if auto_correlations:
        is_auto = np.asarray(antenna1) == np.asarray(antenna2)
        order = _correlation_order(polarization_index, n_pol)
        for p, index in enumerate(order):
            if index in (0, 3):
                noise_re[..., p][:, is_auto] *= np.sqrt(2.0)
                noise_im[..., p][:, is_auto] = 0.0
                sigma[..., p][:, is_auto] *= np.sqrt(2.0)
        if {1, 2} <= set(order):
            xy, yx = order.index(1), order.index(2)
            noise_re[..., yx][:, is_auto] = noise_re[..., xy][:, is_auto]
            noise_im[..., yx][:, is_auto] = -noise_im[..., xy][:, is_auto]
    noise = noise_re + 1j * noise_im
    weight = 1.0 / sigma**2
    return noise, weight, sigma
