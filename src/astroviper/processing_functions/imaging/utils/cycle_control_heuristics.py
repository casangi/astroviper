"""Cycle control parameters for single field cubes from the observables of a first run.

A model update runs until the peak residual of a plane falls to its
``threshold_per_cycle``, the PSF fraction
``f = clamp(psf_sidelobe_factor * max_psf_sidelobe, min_psf_fraction, max_psf_fraction)``
of the peak it started from, so the imaging cycles needed to bring the peak
residual ``P0`` of the dirty image down to a level ``L`` are about
``ceil(ln(P0 / L) / ln(1 / f))`` (:func:`predicted_imaging_cycles`). The total
number of iterations is set by the stopping level and the gain, not by how they
are split into cycles, and every imaging cycle costs one residual update, so the
fastest controls run each model update to its ``threshold_per_cycle`` without a
cap and with a small PSF fraction. ``PSF_SIDELOBE_FACTOR`` to
``NOISY_CYCLE_SAFETY``, the constants of :func:`alma_cycle_control_params` and
of ``max_cycles="auto"``, were measured on simulated ALMA data (the C8
configuration at 950 GHz of
``tests/component/test_point_source_flux_recovery.py``, point sources, dynamic
range 1e3 to 1e5) at ``threshold_tolerance`` 0. ``NOISY_GAIN`` to
``THRESHOLD_TOLERANCE``, the controls of :func:`noisy_cycle_control_params` that
:func:`~astroviper.distributed_applications.imaging.image_cube_single_field_delphi.image_cube_single_field_delphi`
uses, were measured at ``NOISY_N_SIGMA``, an assumed choice, on simulated noisy
ALMA 12 m, VLA and ngVLA core cubes (RADPS Memo 13; scope in
:func:`noisy_cycle_control_params`).

The observables of :func:`alma_cycle_control_params` and ``max_cycles="auto"``
come from a first run with ``max_iter = 0``: the recorded ``max_psf_sidelobe``
and the peak residual of the dirty image of a channel. Those of
:func:`noisy_cycle_control_params` are the ``SENSITIVITY`` of the PSF pass per
channel and Stokes plane; the imager forms the PSF fraction of each plane from
its ``max_psf_sidelobe``.
"""

from __future__ import annotations

import math

import numpy as np

PSF_SIDELOBE_FACTOR = 0.5
MIN_PSF_FRACTION = 0.05
MAX_PSF_FRACTION = 0.8
EXTRA_CYCLES = 3
NOISY_MAX_ITER_PER_CYCLE = 100
NOISY_CYCLE_SAFETY = 3
# Assumed (a science choice); the other noisy controls were measured at 3.
NOISY_N_SIGMA = 3.0
# Measured against 0.2: 13 to 33 percent fewer iterations in 10 of 10 runs, an
# extra point bias of -0.11 to -0.15 sigma on 4 of 10; 0.4 and 0.5 fail the
# accuracy test on the VLA D (single runs at the gate margin).
NOISY_GAIN = 0.3
# Measured: 0.5 fails the accuracy test on ALMA C-3 and the VLA D and passes on
# ALMA C-8, the VLA C line skies and the ngVLA core; 1.5 passes every gated held
# out line sky. 1.5 is the floor of an in-sample guard on the PSF level beyond the
# Hogbom window (ALMA C-3 within 2 percent of it).
NOISY_PSF_SIDELOBE_FACTOR = 1.5
# A safety limit (measured: at most 31 model updates in any uncapped run,
# max_psf_sidelobe 0.034 to 0.20). At the clamp MAX_PSF_FRACTION a dynamic range of
# 1e5 / 3 needs 47 imaging cycles (derived): a plane stopped by NOISY_MAX_CYCLES is
# not validated.
NOISY_MAX_CYCLES = 40
# Measured against 0 on 30 noisy run pairs (RADPS Memo 13; Hogbom at 3 sigma, gain
# 0.2 and 0.3, exact_psf_subtraction off): cost lower in 29, accuracy verdicts
# unchanged in 30; the last fresh masked peak at most 1.0197 times the threshold;
# point effects isolated on 5 of 10 stores. With exact_psf_subtraction run in one
# configuration only (accuracy test passed on 14 of 14 judged skies). Other
# thresholds and noise free data: cost replayed from records only; Asp and
# max_cycles="auto": not run.
THRESHOLD_TOLERANCE = 0.02
# 0: every polarization plane has its own stop level, which is enough where one PSF
# holds for all sources. Measured on a simulated wide field (107 compact sources up
# to 5 Jy, I, Q, U and V, no noise, Hogbom, 12 model updates) with three epochs (PSF
# fraction 0.38) and with one (0.49): 0 diverges with both; 0.03 makes 54 mJy of false
# components in Q or U and diverges with one epoch; 0.1 makes none and 3 mJy; 1, one
# level for all planes, makes none, but leaves nine times the residual of 0.1 in Q, U
# and V (0.066 against 0.007 mJy, 0.87 against 0.10 mJy).
POLARIZATION_THRESHOLD_FRACTION = 0.0
# Defaults with beam models.
WIDE_FIELD_CYCLE_CONTROL = {
    # Below 5 % of the beam the sky is known badly: the noise of the flat sky image is 20
    # times that at its centre.
    "primary_beam_limit": 0.05,
    # Leakage puts a pattern of 1 to 3 % of a source of Stokes I into Q, U and V, which only
    # the next residual update takes away. A plane that is cleaned below this pattern gets
    # false components. Measured without noise with four sources of 0.3 to 1 Jy in one field
    # (leakage up to 8 %). The largest error in the model after 14 updates with a PSF
    # fraction of 0.33 was 26 mJy with 0, 6 mJy with 0.1, 0.7 mJy with 0.2 and less than
    # 0.001 mJy with 0.3, 0.5 and 1. With a PSF fraction of 0.25 and a threshold of 0.001 mJy
    # it was 9 mJy with 0.1, 0.3 mJy with 0.3 and 0.002 mJy with 0.5 and 1. The number of
    # updates was not higher with 0.5 than with 0.1. Cycle control lowers the fraction where
    # Stokes I does not get fainter any more.
    "polarization_threshold_fraction": 0.5,
    # Each source has its own point spread function. An update that cleans deeper than their
    # differences makes false components, and the cycles do not take all of them away.
    # Measured without noise, down to a residual of 1e-7 Jy, with four sources of 0.3 to 1 Jy
    # and pointing errors of 2 % of the beam, in six fields where a PSF fraction of 0.22 to
    # 0.28 follows from the sidelobes: errors of 5e-6 to 4e-5 Jy stayed in the restored image
    # and up to 4e-3 Jy in the model. With 0.5 they were below 1e-7 and 3e-7 Jy. At the
    # declination 0 two of nine such fields still had 2e-6 and 3e-6 Jy in the restored image
    # with 0.52, and none had more than 1e-7 Jy with 0.6.
    "min_psf_fraction": 0.5,
    # With 0.5 alone a field with many sources needs many updates, because each of them leaves
    # half of every source. The known point sources can be cleaned deeper, and then there are
    # fewer false components (model_update_levels.py). Measured without noise in 104 fields
    # with 20 sources of 1 Jy to 1 mJy at the centres of pixels, half of them at the
    # declination 0 and half at -40 degrees: all but one had a residual of 1e-6 Jy after 13 to
    # 38 updates. With one level 97 of them were not ready after 40. In half of the fields the
    # restored image was right to 2e-6 Jy (5e-6 Jy at -40 degrees) instead of 8e-4 Jy (3e-4
    # Jy), and in all of them to 3e-4 Jy instead of 4e-3 Jy. 0.05 gave about the same in 52 of
    # them. With the sources between the pixels, and no list of them (max_point_sources), no
    # field was ready after 40 updates. In the median of 26 fields the largest error was then
    # 0.7 times that with one level, and the rms error 0.9 times.
    "refinement_fraction": 0.1,
    # The clean mask of a region can be small and hold one strong source between pixels, whose
    # residuals of both signs stand side by side. The first iteration takes a part of one sign
    # away and makes the other one stronger: the RMS rises, although the clean converges. A
    # limit of 1 then ends every model update of this region before it changes anything.
    # Measured on four mosaics with noise and 40 sources between pixels, up to 5 Jy: with 1
    # one source of one mosaic kept 7 and 15 mJy in the residual of Q and U, with 10 and -1
    # less than 1 mJy. In the 2079 regions that reached their level with -1 the RMS was above
    # the limit of the test for one iteration at most. In a test with one to eight equally
    # bright sources in tiny masks it was above it for up to 3 and 5 iterations in a row, and
    # once for 13. The price of 10 is up to 15 times more iterations where a mask misses
    # sources: the model update goes on with their sidelobes.
    "max_iter_divergence": 10,
    # A source between the pixels has components of both signs on many of them, and its
    # restored image keeps errors. Measured in four mosaics with 40 such sources of up to 5 Jy
    # and a noise of 0.1 mJy: with the list 9 or 10 updates to a residual of 4.5 times the
    # noise and errors at the noise, near the sources, too; without it errors of 6 to 8 mJy
    # after 20 updates. In one field with four such sources, four on pixels and no noise: 10
    # updates and errors of 1e-8 of the brightest source with it, 30 updates and 3e-3 without.
    # A list that stays empty costs less than 1 % of the time.
    "max_point_sources": 100,
    # Only Stokes I. Asp starts with wide components that have the shape of the residual. In
    # a plane with both signs they add false flux, on the scales that no baseline measures,
    # if only the positive part gets them. Measured without noise on a nebula with structure
    # of both signs in Q and U (true flux of I, Q and U: 168, 2.1 and 0.3 Jy). After 14
    # updates the model had 5.4 and 4.3 Jy in Q and U with positive components and 0.9 and
    # -0.4 Jy with both signs; with the wrong beam 1.0 and -0.1 Jy in V, which was empty. In
    # I it had 29 Jy with positive components and 18 Jy with both signs.
    "asp_residual_component_positive_only": None,
    # The automatic mask follows the emission closely. With 0.995 no component of Asp fits
    # into it whose FWHM is more than a third of its width: a part of the broad emission
    # stays in the residual, and the image keeps a negative bowl around the source. Measured
    # with noise on a radio galaxy of 5 arcmin, in two channels, with the beams of the VLA.
    # The rms error of Stokes I in per cent of the peak was 0.033 and 0.127 with 0.995, 0.027
    # and 0.102 with 0.9, 0.028 and 0.082 with 0.7, 0.032 and 0.076 with 0.5 and 0.029 and
    # 0.073 with 0. A low value puts more false flux beside the source: 11, 11, 22, 42 and
    # 34 mJy in the first channel, of 3.4 Jy. The run times were about the same. A mosaic
    # with broader emission had the same errors with 0.995, 0.9 and 0.7 and took a third
    # longer with the two lower values. With 0.5 one of its model updates diverged.
    "asp_min_mask_coverage": 0.7,
}


def psf_fraction(max_psf_sidelobe, psf_sidelobe_factor=PSF_SIDELOBE_FACTOR):
    """The clamped PSF fraction of ``threshold_per_cycle`` for a recorded PSF sidelobe.

    Parameters
    ----------
    max_psf_sidelobe : float
        The ``max_psf_sidelobe`` a ``max_iter = 0`` run records, in units of
        the PSF peak.
    psf_sidelobe_factor : float, optional
        Factor on the sidelobe.

    Returns
    -------
    float
        ``psf_sidelobe_factor * max_psf_sidelobe`` clamped to
        ``[MIN_PSF_FRACTION, MAX_PSF_FRACTION]``.
    """
    return min(
        max(psf_sidelobe_factor * max_psf_sidelobe, MIN_PSF_FRACTION), MAX_PSF_FRACTION
    )


def predicted_imaging_cycles(
    peak_residual, reference_level, psf_fraction, *, input_checked=False
):
    """Imaging cycles that bring the peak residual down to ``reference_level``.

    Parameters
    ----------
    peak_residual : float
        Peak residual of the dirty image of the plane, ``P0`` (Jy).
    reference_level : float
        The stopping threshold for noise free data, the thermal noise for
        noisy data (Jy).
    psf_fraction : float
        The PSF fraction ``f`` of ``threshold_per_cycle``, in ``(0, 1)``.

    input_checked : bool, optional
        Skip validation of unchanged policy checked by the calling layer.
        Measured residual values are checked on each prediction.

    Returns
    -------
    int
        ``ceil(ln(P0 / reference_level) / ln(1 / f))``, at least 1.

    Raises
    ------
    ValueError
        For a non positive peak or level, or ``f`` outside ``(0, 1)``.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
            check_cycle_heuristic_parameters,
        )

        check_cycle_heuristic_parameters(locals())

    # These are measured/derived values; a checked policy cannot certify them.
    from astroviper.utils.value_checks import require_finite_real

    require_finite_real("peak_residual", peak_residual, positive=True, scalar=True)
    require_finite_real("reference_level", reference_level, positive=True, scalar=True)
    if peak_residual <= reference_level:
        return 1
    return max(
        1,
        int(
            math.ceil(
                math.log(peak_residual / reference_level) / math.log(1.0 / psf_fraction)
            )
        ),
    )


def alma_cycle_control_params(
    max_psf_sidelobe,
    peak_residual,
    threshold,
    *,
    gain=0.1,
    noisy=False,
    thermal_noise=None,
    max_iter=200000,
    primary_beam_limit=0.2,
    input_checked=False,
):
    """``cycle_control_params`` for an ALMA single field cube.

    Parameters
    ----------
    max_psf_sidelobe : float
        The ``max_psf_sidelobe`` a ``max_iter = 0`` run records for the channel.
    peak_residual : float
        Peak residual of the dirty image of the channel (Jy), Stokes I.
    threshold : float or sequence of float
        Stopping threshold of a noise free run (Jy), a little above the
        numerical floor of the imaging cycle (for example 1.2 times the peak
        of the residual the imager leaves for the true model), one value or
        one per Stokes plane (the first, Stokes I, sets the predicted
        cycles); not used when ``noisy`` (the entropy stop ends the clean at
        the noise).
    gain : float, optional
        CLEAN loop gain; 0.2 halves the iterations, with a smaller margin of
        the divergence test.
    noisy : bool, optional
        Data dominated by thermal noise: threshold 0, the entropy stop and a
        cap on the iterations of a model update.
    thermal_noise : float, optional
        The thermal noise of a Stokes I plane (Jy); required when ``noisy``.
    max_iter : int, optional
        Total iteration budget of a plane.
    primary_beam_limit : float, optional
        Primary beam mask cutoff.

    input_checked : bool, optional
        Skip validation of unchanged policy checked by the calling layer.
        Measured residual values are checked on each prediction.

    Returns
    -------
    dict
        Every key of ``cycle_control_params`` with Python numbers.

    Raises
    ------
    ValueError
        For ``noisy`` without a positive ``thermal_noise``, or an invalid
        observable (see :func:`predicted_imaging_cycles`).
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
            check_cycle_heuristic_parameters,
        )

        check_cycle_heuristic_parameters(locals())

    fraction = psf_fraction(max_psf_sidelobe)
    params = {
        "max_iter": int(max_iter),
        "primary_beam_limit": float(primary_beam_limit),
        "gain": float(gain),
        "psf_sidelobe_factor": PSF_SIDELOBE_FACTOR,
        "min_psf_fraction": MIN_PSF_FRACTION,
        "max_psf_fraction": MAX_PSF_FRACTION,
        "max_iter_divergence": 1,
    }
    if noisy:
        cycles = predicted_imaging_cycles(peak_residual, thermal_noise, fraction)
        params.update(
            {
                "threshold": 0.0,
                "max_cycles": NOISY_CYCLE_SAFETY * cycles,
                "max_iter_per_cycle": NOISY_MAX_ITER_PER_CYCLE,
                "entropy_stop": True,
            }
        )
    else:
        thresholds = [float(value) for value in np.atleast_1d(threshold)]
        cycles = predicted_imaging_cycles(peak_residual, thresholds[0], fraction)
        params.update(
            {
                "threshold": thresholds[0] if np.ndim(threshold) == 0 else thresholds,
                "max_cycles": cycles + EXTRA_CYCLES,
                "max_iter_per_cycle": -1,
                "entropy_stop": False,
            }
        )
    return params


def noisy_cycle_control_params(
    point_spread_function_xds,
    *,
    n_sigma=NOISY_N_SIGMA,
    gain=NOISY_GAIN,
    max_iter=200000,
    primary_beam_limit=0.2,
    input_checked=False,
):
    """``cycle_control_params`` for noisy data from the PSF pass of the cube.

    * ``threshold``: ``n_sigma`` times the theoretical point source
      sensitivity of every channel and Stokes plane, 0 for a plane without
      data (infinite sensitivity). The sensitivity is a noise level only when
      ``WEIGHT`` holds absolute ``1 / sigma**2`` weights.
    * ``threshold_tolerance``: ``THRESHOLD_TOLERANCE``; a plane stops once the
      peak of its fresh residual inside the clean mask is at most
      ``threshold * (1 + THRESHOLD_TOLERANCE)``.
    * ``polarization_threshold_fraction``:
      ``POLARIZATION_THRESHOLD_FRACTION``, the code default 0, as in the
      measured runs: every Stokes plane has its own stop level.
    * ``psf_sidelobe_factor``: ``NOISY_PSF_SIDELOBE_FACTOR``; the imager
      makes the PSF fraction of every plane from its ``max_psf_sidelobe``.
    * ``max_cycles``: ``NOISY_MAX_CYCLES``, a safety limit; the threshold
      stops the imaging.
    * ``max_iter_per_cycle`` -1, no cap: a cap of 100 did not converge on 4
      of the 10 training skies and cost 1.4 to 4.5 times as much, a cap of
      1000 did not converge on the bright ngVLA core sky, and with a cap the
      iterations follow the run to run noise of the residual updates
      (measured).
    * ``entropy_stop`` False: at 3 sigma the entropy stop had no material
      effect on accuracy and cost 14 to 20 percent more on ALMA C-3 and the
      VLA D, 6 to 13 percent less on the bright ALMA C-8 sky and the ngVLA
      core (measured); untested with ``threshold_tolerance``.
    * ``exact_psf_subtraction`` False, the code default (a decision; measured,
      the option fails the paired accuracy test on the bright ALMA C-3 sky
      while closer to the truth, worsens the Gaussian on the VLA C line skies
      and raises the peak memory on ALMA C-8 from about 4 to 7.3 GiB).

    Measured (RADPS Memo 13; Hogbom) on simulated noisy cubes of ALMA C-3
    (100 GHz) and C-8 (950 GHz), the VLA in D (45 GHz) and C (33 GHz) and the
    ngVLA core (41 GHz, 10 h), with ``max_psf_sidelobe`` 0.034 to 0.20: the
    training skies (seed 1001; the bright VLA C sky is limited by its w term
    floor and not judged, the bright VLA D and ngVLA core skies are judged
    only with a floor allowance above the threshold) and five held out line
    skies (seed 2001), one run each. Accuracy was judged on the Stokes I
    point sources; the flux of the Gaussian source was reported, not judged
    (errors of -33 to +7 percent). The held out bright skies converged but
    are off grid limited and not judged; the shifted training layout (seed
    1201) and the ngVLA core plus spiral were not run.

    Parameters
    ----------
    point_spread_function_xds : xarray.Dataset
        The result of
        :func:`~astroviper.distributed_applications.imaging.point_spread_function_cube_single_field.point_spread_function_cube_single_field`:
        ``SENSITIVITY`` with dims ``(frequency, polarization)``.
    n_sigma : float, optional
        Threshold in units of the sensitivity of the plane.
    gain : float, optional
        CLEAN loop gain.
    max_iter : int, optional
        Total iteration budget of a plane.
    primary_beam_limit : float, optional
        Primary beam mask cutoff.

    input_checked : bool, optional
        Skip validation of unchanged policy checked by the calling layer.
        Measured residual values are checked on each prediction.

    Returns
    -------
    dict
        Every key of ``cycle_control_params`` with Python numbers; ``threshold``
        is a per channel threshold, a nested list of shape
        ``(n_frequency, n_polarization)`` in the order of the dataset's
        ``frequency`` and ``polarization`` coordinates.

    Raises
    ------
    ValueError
        For a non positive ``n_sigma``.
    """
    if not input_checked:
        from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
            check_cycle_heuristic_parameters,
        )

        check_cycle_heuristic_parameters(locals())

    sensitivity = point_spread_function_xds["SENSITIVITY"].transpose(
        "frequency", "polarization"
    )
    return {
        "max_iter": int(max_iter),
        "max_cycles": NOISY_MAX_CYCLES,
        "threshold": np.nan_to_num(
            n_sigma * np.asarray(sensitivity, dtype=float), posinf=0.0
        ).tolist(),
        "threshold_tolerance": THRESHOLD_TOLERANCE,
        "polarization_threshold_fraction": POLARIZATION_THRESHOLD_FRACTION,
        "gain": float(gain),
        "psf_sidelobe_factor": NOISY_PSF_SIDELOBE_FACTOR,
        "min_psf_fraction": MIN_PSF_FRACTION,
        "max_psf_fraction": MAX_PSF_FRACTION,
        "max_iter_per_cycle": -1,
        "max_iter_divergence": 1,
        "primary_beam_limit": float(primary_beam_limit),
        "entropy_stop": False,
        "exact_psf_subtraction": False,
    }
