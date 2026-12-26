"""Shared imaging rules, independent of the parameter-check entry points.

Callers decide when a rule applies and whether a value must be supplied. These
predicates validate original values without converting or changing configuration.
"""

import math

import numpy as np

from astroviper.processing_functions.imaging.config_check.common import (
    require_boolean,
    require_integer,
    require_mapping,
)
from astroviper.utils.value_checks import require_finite_real

# -----------------------------------------------------------------------------
# Fractional beam support and weighting controls
# -----------------------------------------------------------------------------


def check_primary_beam_limit(value):
    """Require a finite scalar cutoff in the inclusive interval [0, 1].

    Parameters
    ----------
    value : float
        Finite scalar primary-beam cutoff in [0, 1].
    """
    limit = require_finite_real("primary_beam_limit", value, scalar=True)
    if not 0 <= limit <= 1:
        raise ValueError("primary_beam_limit must lie in [0, 1].")


def check_annulus_limits(value, *, name="annulus_limits"):
    """Require primary beam levels ``(lower, upper)`` with ``0 <= lower <= upper <= 1``.

    Equal levels are accepted: the pipeline's rule for the levels gives them
    for images of fewer than 20 pixels along ``m``.

    Parameters
    ----------
    value : sequence of float
        Two finite real levels.
    name : str, optional
        Parameter label included in errors.
    """
    limits = require_finite_real(name, value)
    if limits.shape != (2,):
        raise ValueError(f"{name} must hold two levels (lower, upper).")
    if not 0 <= limits[0] <= limits[1] <= 1:
        raise ValueError(f"{name} must satisfy 0 <= lower <= upper <= 1.")


def check_briggs_robust(value):
    """Require a finite scalar Briggs robustness within the supported [-2, 2].

    Parameters
    ----------
    value : float
        Finite scalar robustness in [-2, 2].
    """
    robust = require_finite_real("robust", value, scalar=True)
    if not -2 <= robust <= 2:
        raise ValueError("robust must be between -2 and 2.")


# -----------------------------------------------------------------------------
# Automatic mask
# -----------------------------------------------------------------------------


def check_auto_mask_params(value):
    """Require known ``auto_mask_params`` keys with values in range.

    Keys left out take the defaults of
    :func:`~astroviper.processing_functions.image_analysis.make_auto_mask.make_auto_mask`.
    ``sidelobe_threshold`` and ``negative_threshold`` may be ``None``.

    Parameters
    ----------
    value : mapping
        The automatic mask parameters.
    """
    from astroviper.processing_functions.image_analysis.make_auto_mask import (
        AUTO_MASK_DEFAULTS,
    )

    require_mapping("auto_mask_params", value)
    unknown = sorted(set(value) - set(AUTO_MASK_DEFAULTS))
    if unknown:
        raise ValueError(f"Unknown auto_mask_params keys: {unknown}.")

    for key in ("grow_prune", "fast_noise"):
        if key in value:
            require_boolean(key, value[key])
    if "grow_iterations" in value:
        require_integer("grow_iterations", value["grow_iterations"])

    # --- Numerical ranges ---
    # smooth_factor scales the smoothing kernel, which needs a width. cut_threshold is a
    # fraction of the smoothed peak: 0 keeps the whole reach of the kernel, 1 nothing.
    if "min_percent_change" in value:
        require_finite_real(
            "min_percent_change", value["min_percent_change"], scalar=True
        )
    if "smooth_factor" in value:
        require_finite_real(
            "smooth_factor", value["smooth_factor"], positive=True, scalar=True
        )
    for key in (
        "sidelobe_threshold",
        "noise_threshold",
        "low_noise_threshold",
        "negative_threshold",
        "min_beam_fraction",
    ):
        may_be_none = key in ("sidelobe_threshold", "negative_threshold")
        if key not in value or (value[key] is None and may_be_none):
            continue
        if require_finite_real(key, value[key], scalar=True) < 0:
            raise ValueError(f"{key} must not be negative.")
    if (
        "cut_threshold" in value
        and not 0
        < require_finite_real("cut_threshold", value["cut_threshold"], scalar=True)
        < 1
    ):
        raise ValueError("cut_threshold must lie in (0, 1).")


# -----------------------------------------------------------------------------
# Taylor-basis counts
# -----------------------------------------------------------------------------


def check_taylor_count(value, *, name="n_taylor_terms"):
    """Require a positive integer term count, rejecting Booleans and fractions.

    Parameters
    ----------
    value : int
        Strictly positive integral Taylor count; Booleans are rejected.
    name : str, optional
        Parameter label included in errors.

    Notes
    -----
    Backend-specific bounds are separate from this basic basis requirement.
    """
    try:
        require_integer(name, value, minimum=1)
    except ValueError as error:
        raise ValueError(f"{name} must be positive.") from error


# -----------------------------------------------------------------------------
# Shared restoration product selection
# -----------------------------------------------------------------------------


def check_restoration_output(value):
    """Require one restoration product selector for cube and continuum.

    Parameters
    ----------
    value : {"apparent", "primary_beam_corrected", "both"}
        Restored intensity products to compute. Booleans and aliases are rejected.

    Raises
    ------
    ValueError
        The selector is not one of the three supported strings.
    """
    if not isinstance(value, str) or value not in (
        "apparent",
        "primary_beam_corrected",
        "both",
    ):
        raise ValueError(
            "restoration_output must be 'apparent', 'primary_beam_corrected', or 'both'."
        )


def require_square_pixels(cell_size):
    """Return the one size of the pixels along ``l`` and ``m``.

    The clean beam of a restored image and the kernel of an automatic mask have one size
    of a pixel. With another one along ``m`` the beam gets a wrong area, and with it the
    integrated flux of every source is wrong by the ratio of the two sizes.

    Parameters
    ----------
    cell_size : sequence of float
        Cell sizes along ``l`` and ``m`` in radians; their signs are ignored.

    Returns
    -------
    float
        The size along ``l``, in radians.
    """
    along_l, along_m = (abs(float(size)) for size in cell_size)
    if not math.isclose(along_l, along_m, rel_tol=1e-6):
        arcsec = [round(math.degrees(size) * 3600.0, 6) for size in (along_l, along_m)]
        raise ValueError(
            "A restored image and an automatic mask need square pixels, not pixels of "
            f"{arcsec[0]} x {arcsec[1]} arcsec: give both axes of "
            "image_params['cell_size'] the same size."
        )
    return along_l


def check_restoring_beam(value):
    """Require an explicit target beam ``[major, minor, pa]`` in radians.

    Parameters
    ----------
    value : sequence of float
        FWHM of the major and minor axes and the position angle, in radians,
        as ``BEAM_FIT_PARAMS``, with ``major >= minor > 0`` and
        ``|pa| <= pi``. The caller handles ``None`` (no target).

    Raises
    ------
    TypeError
        The values are not real numbers.
    ValueError
        A string (tclean's ``'common'`` among them), not three values, a value
        that is not finite, an axis that is not positive, ``minor > major``, or
        ``|pa| > pi`` (a position angle in degrees).
    """
    if isinstance(value, str):
        raise ValueError(
            f"restoring_beam={value!r} is not supported; give [major, minor, pa] "
            "in radians. For tclean's 'common', pass common_beam of the Stokes I "
            "PSF beams (astroviper.processing_functions.image_analysis.common_beam)."
        )
    beam = require_finite_real("restoring_beam", value)
    if beam.shape != (3,):
        raise ValueError("restoring_beam must be [major, minor, pa] in radians.")
    if not beam[0] >= beam[1] > 0:
        raise ValueError("restoring_beam must have major >= minor > 0.")
    # Both PSF fits and common_beam give |pa| < pi: a larger one is in degrees.
    if not abs(beam[2]) <= math.pi:
        raise ValueError(
            f"restoring_beam position angle {beam[2]} is not in [-pi, pi]; give it "
            "in radians."
        )


def check_restoring_beam_within_image(restoring_beam, image_size, cell_size):
    """Require the major axis of a target beam to be smaller than the image.

    A larger one is arcseconds or degrees given as radians, or a common beam
    inflated by a failed PSF fit.

    Parameters
    ----------
    restoring_beam : sequence of float
        A target that :func:`check_restoring_beam` accepts.
    image_size : sequence of int
        Pixels along ``l`` and ``m``.
    cell_size : sequence of float
        Cell sizes along ``l`` and ``m`` in radians; their signs are ignored.
    """
    major = np.asarray(restoring_beam)[0]
    extent = np.min(image_size) * np.min(np.abs(cell_size))
    if major >= extent:
        raise ValueError(
            f"The restoring_beam major axis ({major} rad) is not smaller "
            f"than the image ({extent} rad); give the beam in radians."
        )


def check_restoring_beam_primary_beam_limit(value):
    """Require a cutoff of at least 1e-3 for a corrected restore to a target.

    The restore divides the residual by the primary beam before the transform
    to the target; near the nulls of the primary beam the quotients are large,
    and their float32 rounding spreads over the corrected image. Inside the 0.2
    region of an Airy beam the float32 corrected image differs from the
    float64 one by 2e-7 of its peak without a target, at any cutoff, and with
    one by 7e-7 at 1e-3, 4e-6 at 1e-4 and 6e-4 at 0. Callers apply the rule
    only with a target and primary-beam correction.

    Parameters
    ----------
    value : float
        Primary-beam cutoff of the restore, a fraction of the beam peak.
    """
    limit = require_finite_real("primary_beam_limit", value, scalar=True)
    if limit < 1e-3:
        raise ValueError(
            f"primary_beam_limit {limit} is below 1e-3: a primary-beam corrected "
            "restore to a restoring_beam divides the residual by the primary beam "
            "before taking it to the target, and the float32 rounding of the large "
            "quotients near the nulls of the primary beam spreads over the corrected "
            "image. Give primary_beam_limit >= 1e-3, or restoration_output='apparent'."
        )
