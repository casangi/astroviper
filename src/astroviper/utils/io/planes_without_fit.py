"""The beam of image planes without a beam fit, as ``tclean`` gives it."""

import numpy as np

# tclean's beam for every plane when no plane has a fit: a circle of 1e-6
# arcsec at 0 deg (SIImageStore::makeImageBeamSet).
NO_FIT_BEAM = (np.radians(1e-6 / 3600.0), np.radians(1e-6 / 3600.0), 0.0)


def planes_with_fit(beams):
    """Which planes have a beam fit: a finite beam with two positive axes.

    Parameters
    ----------
    beams : numpy.ndarray
        ``[major, minor, pa]`` along the last axis.

    Returns
    -------
    numpy.ndarray of bool
        The shape of ``beams`` without its last axis.
    """
    return np.isfinite(beams).all(axis=-1) & (beams[..., :2] > 0).all(axis=-1)


def fill_planes_without_fit(beams, no_fit_beam=None):
    """Give every plane without a fit the beam ``tclean`` gives it.

    ``tclean`` (``SIImageStore::makeImageBeamSet``) gives a plane without a fit
    (:func:`planes_with_fit`) the first beam of largest area of the planes with a
    fit, else ``no_fit_beam``.

    Parameters
    ----------
    beams : numpy.ndarray
        ``[major, minor, pa]`` along the last axis, the planes in C order.
    no_fit_beam : sequence of float, optional
        The beam of every plane when no plane has a fit, in the units of
        ``beams`` (:data:`NO_FIT_BEAM` in radians). ``None`` (default) leaves
        such beams as they are.

    Returns
    -------
    numpy.ndarray
        ``beams`` itself when there is nothing to fill, else a filled copy.
    """
    planes = np.reshape(beams, (-1, 3))
    fitted = planes_with_fit(planes)
    if fitted.all() or (not fitted.any() and no_fit_beam is None):
        return beams
    filled = planes.copy()
    if fitted.any():
        area = np.full(len(planes), -np.inf)
        area[fitted] = planes[fitted, 0].astype(np.float64) * planes[fitted, 1]
        filled[~fitted] = planes[np.argmax(area)]
    else:
        filled[:] = no_fit_beam
    return filled.reshape(np.shape(beams))
