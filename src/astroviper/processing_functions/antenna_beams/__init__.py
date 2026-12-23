"""Antenna beams and apertures, for imaging, simulation and direct use.

A beam starts from a beam model (:mod:`.beam_models`): an Airy disk
(:func:`airy_disk_model`), a beam polynomial
(:func:`read_beam_polynomial_coefficients`) or a Zernike aperture
(:func:`read_aperture_polynomial_coefficients`,
:func:`fit_aperture_polynomial_coefficients`).

* :func:`symmetric_beam_image` makes the voltage or power beam of the first two
  on the pixels of an image;
* the ``make_*_jones_beam`` functions make the Jones matrix image of each, with
  its parallactic angles for an aperture, and :func:`make_mueller_matrix` the
  Mueller matrix image of two of them;
* :func:`evaluate_beam_models` prepares a list of models for the simulator.
"""

from astroviper.processing_functions.antenna_beams.aperture_polynomial_fit import (
    fit_aperture_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.beam_models import (
    airy_disk_model,
    read_aperture_polynomial_coefficients,
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.jones_beams import (
    evaluate_beam_models,
    make_airy_jones_beam,
    make_mueller_matrix,
    make_polynomial_jones_beam,
    make_zernike_jones_beam,
)
from astroviper.processing_functions.antenna_beams.symmetric_beams import (
    symmetric_beam_image,
)

__all__ = [
    "airy_disk_model",
    "evaluate_beam_models",
    "fit_aperture_polynomial_coefficients",
    "make_airy_jones_beam",
    "make_mueller_matrix",
    "make_polynomial_jones_beam",
    "make_zernike_jones_beam",
    "read_aperture_polynomial_coefficients",
    "read_beam_polynomial_coefficients",
    "symmetric_beam_image",
]
