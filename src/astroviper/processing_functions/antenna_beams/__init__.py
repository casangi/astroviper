"""Antenna beams, for imaging, simulation and direct use.

A beam starts from a beam model (:mod:`.beam_models`): an Airy disk
(:func:`airy_disk_model`), a beam polynomial
(:func:`read_beam_polynomial_coefficients`) or a Zernike aperture, one model of
an ``.arm.zarr`` store
(:func:`~astroviper.utils.io.antenna_response_model.load_antenna_response_model`)
or a fit to holography maps (:func:`fit_aperture_polynomial_coefficients`).

* :func:`symmetric_beam_image` makes the voltage or power beam of the first two
  on the pixels of an image;
* :func:`make_jones_beam` makes the image of the Jones matrix of any of them, for
  the parallactic angles of an antenna, and :func:`make_mueller_matrix` that of
  the Mueller matrix of two antennas;
* :func:`pack_beam_models` prepares a list of models for the exact visibilities
  (:mod:`~astroviper.processing_functions.visibility_prediction`);
* :mod:`.round_beam` makes one round power beam for all antennas of an array;
* :mod:`.beam_checks` finds the model of each antenna and checks the models against
  the data.
"""

from astroviper.processing_functions.antenna_beams.aperture_polynomial_fit import (
    fit_aperture_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.beam_models import (
    airy_disk_model,
    read_beam_polynomial_coefficients,
)
from astroviper.processing_functions.antenna_beams.jones_beams import (
    make_jones_beam,
    make_mueller_matrix,
    pack_beam_models,
)
from astroviper.processing_functions.antenna_beams.symmetric_beams import (
    symmetric_beam_image,
)

__all__ = [
    "airy_disk_model",
    "fit_aperture_polynomial_coefficients",
    "make_jones_beam",
    "make_mueller_matrix",
    "pack_beam_models",
    "read_beam_polynomial_coefficients",
    "symmetric_beam_image",
]
