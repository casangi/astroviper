"""Exact visibilities of point sources through the beams of the antennas.

For the simulator and the imagers. This package imports neither of them.

* :mod:`.antenna_response` makes the beams, pointings and angles of the antennas
  of a Measurement Set ready, once for all sources;
* :mod:`.point_source_visibilities` has the equation, adds the visibilities of
  sources, and holds the NumPy implementation;
* :mod:`.calculate_visibilities_cpp` calls the C++ kernel of
  :mod:`.visibility_kernel_cpp`, or a faster one of :mod:`astroviper._kernels`;
* :mod:`.image_point_sources` gives the pixels of an image as point sources;
* :mod:`.point_source_list` is the list of the point sources of a sky model between its
  pixels;
* :mod:`.component_flux` checks the flux and the direction of sources;
* :mod:`.data_effects` gives Measurement Sets what the effects of measured data need.
"""

from astroviper.processing_functions.visibility_prediction.antenna_response import (
    make_antenna_response,
)
from astroviper.processing_functions.visibility_prediction.point_source_visibilities import (
    add_point_source_visibilities,
)

__all__ = ["add_point_source_visibilities", "make_antenna_response"]
