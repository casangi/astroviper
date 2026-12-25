"""Exact visibilities of point sources through the beams of the antennas.

The simulator predicts its visibilities with this package, which does not import
the simulator or the imagers.

* :mod:`.point_source_visibilities` has the equation and its NumPy implementation;
* :mod:`.calculate_visibilities_cpp` calls the C++ kernel of
  :mod:`.visibility_kernel_cpp`;
* :mod:`.component_flux` checks the flux and the direction of sources.
"""

from astroviper.processing_functions.visibility_prediction.component_flux import (
    as_correlation_flux,
)

__all__ = ["as_correlation_flux"]
