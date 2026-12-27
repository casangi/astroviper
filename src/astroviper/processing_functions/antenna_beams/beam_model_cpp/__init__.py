"""C++ (pybind11) evaluation of the packed beam models, of the images and of the simulator."""

try:
    from astroviper.processing_functions.antenna_beams.beam_model_cpp._beam_model_ext import (
        bessel_j1,
        bessel_j_over_x,
        sample_jones,
    )
except ImportError as e:  # pragma: no cover - only when the extension was not built
    raise ImportError(
        "Failed to import the beam model extension module. "
        "Make sure it is compiled and available (pip install -e . --no-build-isolation)."
    ) from e

__all__ = ["bessel_j1", "bessel_j_over_x", "sample_jones"]
