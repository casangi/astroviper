"""C++ (pybind11) gridder and degridder with the beams of the antennas."""

try:
    from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_grid_cpp._aw_projection_grid_ext import (
        aw_projection_degrid,
        aw_projection_grid,
    )
except ImportError as e:  # pragma: no cover - only when the extension was not built
    raise ImportError(
        "Failed to import the extension module of the gridder with a beam. "
        "Make sure it is compiled and available (pip install -e . --no-build-isolation)."
    ) from e

__all__ = ["aw_projection_degrid", "aw_projection_grid"]
