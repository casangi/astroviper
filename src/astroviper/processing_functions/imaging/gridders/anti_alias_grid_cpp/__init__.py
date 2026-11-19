"""
Anti-aliasing convolution gridder (C++ extension).
"""

try:
    from astroviper.processing_functions.imaging.gridders.anti_alias_grid_cpp._anti_alias_grid_ext import (
        anti_alias_degrid,
        anti_alias_grid,
        anti_alias_grid_uv_sampling,
    )
except ImportError as e:
    raise ImportError(
        "Failed to import anti-aliasing grid extension module. "
        "Make sure it is compiled and available."
    ) from e

__all__ = [
    "anti_alias_grid",
    "anti_alias_grid_uv_sampling",
    "anti_alias_degrid",
]
if __import__("os").environ.get("ASTROVIPER_KERNELS"):
    from astroviper._kernels import dispatch as _dispatch

    anti_alias_grid = _dispatch("grid", anti_alias_grid)
    anti_alias_grid_uv_sampling = _dispatch("grid", anti_alias_grid_uv_sampling)
    anti_alias_degrid = _dispatch("grid", anti_alias_degrid)
