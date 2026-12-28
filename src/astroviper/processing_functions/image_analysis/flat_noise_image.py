"""Interpret a frequency cube in the flat-noise convention."""

import numpy as np
import xarray as xr


def flat_noise_needs_beam(attrs):
    """Determine whether the sky pixels must be multiplied by the power beam.

    Parameters
    ----------
    attrs : mapping
        Attributes of the sky variable. Untagged input is already flat-noise.

    Returns
    -------
    bool
        Whether a reader needs the beam to recover the flat-noise pixels.
    """
    convention = attrs.get("sky_convention", "flat_noise")
    if convention not in ("flat_sky", "flat_noise"):
        raise ValueError(f"Unknown sky_convention {convention!r}")
    return convention == "flat_sky"


def flat_noise_image(sky, primary_beam=None, *, sky_attrs=None, out=None):
    """Return the apparent sky of a cube or a block of its pixels.

    Parameters
    ----------
    sky : xarray.DataArray or numpy.ndarray
        Sky pixels. Untagged cubes use the historical flat-noise convention.
    primary_beam : xarray.DataArray or numpy.ndarray, optional
        Power beam at the same pixels, required for a flat-sky input.
    sky_attrs : mapping, optional
        Attributes of the sky variable when reading a raw NumPy block.
        Defaults to the attributes of the input.
    out : numpy.ndarray, optional
        Explicit output buffer for NumPy blocks. May be the reader's scratch
        buffer. Changed in place.

    Returns
    -------
    xarray.DataArray or numpy.ndarray
        Flat-noise pixels. Multiplication preserves masked (NaN) pixels.
        A flat-noise input can share its data with the result.
    """
    attrs = sky_attrs if sky_attrs is not None else getattr(sky, "attrs", {})
    if isinstance(sky, xr.DataArray) and out is not None:
        raise ValueError("out is only supported for NumPy blocks")
    values = sky
    if flat_noise_needs_beam(attrs):
        if primary_beam is None:
            raise ValueError("sky_convention='flat_sky' requires a primary beam")
        if isinstance(sky, xr.DataArray) and isinstance(primary_beam, xr.DataArray):
            if set(sky.dims) != set(primary_beam.dims):
                raise ValueError(
                    "Sky and primary beam must have matching cube dimensions"
                )
            sky, primary_beam = xr.align(sky, primary_beam, join="exact", copy=False)
        if isinstance(sky, xr.DataArray) and "frequency_polynomial" in sky.dims:
            raise ValueError(
                "flat_noise_image requires channel pixels, not Taylor coefficients"
            )
        if out is None:
            values = sky * primary_beam
            if np.issubdtype(sky.dtype, np.floating):
                values = values.astype(sky.dtype, copy=False)
        else:
            values = np.multiply(sky, primary_beam, out=out)
    elif out is not None:
        if out is not sky:
            np.copyto(out, sky)
        return out
    if isinstance(values, xr.DataArray):
        values = values.assign_attrs(
            dict(
                attrs, sky_convention="flat_noise", primary_beam_convention="flat_noise"
            )
        )
    return values
