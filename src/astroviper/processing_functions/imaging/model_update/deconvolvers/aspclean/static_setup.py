"""Internal cube ASP setup. The PSF owner invalidates these variables when the PSF changes."""

import numpy as np

ASP_SETUP_VARIABLES = (
    "ASP_PSF_WIDTH",
    "ASP_SCALE_COUNT",
    "ASP_SCALE_SIZE",
    "ASP_SCALE_SPECTRUM_X",
    "ASP_SCALE_SPECTRUM_Y",
)


def scale_buffers(static_xds, shape, dtype, backend, width, largest):
    """Return writable NumPy buffers owned by static_xds (changed in place)."""
    import xarray as xr

    if not isinstance(static_xds, xr.Dataset):
        raise TypeError("static_xds must be an xarray.Dataset or None")
    nt, nf, npol, ny, nx = shape
    # ASP uses a delta plus at most four nonzero scales. The delta has no
    # spectrum. A separate count allows each PSF plane to use fewer scales.
    planes = (nt, nf, npol)
    dims = ("time", "frequency", "psf_polarization")
    layout = (
        (dims, planes, np.float64),
        (dims, planes, np.int32),
        (dims + ("asp_scale",), planes + (5,), np.float64),
        (
            dims + ("asp_nonzero_scale", "asp_kx"),
            planes + (4, nx // 2 + 1),
            np.complex128,
        ),
        (dims + ("asp_nonzero_scale", "asp_ky"), planes + (4, ny), np.complex128),
    )
    signature = (backend, str(dtype), width, largest, *shape)

    def valid(name, spec):
        if name not in static_xds:
            return False
        var = static_xds[name]
        axes, sizes, kind = spec
        return (
            var.dims == axes
            and var.shape == sizes
            and var.dtype == kind
            and isinstance(var.data, np.ndarray)
            and var.data.flags.c_contiguous
            and var.data.flags.aligned
            and var.data.flags.writeable
        )

    if not (
        all(
            valid(name, spec)
            for name, spec in zip(ASP_SETUP_VARIABLES, layout, strict=True)
        )
        and tuple(static_xds["ASP_PSF_WIDTH"].attrs.get("setup_signature", ()))
        == signature
    ):
        # Treat the basis as a unit: deleting even one variable invalidates
        # all planes. Do not drop unrelated variables owned by other stages.
        for name in ASP_SETUP_VARIABLES:
            if name in static_xds:
                del static_xds[name]
        for name, (axes, sizes, kind) in zip(ASP_SETUP_VARIABLES, layout, strict=True):
            static_xds[name] = (axes, np.zeros(sizes, dtype=kind))
        static_xds["ASP_PSF_WIDTH"].attrs["setup_signature"] = signature
    return tuple(static_xds[name].data for name in ASP_SETUP_VARIABLES)
