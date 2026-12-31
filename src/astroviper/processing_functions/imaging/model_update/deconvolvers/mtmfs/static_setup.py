"""Worker-portable MT-MFS setup for the effective Taylor PSF, not the residual."""

import numpy as np

MATRICES = ("MTMFS_HESSIAN", "MTMFS_INVERSE_HESSIAN", "MTMFS_CONDITION")
PATCHES = "MTMFS_RESPONSE_PATCHES"
SETUP_VARIABLES = (*MATRICES, PATCHES)
# Across *all* times and polarizations, not a separate allowance per plane.
PATCH_BUDGET = 4 * 1024**2


def setup_key(psf, scales, validated_key):
    """Reuse the preflight fingerprint; direct kernel callers need their own."""
    if validated_key is not None:
        return repr(validated_key)
    import hashlib

    digest = hashlib.blake2b(digest_size=32)
    for plane in psf:
        for order in plane:
            digest.update(np.ascontiguousarray(order).view(np.uint8))
    return repr((psf.shape, psf.dtype.str, tuple(scales), digest.hexdigest()))


def cached_basis(dataset, key):
    """A missing member invalidates the whole group, including optional patches."""
    if not all(name in dataset for name in MATRICES):
        return False
    meta = dataset[MATRICES[0]].attrs
    if PATCHES in dataset:
        # A legacy Taylor-pair bank is already compatible for one or two
        # terms. For higher orders rebuild it before passing it to C++.
        ns = dataset.sizes["mt_scale"]
        if dataset.sizes["mt_pair"] != (2 * dataset.sizes["mt_row"] - 1) * (
            ns * (ns + 1) // 2
        ):
            return False
    return meta.get("setup_key") == key and meta.get("has_patches") == (
        PATCHES in dataset
    )


def save_plane(dataset, key, result, tt, pp, ntime, npol):
    """Allocate only the small factors and (if affordable) cropped PSF responses."""
    fields = [
        (MATRICES[0], "hessian", ("mt_scale", "mt_row", "mt_col")),
        (MATRICES[1], "inverse_hessian", ("mt_scale", "mt_row", "mt_col")),
        (MATRICES[2], "hessian_condition_number", ("mt_scale",)),
    ]
    if "_response_patches" in result:
        fields.append((PATCHES, "_response_patches", ("mt_pair", "mt_patch_pixel")))
    if tt == pp == 0:
        for name in SETUP_VARIABLES:
            if name in dataset:
                del dataset[name]
    for name, field, dims in fields:
        values = result[field]
        if tt == pp == 0:
            dataset[name] = (
                ("time", "polarization", *dims),
                np.empty((ntime, npol, *values.shape), dtype=values.dtype),
            )
        dataset[name].data[tt, pp] = values
    # Only publish a complete setup, even if one of the native calls raises.
    if (tt, pp) == (ntime - 1, npol - 1):
        dataset[MATRICES[0]].attrs.update(setup_key=key, has_patches=PATCHES in dataset)
