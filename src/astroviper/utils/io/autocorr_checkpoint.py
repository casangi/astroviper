"""Per-image checkpoints of Autocorr-CLEAN's stationary correlation products."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from zipfile import BadZipFile

import fsspec
import numpy as np
from fsspec.implementations.local import LocalFileSystem

_ARRAYS = ("beam_fft", "bb", "wb", "wbb", "wwb", "wwbb", "support", "fitted")
_STATE = "_correlation_state"


def _read(stream, *, fresh_model=False):
    """Read numeric arrays and sparse lag lists without loading Python objects."""
    with np.load(stream, allow_pickle=False) as archive:
        state = {}
        for i, entry in enumerate(json.loads(archive["manifest"].item())):
            shape, dtype, digest, window, power = entry["signature"]
            if fresh_model and window == "initial_half_height":
                continue
            plane = {name: archive[f"{i}_{name}"] for name in _ARRAYS}
            if window == "initial_half_height":
                plane["initial_radius"] = tuple(entry["initial_radius"])
            else:
                window = tuple(window)
            plane["signature"] = (tuple(shape), dtype, digest, window, power)
            plane["basis"] = {(y, x): v for y, x, v in entry["basis"]}
            state[tuple(entry["index"])] = plane
        return state


def _write(stream, state):
    manifest = []
    arrays = {}
    for i, (index, plane) in enumerate(state.items()):
        entry = dict(index=list(map(int, index)), signature=plane["signature"])
        if "initial_radius" in plane:
            entry["initial_radius"] = plane["initial_radius"]
        entry["basis"] = [
            [int(y), int(x), float(v)] for (y, x), v in plane["basis"].items()
        ]
        manifest.append(entry)
        arrays.update({f"{i}_{name}": plane[name] for name in _ARRAYS})
    np.savez(stream, manifest=json.dumps(manifest), **arrays)


@contextmanager
def model_update_checkpoint(enabled, image_store, image, mode, *, fresh_model=False):
    """Resume a model update and atomically publish its state on successful exit.

    Each cube channel or continuum image owns its checkpoint. Coordinates
    distinguish chunks across repartitioning. The cleaner separately checks
    the actual PSF and basis controls before reusing a plane.

    Parameters
    ----------
    enabled : bool
        Whether the selected deconvolver retains correlation products.
    image_store : str or None
        Destination image. A sibling directory ending in ``.autocorr`` holds
        the checkpoints. An in-memory call can omit the store.
    image : xarray.Dataset
        Image passed to the processing function.
    mode : str
        Imaging mode used to partition checkpoints.
    fresh_model : bool, optional
        Start a new image model. An initial half-height window belongs to the
        model that measured it, even if the output path and PSF match.
    """
    if not enabled or image_store is None:
        yield
        return
    digest = hashlib.blake2b(digest_size=16)
    for name in ("time", "frequency", "polarization", "l", "m"):
        if name in image.coords:
            values = image.coords[name].values
            if values.dtype.hasobject:
                values = values.astype(str)
            digest.update(name.encode())
            digest.update(values.dtype.str.encode())
            digest.update(values.tobytes())
    fs, root = fsspec.core.url_to_fs(str(image_store).rstrip("/") + ".autocorr")
    path = f"{root}/v3-{mode}-{digest.hexdigest()}.npz"
    existing = fs.exists(path)
    if existing:
        try:
            with fs.open(path, "rb") as stream:
                image.encoding[_STATE] = _read(stream, fresh_model=fresh_model)
        except (BadZipFile, KeyError, ValueError, EOFError):
            # As in LibRA, an incomplete product set starts a fresh fit.
            from toolviper.utils import logger

            logger.warning(
                f"Reinitializing incomplete Autocorr-CLEAN checkpoint {path}"
            )
            image.encoding.pop(_STATE, None)
    try:
        yield
    except BaseException:
        image.encoding.pop(_STATE, None)
        raise
    state = image.encoding.pop(_STATE, {})
    # Publish the empty state too when a fresh model supersedes a checkpoint
    # but its first update makes no components. A later cycle may resume it.
    if not state and not (fresh_model and existing):
        return
    fs.makedirs(root, exist_ok=True)
    if isinstance(fs, LocalFileSystem):
        # Use the destination filesystem so rename is atomic across workers.
        stream = tempfile.NamedTemporaryFile(dir=root, delete=False)
        try:
            with stream:
                _write(stream, state)
            os.replace(stream.name, path)
        finally:
            if os.path.exists(stream.name):
                os.unlink(stream.name)
    else:
        with fs.transaction, fs.open(path, "wb") as stream:
            _write(stream, state)
