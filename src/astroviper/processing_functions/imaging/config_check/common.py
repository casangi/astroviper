"""Mode context and small, read-only numerical validation helpers."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ImagingMode:
    """Identify both independent imaging axes.

    Parameters
    ----------
    imaging_kind : {"cube", "continuum"}
        Spectral imaging workflow.
    field_layout : {"single_field", "mosaic"}
        Field layout.
    """

    imaging_kind: str
    field_layout: str

    def __post_init__(self):
        if self.imaging_kind not in ("cube", "continuum"):
            raise ValueError("imaging_kind must be 'cube' or 'continuum'.")
        if self.field_layout not in ("single_field", "mosaic"):
            raise ValueError("field_layout must be 'single_field' or 'mosaic'.")

    def require_supported(self):
        """Reject a mode that no registered imager implements."""
        from astroviper.processing_functions.imaging.imager_registry import (
            IMAGERS,
            imaging_mode,
        )

        if self not in map(imaging_mode, IMAGERS):
            raise NotImplementedError(
                f"{self.imaging_kind} {self.field_layout} imaging is not implemented."
            )


CUBE_SINGLE_FIELD = ImagingMode("cube", "single_field")
CUBE_MOSAIC = ImagingMode("cube", "mosaic")
CONTINUUM_SINGLE_FIELD = ImagingMode("continuum", "single_field")
CONTINUUM_MOSAIC = ImagingMode("continuum", "mosaic")


def require_mapping(name, value):
    """Require a mapping without copying or filling it.

    Parameters
    ----------
    name : str
        Parameter label included in errors.
    value : object
        Original object, which must implement the mapping interface.

    Returns
    -------
    mapping
        The original validated mapping, without copying or inserting keys.

    Raises
    ------
    TypeError
        The supplied object does not implement the mapping interface.
    """
    from collections.abc import Mapping

    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    return value


def require_integer(name, value, *, minimum=0, allow_minus_one=False):
    """Require an integer count, optionally allowing the documented -1 sentinel.

    Parameters
    ----------
    name : str
        Parameter label included in errors.
    value : int
        Integral count; Boolean values are rejected.
    minimum : int, optional
        Inclusive lower bound, default zero.
    allow_minus_one : bool, optional
        Also accept the sentinel -1 independently of the lower bound.

    Raises
    ------
    TypeError
        The supplied value is Boolean or not integral.
    ValueError
        The count is below the permitted minimum and is not an allowed sentinel.
    """
    from numbers import Integral

    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f"{name} must be an integer, got {value!r}.")
    if allow_minus_one and value == -1:
        return
    if value < minimum:
        suffix = ", or -1" if allow_minus_one else ""
        raise ValueError(f"{name} must be >= {minimum}{suffix}, got {value!r}.")


def require_boolean(name, value):
    """Require a Boolean rather than a truthy string or number.

    Parameters
    ----------
    name : str
        Parameter label included in errors.
    value : bool
        Python or NumPy Boolean; numbers and truthy strings are rejected.

    Raises
    ------
    TypeError
        The supplied value is not a Python or NumPy Boolean.
    """
    import numpy as np

    if not isinstance(value, bool | np.bool_):
        raise TypeError(f"{name} must be a bool.")


def imaging_weighting_scope(params):
    """Resolve the execution scope without modifying the supplied configuration.

    Natural weighting needs no uv-density grid and always uses the local path,
    independently of a supplied local/global scope. Other methods retain their
    explicit scope; the default is ``"local"``. Validate supplied values before
    calling this resolver so irrelevant settings cannot conceal malformed input.

    Parameters
    ----------
    params : mapping
        Validated imaging-weight configuration.

    Returns
    -------
    str
        Effective local/global execution scope, without changing ``params``.
    """
    if params.get("weighting", "natural") == "natural":
        return "local"
    return params.get("weighting_scope", "local")


def selected_frequency_mask(frequencies, requested_frequencies):
    """Select source channels assigned to requested image frequencies.

    Parameters
    ----------
    frequencies : array-like
        One-dimensional source channel coordinates in Hz.
    requested_frequencies : array-like
        Requested image or execution-block frequencies in Hz.

    Returns
    -------
    numpy.ndarray of bool
        Mask with the source frequency shape identifying selected channels.

    Notes
    -----
    Cube and continuum imaging use the same nearest-channel half cells, allowing
    shifted execution blocks and channel averaging. The supplied coordinates are
    not changed.
    """
    import numpy as np

    frequencies = np.asarray(frequencies)
    requested = np.asarray(requested_frequencies)
    if not frequencies.size or not requested.size:
        return np.zeros(frequencies.shape, dtype=bool)

    from graphviper.graph_tools.coordinate_utils import map_to_nearest_coordinate

    return map_to_nearest_coordinate(frequencies, requested) >= 0


def configured_imager(config, *, mode):
    """The imager class of a configuration.

    The application takes the user's ``continuum_mode`` and ``beam_models``;
    its graph nodes and the map task's step take the registry name of the
    imager it resolved (``imager``).

    Parameters
    ----------
    config : mapping
        A configuration with ``imager``, the registry name of an imager, or
        with ``continuum_mode`` and, for an imager that uses them,
        ``beam_models``, or with neither.
    mode : ImagingMode
        Spectral imaging kind and field layout.

    Returns
    -------
    type or None
        The registered imager whose constants declare what the mode supports;
        ``None`` for a continuum configuration that names no imager, as that of
        the functions that both continuum modes use.

    Raises
    ------
    ValueError
        If ``config`` names an imager that is not one of the mode.
    """
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_imager,
    )
    from astroviper.processing_functions.imaging.imager_registry import (
        IMAGERS,
        imager_name,
    )

    if mode.imaging_kind == "cube":
        return IMAGERS[imager_name(mode)]
    if "imager" in config:
        check_imager(config["imager"], imaging_kind=mode.imaging_kind)
        return IMAGERS[config["imager"]]
    if "continuum_mode" in config:
        has_beam_models = config.get("beam_models") is not None
        return IMAGERS[imager_name(mode, config["continuum_mode"], has_beam_models)]
    return None


def continuum_imaging_mode(imager):
    """The mode of a continuum imager, for a function that gets its name.

    Parameters
    ----------
    imager : str
        Registry name of the imager.

    Returns
    -------
    ImagingMode

    Raises
    ------
    ValueError
        If ``imager`` is not the name of a continuum imager.
    """
    from astroviper.processing_functions.imaging.config_check.param_check_model_update import (
        check_imager,
    )
    from astroviper.processing_functions.imaging.imager_registry import imaging_mode

    check_imager(imager, imaging_kind="continuum")
    return imaging_mode(imager)


def makes_channel_images(config, *, mode):
    """Whether the imager that a configuration names makes channel images.

    Parameters
    ----------
    config : mapping
        As for :func:`configured_imager`.
    mode : ImagingMode
        Spectral imaging kind and field layout.

    Returns
    -------
    bool
        ``images_channels`` of the imager; ``False`` when ``config`` names none.
    """
    imager = configured_imager(config, mode=mode)
    return imager is not None and imager.images_channels


def check_kernels(kernels):
    """Require a kernel selection whose implementations can run here.

    Parameters
    ----------
    kernels : str, dict or None
        Kernel implementations, as the distributed applications take them.
        ``None`` returns at once and imports nothing.

    Raises
    ------
    TypeError, ValueError
        A malformed value (the message names ``kernels``).
    ImportError
        A selected implementation is not built (or, for ``asp=gpu``, its host
        module ``_aspclean_dev_ext``, and for ``vis=gpu``, ``vis=fast``).
    RuntimeError
        A selected ``gpu`` implementation cannot find CuPy, NVRTC, the CUDA headers
        or cuFFT, or, for ``dft_image=gpu``, the fast imager built in this
        build's small-angle mode (no device is touched).
    OSError
        The ``trace`` directory cannot be written (it is made when it is
        missing, as the first trace line would make it).
    """
    if kernels is None:
        return
    from astroviper._kernels import check

    check(kernels)
