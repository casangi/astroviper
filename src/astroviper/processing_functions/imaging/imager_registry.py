"""The registry of the imagers: ``IMAGERS`` maps each imager's name to its class."""

from astroviper.processing_functions.imaging.imager_continuum_mvc_single_field import (
    ImagerContinuumMvcSingleField,
)
from astroviper.processing_functions.imaging.imager_continuum_single_field import (
    ImagerContinuumSingleField,
)
from astroviper.processing_functions.imaging.imager_cube_single_field import (
    ImagerCubeSingleField,
)
from astroviper.utils.interface import make_registry

IMAGERS = make_registry(
    ImagerCubeSingleField, ImagerContinuumSingleField, ImagerContinuumMvcSingleField
)


def imager_name(mode, continuum_mode=None):
    """The name of the registered imager of an imaging mode.

    Parameters
    ----------
    mode : ImagingMode
        Spectral imaging kind and field layout
        (:class:`~astroviper.processing_functions.imaging.config_check._common.ImagingMode`).
    continuum_mode : str or None, optional
        The ``continuum_mode`` of a continuum imager; ``None`` for a cube.

    Returns
    -------
    str
        The imager's key in :data:`IMAGERS`.

    Raises
    ------
    ValueError
        If no imager of ``mode`` has this ``continuum_mode``.
    """
    accepted = []
    for name, imager in IMAGERS.items():
        if (imager.imaging_kind, imager.field_layout) != (
            mode.imaging_kind,
            mode.field_layout,
        ):
            continue
        if imager.continuum_mode == continuum_mode:
            return name
        accepted.append(imager.continuum_mode)
    raise ValueError(
        f"continuum_mode must be one of {tuple(accepted)}; received {continuum_mode!r}."
    )
