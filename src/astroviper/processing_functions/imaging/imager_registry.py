"""The registry of the imagers: ``IMAGERS`` maps each imager's name to its class."""

from astroviper.processing_functions.imaging.config_check.common import ImagingMode
from astroviper.processing_functions.imaging.imager_continuum_mvc_mosaic import (
    ImagerContinuumMvcMosaic,
)
from astroviper.processing_functions.imaging.imager_continuum_mvc_single_field import (
    ImagerContinuumMvcSingleField,
)
from astroviper.processing_functions.imaging.imager_continuum_mvc_wide_field import (
    ImagerContinuumMvcWideField,
)
from astroviper.processing_functions.imaging.imager_continuum_single_field import (
    ImagerContinuumSingleField,
)
from astroviper.processing_functions.imaging.imager_cube_mosaic import (
    ImagerCubeMosaic,
)
from astroviper.processing_functions.imaging.imager_cube_single_field import (
    ImagerCubeSingleField,
)
from astroviper.utils.interface import make_registry

IMAGERS = make_registry(
    ImagerCubeSingleField,
    ImagerCubeMosaic,
    ImagerContinuumSingleField,
    ImagerContinuumMvcSingleField,
    ImagerContinuumMvcWideField,
    ImagerContinuumMvcMosaic,
)


def imaging_mode(imager):
    """The imaging mode of a registered imager.

    Parameters
    ----------
    imager : str
        Key of the imager in :data:`IMAGERS`.

    Returns
    -------
    ImagingMode
        Spectral imaging kind and field layout of the imager.
    """
    return ImagingMode(IMAGERS[imager].imaging_kind, IMAGERS[imager].field_layout)


def imager_name(mode, continuum_mode=None, beam_models=False):
    """The name of the registered imager of an imaging mode.

    Parameters
    ----------
    mode : ImagingMode
        Spectral imaging kind and field layout
        (:class:`~astroviper.processing_functions.imaging.config_check.common.ImagingMode`).
    continuum_mode : str or None, optional
        The ``continuum_mode`` of a continuum imager; ``None`` for a cube.
    beam_models : bool, optional
        Whether the image is made with beam models of the antennas. Only the
        imagers count whose constant ``uses_beam_models`` fits.

    Returns
    -------
    str
        The imager's key in :data:`IMAGERS`.

    Raises
    ------
    ValueError
        If no imager of ``mode`` has this ``continuum_mode``.
    """
    names = {
        IMAGERS[name].continuum_mode: name
        for name in IMAGERS
        if imaging_mode(name) == mode
        and IMAGERS[name].uses_beam_models in (None, bool(beam_models))
    }
    if continuum_mode not in names:
        raise ValueError(
            f"continuum_mode must be one of {tuple(names)}"
            f"{' with beam_models' if beam_models else ''}; "
            f"received {continuum_mode!r}."
        )
    return names[continuum_mode]
