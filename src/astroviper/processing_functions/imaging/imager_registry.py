"""The registry of the imagers: ``IMAGERS`` maps each imager's name to its class."""

from astroviper.processing_functions.imaging.imager_cube_single_field import (
    ImagerCubeSingleField,
)
from astroviper.utils.interface import make_registry

IMAGERS = make_registry(ImagerCubeSingleField)
