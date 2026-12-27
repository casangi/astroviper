"""The constants and the families of the imagers.

An imager holds the stages of one imaging mode that the imaging cycle calls:
the setup, the residual update, the combination of its parts, the automatic
mask, the statistics of the stop test, the model update, the accumulation
and installation of a continuum model, and the conclusion.
"""

from astroviper.utils.interface import Interface


class Imager(metaclass=Interface):
    """Base class of the two families of imagers.

    An interface class (:class:`~astroviper.utils.interface.Interface`): the
    constants declare an imager, and its static methods are called through
    the class. It declares no method, as the contract of each method differs
    between the families: the base class of each family declares its methods.

    Attributes
    ----------
    name : str or None
        Registry key of the imager.
    imaging_kind : str or None
        ``"cube"`` or ``"continuum"``.
    field_layout : str or None
        ``"single_field"`` or ``"mosaic"``.
    continuum_mode : str or None
        The ``continuum_mode`` of a continuum imager; ``None`` for a cube.
    uses_refinement_fraction : bool
        Whether its model updates clean the point sources that they know deeper than the
        rest (``cycle_control_params["refinement_fraction"]``).
    uses_beam_models : bool or None
        Whether the imager takes the beam model of each antenna
        (``beam_models``): ``True`` needs them, ``False`` has one round primary
        beam for all antennas, ``None`` takes both, as a cube.
    noise_is_threshold : bool
        Whether ``max_cycles="auto"`` takes the noise of a plane like a threshold: a few
        cycles more than it predicts, not several times as many
        (:func:`~astroviper.processing_functions.imaging.utils.cycle_control.resolve_max_cycles`).
    images_channels : bool or None
        Whether the imager forms one image per channel (a cube and an MVC
        continuum image, whose map tasks drop the channel-sized variables
        before the reduction) or grids all channels together (MFS).
    own_params : tuple of str
        The keys of ``imager_params`` that the imager reads: options that the
        other imagers do not have.
    gridded_data_group_name : str or None
        The data group of the Measurement Sets that the imager makes and
        grids. ``None``: it grids the data group that the user names.

    Notes
    -----
    The imagers form two families, by :attr:`imaging_kind`:

    ``"cube"``
        The subclasses of
        :class:`~astroviper.processing_functions.imaging.imager_cube_base.ImagerCube`,
        which image frequency planes;
        :func:`~astroviper.processing_functions.imaging.imaging_cycle.imaging_cycle`
        calls them.
    ``"continuum"``
        The subclasses of
        :class:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum`,
        which image Taylor terms; the driver
        :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.image_continuum_single_field`,
        its node tasks and their processing functions call them.
    """

    name = None
    imaging_kind = None
    field_layout = None
    continuum_mode = None
    uses_refinement_fraction = False
    uses_beam_models = None
    noise_is_threshold = False
    images_channels = None
    own_params = ()
    gridded_data_group_name = None
