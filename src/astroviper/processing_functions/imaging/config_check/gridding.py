"""Read-only checks of gridding recipes before allocating image grids."""

from astroviper.processing_functions.imaging.config_check.common import (
    require_integer,
    require_mapping,
)
from astroviper.utils.value_checks import require_finite_real


def check_gridder(gridder):
    """Require a name of the gridder registry.

    Parameters
    ----------
    gridder : str
        A key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`.

    Returns
    -------
    type
        The gridder's class.

    Raises
    ------
    ValueError
        For any other value, a gridder class included.
    """
    from astroviper.processing_functions.imaging.gridders.gridder_registry import (
        GRIDDERS,
    )

    if not isinstance(gridder, str) or gridder not in GRIDDERS:
        raise ValueError(f"gridder must be one of {tuple(GRIDDERS)}, got {gridder!r}.")
    return GRIDDERS[gridder]


def check_beam_of_gridder(config):
    """Require what a gridder that applies a beam (``applies_beam``) makes its beam from.

    Parameters
    ----------
    config : mapping
        The parameters of a function with a ``gridder``. A function that makes images
        from the data needs ``beam_models``; so one without this parameter, as for a
        continuum image or for the PSF alone, cannot take such a gridder. A residual
        update needs ``setup_products`` that were made for the same kind of gridder, and
        Measurement Sets ``ps_xdt`` with the geometry that was made with them.

    Raises
    ------
    KeyError
        If a table of the beams or the geometry is missing.
    ValueError
        If ``beam_models`` are missing, or for an unknown gridder.
    """
    gridder = config["gridder"]
    gridder_class = check_gridder(gridder)
    applies_beam = gridder_class.applies_beam
    has_tables = "gcf_xds" in (config.get("setup_products") or {})
    if applies_beam and not has_tables and config.get("beam_models") is None:
        raise ValueError(
            f"gridder={gridder!r} applies a beam to the data and needs beam_models. A "
            "function without this parameter cannot use it; a residual update needs the "
            "setup_products that were made with beam_models."
        )
    if has_tables and not applies_beam:
        raise ValueError(
            f"gridder={gridder!r} applies no beam, but setup_products has the gcf_xds of "
            "a gridder that does: its weight matrix has another beam."
        )
    if has_tables:
        gcf_xds = config["setup_products"]["gcf_xds"]
        needed = ["ROUND_BEAM"] + ["A_TERM"] * ("a_term" in gridder_class.gcf_terms)
        missing = [
            f"setup_products['gcf_xds'].{name}"
            for name in needed
            if gcf_xds is None or name not in gcf_xds
        ] + [
            f"ps_xdt[{name!r}]['tangent_plane_geometry_xds']"
            for name, ms_xdt in (config.get("ps_xdt") or {}).items()
            if "tangent_plane_geometry_xds" not in ms_xdt.children
        ]
        if missing:
            raise KeyError(
                f"gridder={gridder!r} needs {' and '.join(missing)}: imaging_setup with the "
                "same gridder makes them."
            )
    if config.get("psf_beam_overlap") and not applies_beam:
        raise ValueError(
            f"psf_beam_overlap=True needs a gridder that applies a beam, got {gridder!r}."
        )


def check_gridding_kernel_parameters(params):
    """Check the recipe schema without constructing a numerical kernel.

    Parameters
    ----------
    params : mapping or None
        Explicit kernel settings. Missing keys retain the builder's defaults.

    Notes
    -----
    The production builder caches kernels by their recipe, so this preflight
    and later gridding reuse the same design. No image or visibility is read.
    """
    # --- Recognized recipe ---
    # Misspellings and false-like non-mappings must not select the default.
    if params is None:
        return
    require_mapping("gridding_kernel_params", params)

    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        CASA_GRIDDING_KERNEL_PARAMS,
        DEFAULT_GRIDDING_KERNEL_PARAMS,
    )

    unknown = set(params) - set(DEFAULT_GRIDDING_KERNEL_PARAMS)
    if unknown:
        raise ValueError(f"Unknown gridding_kernel_params keys: {sorted(unknown)}.")
    # CASA's fixed support and sampling apply to omitted keys of that type.
    defaults = (
        CASA_GRIDDING_KERNEL_PARAMS
        if params.get("type") == "prolate_spheroidal_casa"
        else DEFAULT_GRIDDING_KERNEL_PARAMS
    )
    recipe = {**defaults, **params}
    check_kernel_options(recipe["type"], recipe["interpolation"])

    # --- Table sampling ---
    # Stencils need an odd support and a positive integral sampling density.
    require_integer("kernel support", recipe["support"], minimum=3)
    if recipe["support"] % 2 == 0:
        raise ValueError("kernel support must be odd.")
    require_integer("kernel oversampling", recipe["oversampling"], minimum=1)

    # --- CASA support ---
    # The tabulated CASA spheroidal approximation is defined for support 7.
    if recipe["type"] == "prolate_spheroidal_casa":
        check_casa_support(recipe["support"])
        return


def check_kernel_padding(fft_padding):
    """Require a padding that leaves a design region below the alias boundary.

    Parameters
    ----------
    fft_padding : float
        Finite scalar padding factor of at least 1.05.
    """
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        MIN_DESIGN_PADDING,
    )

    if fft_padding is None:
        raise ValueError("This gridding kernel requires fft_padding >= 1.05.")
    padding = require_finite_real("fft_padding", fft_padding, scalar=True)
    if padding < MIN_DESIGN_PADDING:
        raise ValueError("This gridding kernel requires fft_padding >= 1.05.")


def check_gridding_kernel(gridder, params, *, fft_padding=None):
    """Check the gridder, its kernel recipe and the image-edge correction.

    Parameters
    ----------
    gridder : str
        A key of
        :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`.
    params : mapping or None
        Kernel recipe; None selects the production default.
    fft_padding : float or None, optional
        Padding factor of the uv grid.

    Raises
    ------
    ValueError
        For a gridder :func:`check_gridder` refuses, or a recipe or padding
        that the gridder does not support.
    """
    gridder_class = check_gridder(gridder)
    if params is not None:
        require_mapping("gridding_kernel_params", params)
    # The gridder caches its kernels, so the residual update reuses this one.
    gridder_class.make_gcf_xds(params, fft_padding)


def check_kernel_options(kernel_type, interpolation):
    """Check options shared by recipe builders and explicitly supplied tables.

    Parameters
    ----------
    kernel_type : str
        Kernel type registered by the production builder.
    interpolation : {'nearest', 'linear'}
        Lookup interpolation used for the kernel table.
    """
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        KERNEL_TYPES,
    )

    if kernel_type not in KERNEL_TYPES:
        raise ValueError(
            f"gridding_kernel_params['type'] must be one of {KERNEL_TYPES}."
        )
    if interpolation not in ("nearest", "linear"):
        raise ValueError("kernel interpolation must be 'nearest' or 'linear'.")


def check_casa_support(support):
    """Schwab's tabulated approximation is defined for exactly seven grid points.

    Parameters
    ----------
    support : int
        Stencil width, which must equal seven for the CASA kernel.
    """
    if support != 7:
        raise ValueError("prolate_spheroidal_casa requires kernel support=7.")
