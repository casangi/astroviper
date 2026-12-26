"""The effects of measured data that a prediction of visibilities can have.

The parameter ``data_effects`` of the imagers names them:

* ``"aberration"``: the motion of the Earth changes the distances of the sources from the
  phase centre. The baselines get this scale before the first prediction
  (:func:`~astroviper.processing_functions.coordinates.observation_geometry.scale_uvw_by_aberration`).
"""

from __future__ import annotations

from astroviper.processing_functions.coordinates.observation_geometry import (
    check_frequency_observer,
)

DATA_EFFECTS = ("aberration",)


def resolve_data_effects(data_effects):
    """The names in ``data_effects``, in the order of :data:`DATA_EFFECTS`.

    Parameters
    ----------
    data_effects : list of str or None
        ``None`` for no effect.

    Returns
    -------
    list of str
        A new list, with each name once.

    Raises
    ------
    TypeError
        If ``data_effects`` is not a list.
    ValueError
        For an unknown name.
    """
    if data_effects is None:
        return []
    if not isinstance(data_effects, list | tuple):
        raise TypeError(
            f"data_effects must be a list of names or None, got {data_effects!r}."
        )
    unknown = [name for name in data_effects if name not in DATA_EFFECTS]
    if unknown:
        raise ValueError(
            f"data_effects has the unknown names {unknown}; allowed are "
            f"{list(DATA_EFFECTS)}."
        )
    return [name for name in DATA_EFFECTS if name in data_effects]


def check_data_for_effects(ps_xdt, data_effects):
    """Refuse an effect if the Measurement Sets do not have the metadata that it needs.

    Parameters
    ----------
    ps_xdt : xarray.DataTree or dict
        Measurement Sets ``{name: node}``, which can be lazy.
    data_effects : list of str
        From :func:`resolve_data_effects`.

    Raises
    ------
    ValueError
        With the names of the effect and of the Measurement Set.
    """
    if "aberration" not in data_effects:
        return
    for ms_name, ms_xdt in ps_xdt.items():
        try:
            check_frequency_observer(ms_xdt)
        except ValueError as error:
            raise ValueError(
                f"The Measurement Set {ms_name!r} does not fit data_effects = "
                f"{data_effects}. {error}"
            ) from error
