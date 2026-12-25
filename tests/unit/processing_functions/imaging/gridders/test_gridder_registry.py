"""The registry of the gridders maps each gridder's name to its class."""

from types import MappingProxyType

import pytest

from astroviper.processing_functions.imaging.gridders.a_projection.gridder_a_projection import (
    GridderAProjection,
)
from astroviper.processing_functions.imaging.gridders.anti_alias.gridder_anti_alias import (
    GridderAntiAlias,
)
from astroviper.processing_functions.imaging.gridders.aw_projection.gridder_aw_projection import (
    GridderAWProjection,
)
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.gridder_direct_fourier_transform import (
    GridderDirectFourierTransform,
)
from astroviper.processing_functions.imaging.gridders.gridder_base import Gridder
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from astroviper.processing_functions.imaging.gridders.w_projection.gridder_w_projection import (
    GridderWProjection,
)
from astroviper.utils.interface import Interface

METHODS = (
    "resolve_gridding_kernel_params",
    "make_gcf_xds",
    "grid_layout",
    "grid",
    "grid_uv_sampling",
    "degrid",
    "uv_to_image",
    "image_to_uv",
)


def test_registry_maps_the_names_to_the_gridders():
    assert list(GRIDDERS.items()) == [
        ("anti_alias", GridderAntiAlias),
        ("direct_fourier_transform", GridderDirectFourierTransform),
        ("w_projection", GridderWProjection),
        ("a_projection", GridderAProjection),
        ("aw_projection", GridderAWProjection),
    ]


@pytest.mark.parametrize("name", list(GRIDDERS))
def test_every_registered_gridder_is_an_interface_class_of_its_name(name):
    gridder = GRIDDERS[name]
    assert issubclass(gridder, Gridder)
    assert type(gridder) is Interface
    assert gridder.name == name
    assert gridder.normalization == "sum_of_weights"
    assert isinstance(gridder.gcf_terms, tuple)
    assert isinstance(gridder.applies_w_term, bool)
    assert isinstance(gridder.applies_beam, bool)
    assert gridder.n_power in (0, 1)
    for roles, normalization_role in (
        (gridder.grid_roles, "visibility_normalization"),
        (gridder.grid_uv_sampling_roles, "uv_sampling_normalization"),
    ):
        assert isinstance(roles, MappingProxyType)
        assert len(roles) == 2
        assert normalization_role in roles
    assert gridder.degrid_role is not None
    assert len(gridder.degrid_dims) == 2
    for method in METHODS:
        assert isinstance(gridder.__dict__[method], staticmethod)
