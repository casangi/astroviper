"""Residual-update configuration, geometry, and weighting contracts."""

import re
from copy import deepcopy

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.config_check import (
    CONTINUUM_SINGLE_FIELD,
    CUBE_MOSAIC,
    CUBE_SINGLE_FIELD,
    check_driver_workflow,
    check_residual_update,
)
from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
    check_image_channels_have_data,
    check_selected_fields,
    warn_of_image_channels_beside_the_data,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS
from tests.unit.processing_functions.imaging.gridders.gridder_pointing_images import (
    GridderPointingImages,
)

WITHOUT_A_BEAM = [name for name, cls in GRIDDERS.items() if not cls.applies_beam]


@pytest.mark.parametrize("mode", [CONTINUUM_SINGLE_FIELD, CUBE_SINGLE_FIELD])
@pytest.mark.parametrize(
    "options,message",
    [
        ({"fft_backend": "missing"}, "fft_backend"),
        ({"gridder": "mosaic"}, "gridder"),
        ({"complex_dtype": "float64"}, "complex_dtype"),
        ({"image_params": {"image_size": [1, 8]}}, "at least 2"),
    ],
)
def test_shared_residual_options_fail_before_gridding(mode, options, message):
    with pytest.raises((ValueError, TypeError), match=message):
        check_residual_update(options, mode=mode)


@pytest.mark.parametrize("mode", [CONTINUUM_SINGLE_FIELD, CUBE_SINGLE_FIELD])
@pytest.mark.parametrize("gridder", WITHOUT_A_BEAM)
def test_every_registry_name_is_a_gridder(mode, gridder):
    check_residual_update({"gridder": gridder}, mode=mode)


@pytest.mark.parametrize("mode", [CONTINUUM_SINGLE_FIELD, CUBE_SINGLE_FIELD])
@pytest.mark.parametrize(
    "gridder",
    ["dft", "Anti_Alias", None, ["anti_alias"], GRIDDERS["direct_fourier_transform"]],
    ids=["dft", "case", "none", "list", "class"],
)
def test_a_gridder_that_is_not_a_registry_name_is_refused(mode, gridder):
    """The registry's names select a gridder; its classes do not."""
    with pytest.raises(
        ValueError, match=re.escape(f"gridder must be one of {tuple(GRIDDERS)}")
    ):
        check_residual_update({"gridder": gridder}, mode=mode)


@pytest.mark.parametrize("check", [check_residual_update, check_driver_workflow])
@pytest.mark.parametrize("continuum_mode", ["mfs", "mvc"])
@pytest.mark.parametrize("gridder", WITHOUT_A_BEAM)
def test_every_continuum_mode_takes_every_gridder(check, continuum_mode, gridder):
    check(
        {"gridder": gridder, "continuum_mode": continuum_mode},
        mode=CONTINUUM_SINGLE_FIELD,
    )


def test_a_gridder_with_a_beam_needs_the_beams_of_the_antennas(monkeypatch):
    """The parameters of a continuum image and of a PSF have no ``beam_models``. A
    residual update takes the products that the setup made for such a gridder, and only
    these."""
    monkeypatch.setitem(GRIDDERS, "with_beam", GridderPointingImages)
    for mode in (CONTINUUM_SINGLE_FIELD, CUBE_SINGLE_FIELD):
        for given in (
            {},
            {"beam_models": None, "setup_products": None},
            {"setup_products": {"antenna_responses": {}, "normalization_xds": None}},
        ):
            with pytest.raises(ValueError, match="'with_beam' .* needs beam_models"):
                check_residual_update({"gridder": "with_beam", **given}, mode=mode)

    round_beam = xr.Dataset({"ROUND_BEAM": (("frequency", "radius"), np.ones((1, 2)))})
    products = {"antenna_responses": {}, "normalization_xds": None}
    products["gcf_xds"] = round_beam
    for given in ({"beam_models": ["a.zarr"]}, {"setup_products": products}):
        check_residual_update({"gridder": "with_beam", **given}, mode=CUBE_SINGLE_FIELD)
    for name in WITHOUT_A_BEAM:
        with pytest.raises(ValueError, match=f"'{name}' applies no beam, but setup_"):
            check_residual_update(
                {"gridder": name, "setup_products": products}, mode=CUBE_SINGLE_FIELD
            )


def test_a_gridder_with_a_beam_needs_its_tables():
    round_beam = xr.Dataset({"ROUND_BEAM": (("frequency", "radius"), np.ones((1, 2)))})
    ps_xdt = xr.DataTree.from_dict(
        {"a/tangent_plane_geometry_xds": xr.Dataset(), "b/antenna_xds": xr.Dataset()}
    )
    for products, data, missing in (
        (
            {"gcf_xds": None},
            {},
            "'gcf_xds'].ROUND_BEAM and setup_products['gcf_xds'].A",
        ),
        (
            {"gcf_xds": round_beam},
            {},
            "needs setup_products['gcf_xds'].A_TERM: imaging_",
        ),
        (
            {"gcf_xds": round_beam.assign(A_TERM=1)},
            ps_xdt,
            "needs ps_xdt['b']['tangent",
        ),
    ):
        given = {"gridder": "aw_projection", "setup_products": products, "ps_xdt": data}
        with pytest.raises(KeyError, match=re.escape(missing)):
            check_residual_update(given, mode=CUBE_SINGLE_FIELD)


def test_missing_optional_fft_backend_fails_early(monkeypatch):
    import importlib

    original = importlib.import_module

    def unavailable(name, *args, **kwargs):
        if name == "pyfftw.interfaces.scipy_fft":
            raise ImportError("pyfftw unavailable")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", unavailable)
    with pytest.raises(ImportError, match="pyfftw"):
        check_residual_update({"fft_backend": "pyfftw"}, mode=CUBE_SINGLE_FIELD)


def test_mvc_time_restriction_is_mode_specific():
    config = {"continuum_mode": "mvc", "image_params": {"time_coords": [0.0, 1.0]}}
    with pytest.raises(ValueError, match="one image time plane"):
        check_residual_update(config, mode=CONTINUUM_SINGLE_FIELD)
    check_residual_update(config, mode=CUBE_SINGLE_FIELD)
    config["continuum_mode"] = "mfs"
    check_residual_update(config, mode=CONTINUUM_SINGLE_FIELD)


def test_continuum_mode_must_be_top_level():
    """Nested workflow selection is rejected instead of being silently ignored."""
    with pytest.raises(ValueError, match="must be supplied at the top level"):
        check_residual_update(
            {"image_params": {"continuum_mode": "mvc"}},
            mode=CONTINUUM_SINGLE_FIELD,
        )


@pytest.mark.parametrize("mode", [CONTINUUM_SINGLE_FIELD, CUBE_SINGLE_FIELD])
@pytest.mark.parametrize(
    "frequencies",
    [
        [1e9, 1e9],
        [1e9, 1.1e9, 1.1e9],
        [1.2e9, 1.1e9, 1e9],
        [1e9, 1.2e9, 1.1e9],
        np.array([2, 1], dtype=np.uint64),
    ],
)
def test_frequency_axis_must_be_strictly_increasing(mode, frequencies):
    original = deepcopy(frequencies)
    with pytest.raises(
        ValueError, match="frequency_coords must be strictly increasing"
    ):
        check_residual_update(
            {"image_params": {"frequency_coords": frequencies}}, mode=mode
        )
    np.testing.assert_array_equal(frequencies, original)


@pytest.mark.parametrize("mode", [CONTINUUM_SINGLE_FIELD, CUBE_SINGLE_FIELD])
@pytest.mark.parametrize(
    "frequencies",
    [[1e9], [1e9, 1.1e9, 1.4e9], np.array([1, 2], dtype=np.uint64)],
)
def test_increasing_and_single_channel_axes_are_accepted_unchanged(mode, frequencies):
    original = deepcopy(frequencies)
    check_residual_update(
        {"image_params": {"frequency_coords": frequencies}}, mode=mode
    )
    np.testing.assert_array_equal(frequencies, original)


@pytest.mark.parametrize(
    "image,message",
    [
        ({"frequency_coords": [[1e9, 1.1e9]]}, "frequency_coords"),
        ({"nterms": 2}, "nterms"),
        ({"cell_size": [0.0, 1e-5]}, "cell_size"),
        ({"cell_size": [1e-5]}, "cell_size"),
        ({"phase_direction": [0.0, np.pi]}, "phase_direction"),
        ({"phase_direction": [0.0]}, "phase_direction"),
        ({"direction_reference": "galactic"}, "direction_reference.*'galactic'"),
        ({"direction_reference": "ICRS"}, "direction_reference.*'ICRS'"),
        ({"fft_padding": 11.0}, "fft_padding"),
        ({"fft_padding": 0.9}, "fft_padding"),
    ],
)
def test_invalid_geometry_rejected_without_changing_supplied_values(image, message):
    original = deepcopy(image)
    with pytest.raises(ValueError, match=message):
        check_residual_update(
            {"image_params": image},
            mode=CONTINUUM_SINGLE_FIELD if "nterms" in image else CUBE_SINGLE_FIELD,
        )
    assert image == original


def test_complete_cube_rejects_multiple_image_times():
    from tests.unit.processing_functions.imaging.config_check.test_full_validation import (
        configuration,
    )

    config = configuration()
    config["image_params"].update(n_taylor_terms=1, time_coords=[0.0, 1.0])
    config["deconvolver"] = "hogbom"
    with pytest.raises(ValueError, match="one image time plane"):
        check_residual_update(config, mode=CUBE_SINGLE_FIELD, require_complete=True)


COMPLETE_IMAGE_PARAMS = {
    "image_size": [8, 8],
    "cell_size": [-1e-5, 1e-5],
    "phase_direction": [1.0, 0.2],
    "frequency_coords": [1e9],
    "time_coords": [0.0],
    "polarization_coords": ["I"],
    "fft_padding": 1.2,
}
UNKNOWN = r"Unknown image_params: \['polarisation_coords'\]; known: \['cell_size', "


def test_an_unknown_image_parameter_of_a_mosaic_is_refused():
    config = {"image_params": {**COMPLETE_IMAGE_PARAMS, "polarisation_coords": ["I"]}}
    with pytest.raises(ValueError, match=UNKNOWN):
        check_residual_update(config, mode=CUBE_MOSAIC, require_complete=True)


def test_an_unknown_image_parameter_of_one_field_is_named_once(diagnostic_warnings):
    """Older scripts have keys without an effect, and still run."""
    config = {"image_params": {**COMPLETE_IMAGE_PARAMS, "polarisation_coords": ["I"]}}
    with diagnostic_warnings(match=UNKNOWN) as messages:
        check_residual_update(config, mode=CUBE_SINGLE_FIELD, require_complete=True)
    assert len(messages) == 1


def test_a_message_names_at_most_three_fields():
    fields = {f"field_{number:02d}" for number in range(49)}
    message = r"\['field_00', 'field_01', 'field_02'\] and 46 others\.$"
    with pytest.raises(ValueError, match=message):
        check_selected_fields(fields, mode=CUBE_SINGLE_FIELD)


@pytest.mark.parametrize(
    "image_frequencies, message",
    [
        (
            [3.0, 3.1],  # GHz
            "No data for 2 of 2 image channels, at 3e-09, 3.1e-09 GHz. The data have 2.98 "
            "to 3.12 GHz, and the channel nearest to the first of these is at 2.98 GHz. "
            "image_params['frequency_coords'] is in Hz, and channels without data must be "
            "left out of it.",
        ),
        (
            np.arange(3.0e9, 3.5e9, 0.02e9),
            "No data for 18 of 25 image channels, at 3.14, 3.16, 3.18 and 15 others GHz. "
            "The data have 2.98 to 3.12 GHz, and the channel nearest to the first of "
            "these is at 3.12 GHz.",
        ),
    ],
)
def test_every_channel_of_a_cube_needs_data(image_frequencies, message):
    data = [np.linspace(2.98e9, 3.04e9, 4), np.linspace(3.06e9, 3.12e9, 4)]
    check_image_channels_have_data(data, [3.0e9, 3.1e9])
    with pytest.raises(ValueError, match=re.escape(message)):
        check_image_channels_have_data(data, image_frequencies)


def test_channels_beside_their_data_are_named_once(diagnostic_warnings):
    """An image channel of 3.05 GHz whose nearest data are at 3.06 GHz. A difference of 1 Hz
    is rounding."""

    def sampling(*frequencies):
        return [
            {"reference_frequency": frequency, "frequency_range_hz": [lowest, highest]}
            for frequency, lowest, highest in frequencies
        ]

    with diagnostic_warnings() as messages:
        warn_of_image_channels_beside_the_data(sampling((3e9 + 1, 3e9, 3e9)))
    assert not messages
    with diagnostic_warnings() as messages:
        warn_of_image_channels_beside_the_data(
            sampling(
                (3e9, 2.9e9, 3.1e9), (3.05e9, 3.06e9, 3.07e9), (3.2e9, 3.1e9, 3.1e9)
            )
        )
    (warning,) = messages
    assert warning.message == (
        "2 of 3 image channels lie beside the channels of the data that belong to them. "
        "The first is at 3.05 GHz, and its data have 3.06 to 3.07 GHz."
    )


def test_unknown_weight_parameter_does_not_select_a_default():
    params = {"weighting": "natural", "robusst": 0.5}
    with pytest.raises(ValueError, match="Unknown imaging-weight parameters.*robusst"):
        check_residual_update(
            {"imaging_weights_params": params}, mode=CUBE_SINGLE_FIELD
        )
    assert params == {"weighting": "natural", "robusst": 0.5}


def test_selected_sample_list_requires_at_least_one_source_channel():
    from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
        check_selected_samples,
    )

    with pytest.raises(ValueError, match="no source channels"):
        check_selected_samples([])
    check_selected_samples([("ms", 0, 1e9)])


def test_delphi_rejects_unsupported_weighting_before_deriving_parameters():
    from astroviper.processing_functions.imaging.config_check.param_check_residual_update import (
        check_delphi_parameters,
    )

    with pytest.raises(ValueError, match="Delphi weighting"):
        check_delphi_parameters({"weighting": "briggs_abs"})
