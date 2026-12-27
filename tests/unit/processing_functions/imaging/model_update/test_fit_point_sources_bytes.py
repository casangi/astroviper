"""The memory of the fit of the point sources: the estimate against the measured peak."""

import numpy as np
import pytest

from astroviper.processing_functions.imaging.model_update.fit_point_sources import (
    fit_point_sources,
)
from astroviper.processing_functions.imaging.model_update.fit_point_sources_bytes import (
    fit_point_sources_bytes,
)
from astroviper.processing_functions.visibility_prediction.point_source_list import (
    PointSources,
    make_point_source_list,
    set_point_sources_of_channel,
)
from tests.unit.processing_functions.imaging import exact_small_field as field
from tests.unit.processing_functions.imaging.model_update.deconvolvers.test_deconvolver_bytes import (
    image_and_params,
    in_a_new_process,
    largest_memory,
    needs_peak,
)


def _measured_and_estimated(dtype, shape, n_side, threads):
    """The largest memory of a fit of ``n_side`` x ``n_side`` listed sources whose side lobes
    are above the level in the whole image, and the estimate, in bytes."""
    planes = image_and_params("hogbom", shape, dtype=dtype, widths=4 * [1.0])[0]
    img_xds = field.empty_image(list("IQUV"), image_size=shape)
    dims = planes.SKY_RESIDUAL.dims
    img_xds["SKY_RESIDUAL"] = (dims, planes.SKY_RESIDUAL.values)
    img_xds.SKY_RESIDUAL.attrs["sky_convention"] = "flat_noise"
    img_xds["SKY_MODEL"] = (dims, planes.SKY_MODEL.values)
    img_xds["PRIMARY_BEAM"] = (dims, np.ones((1, 1, 4, *shape), dtype))
    beam = [5.0 * field.CELL, 5.0 * field.CELL, 0.0]
    img_xds["BEAM_FIT"] = ((*dims[:3], "beam"), np.tile(beam, (1, 1, 4, 1)))
    img_xds.attrs["data_groups"] = {
        "residual": {
            "sky": "SKY_RESIDUAL",
            "primary_beam": "PRIMARY_BEAM",
            "beam_fit_params_point_spread_function": "BEAM_FIT",
        }
    }
    n_source = n_side**2
    make_point_source_list(img_xds, n_source)
    places = np.stack(
        np.meshgrid(*(np.linspace(9.3, n - 9.6, n_side) for n in shape)), axis=-1
    ).reshape(-1, 2)
    ra_dec = [field.source_ra_dec(field.CENTER, place, shape) for place in places]
    flux = np.outer(np.linspace(20.0, 10.0, n_source), [1.0, 0.1, 0.1, 0.1])
    set_point_sources_of_channel(img_xds, (0, 0), PointSources(flux, np.array(ra_dec)))
    found = {}
    measured = largest_memory(
        lambda: found.update(
            fit_point_sources(
                img_xds,
                img_xds.SKY_RESIDUAL.values,
                planes.POINT_SPREAD_FUNCTION.values,
                None,
                np.full((1, 1, 4), 1e-5),
                np.ones((1, 1, 4), bool),
                {"max_point_sources": n_source, "threshold": 1e-9},
                threads,
            )
        )
    )
    assert (found["n_fitted_point_sources"] == n_source).all()
    return measured, fit_point_sources_bytes(shape, n_source, dtype, threads)


@needs_peak
@pytest.mark.parametrize(
    "dtype, shape, n_side, threads",
    [
        # The equations need the most memory, and the threads.
        ("f4", (300, 330), 18, 1),
        ("f8", (1000, 1080), 5, 4),
    ],
)
def test_the_estimate_is_an_upper_limit(dtype, shape, n_side, threads):
    """It counts freed arrays that the C library can keep for the next ones. On some
    computers it gives them back at once."""
    measured, estimate = in_a_new_process(
        _measured_and_estimated, dtype, shape, n_side, threads
    )
    print(f"measured {measured / 1e6:.1f} MB, estimate {estimate / 1e6:.1f} MB")
    assert measured <= estimate <= 1.3 * measured + 64e6
