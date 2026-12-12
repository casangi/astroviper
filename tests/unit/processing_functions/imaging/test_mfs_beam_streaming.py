"""Streaming MFS beam moments preserve the batched beam and Taylor equations."""

import weakref

import numpy as np
import pytest
import xarray as xr

from astroviper.processing_functions.imaging.imaging_setup_continuum_single_field import (
    _convert_primary_beam_to_reference_frequency,
)
from astroviper.processing_functions.imaging.primary_beam.make_primary_beam import (
    resolve_primary_beam_params,
)
from astroviper.utils.beam_models import airy_disk_model


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "primary_beam_params",
    [
        None,
        {"beam_model": airy_disk_model("alma", func="casa_airy")},
        {"telescope": "vla"},
    ],
    ids=["airy", "casa_airy", "evla"],
)
@pytest.mark.parametrize("nterms", [1, 2, 3, 4])
def test_streamed_beam_moments_match_dense_channel_sum(
    monkeypatch, dtype, primary_beam_params, nterms
):
    """Keep exact beam samples, independent weights, all times, and bounded storage."""
    import astroviper.processing_functions.imaging.primary_beam.continuum_primary_beam as beam

    # Reordered and repeated frequencies must contribute in the supplied order.
    frequencies = np.asarray([1.3, 0.8, 1.1, 1.3, 0.95, 1.0, 1.2]) * 1e9
    reference = 1e9
    polarizations = ["XX", "XY", "YX", "YY"]
    image_size = [17, 13]
    image = xr.Dataset(
        coords={
            "time": [0, 1],
            "frequency": frequencies,
            "polarization": polarizations,
            "l": (np.arange(image_size[0]) - image_size[0] // 2) * -2e-3,
            "m": (np.arange(image_size[1]) - image_size[1] // 2) * 2e-3,
        },
        attrs={"data_groups": {"residual": {}}},
    )
    values = np.random.default_rng(42).uniform(0.2, 3, (len(frequencies), 4))
    values *= np.logspace(-2, 2, len(frequencies))[:, None]
    values[1, 0] = 0
    values[:, -1] = 0  # A completely flagged polarization still has zero moments.
    weights = xr.DataArray(
        values,
        dims=("frequency", "polarization"),
        coords={"frequency": frequencies, "polarization": polarizations},
    )
    model = resolve_primary_beam_params(primary_beam_params or {})["beam_model"]
    evaluate = beam.iter_continuum_primary_beam_planes
    axes = (image.l.values, image.m.values)
    dense_beam = np.stack(list(evaluate(frequencies, model, *axes, dtype)))
    reference_beam = next(evaluate([reference], model, *axes, dtype))
    x = (frequencies - reference) / reference
    expected_numerator = np.stack(
        [
            np.sum(
                dense_beam[:, None, :, :]
                * values[:, :, None, None]
                * x[:, None, None, None] ** order,
                axis=0,
            )
            for order in range(nterms)
        ]
    )
    expected_moments = np.stack(
        [
            np.sum(values * x[:, None] ** order, axis=0)
            for order in range(2 * nterms - 1)
        ]
    )
    calls = []
    previous_storage = None

    def evaluate_one_channel(frequencies, *args, **kwargs):
        nonlocal previous_storage
        iterator = evaluate(frequencies, *args, **kwargs)
        for frequency in frequencies:
            # No previous channel plane may survive until the next evaluation.
            assert previous_storage is None or previous_storage() is None
            result = next(iterator)
            previous_storage = weakref.ref(result)
            calls.append(frequency)
            yield result
            del result

    monkeypatch.setattr(
        beam, "iter_continuum_primary_beam_planes", evaluate_one_channel
    )
    result = _convert_primary_beam_to_reference_frequency(
        image,
        primary_beam_params=primary_beam_params,
        reference_frequency=reference,
        n_taylor_terms=nterms,
        float_dtype=dtype,
        channel_imaging_weight_sums=weights,
    )
    np.testing.assert_array_equal(calls, [*frequencies, reference])
    numerator = result.MFS_PRIMARY_BEAM_TAYLOR_NUMERATOR
    moments = result.MFS_PRIMARY_BEAM_FIT_MOMENTS
    assert numerator.dtype == moments.dtype == np.float64
    for time in range(image.sizes["time"]):
        np.testing.assert_allclose(
            numerator.isel(time=time), expected_numerator, rtol=2e-14, atol=1e-13
        )
        np.testing.assert_array_equal(moments.isel(time=time), expected_moments)
        np.testing.assert_array_equal(
            result.PRIMARY_BEAM_REFERENCE.isel(time=time),
            np.broadcast_to(reference_beam, (len(polarizations), *image_size)),
        )
    assert result.PRIMARY_BEAM_REFERENCE.dtype == dtype
