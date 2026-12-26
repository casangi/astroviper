"""Shared fixtures of the tests of the gridders.

* ``n_fft``: counts the FFTs.
* ``one_uv_grid``: gives all channels the same uv grid.

Only pytest is imported at module level, as in ``tests/unit/conftest.py``.
"""

import pytest


@pytest.fixture
def n_fft(monkeypatch):
    """A list that gets an entry for each FFT."""
    from astroviper.processing_functions.imaging.normalization import fourier_transform

    calls = []

    def counted(transform):
        def count_and_transform(*args, **kwargs):
            calls.append(1)
            return transform(*args, **kwargs)

        return count_and_transform

    for name in ("ifft_uv_to_lm", "fft_lm_to_uv"):
        transform = counted(getattr(fourier_transform, name))
        monkeypatch.setattr(fourier_transform, name, transform)
    return calls


@pytest.fixture
def one_uv_grid(monkeypatch):
    """The same uv grid for all channels, so that the calls of these tests agree to more
    digits than the tables have."""
    from astroviper.processing_functions.imaging.gridders.aw_projection import (
        aw_projection_image,
    )

    monkeypatch.setattr(aw_projection_image, "beam_grid_size", lambda *_: (240, 256))
