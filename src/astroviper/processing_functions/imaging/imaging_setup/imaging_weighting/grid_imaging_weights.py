import numpy as np


def _resolve_frequency_map(frequency_map, n_vis_chan, grid):
    """Return a validated ``int64`` channel map for the weight kernels.

    ``None`` yields the identity map. Every entry must name a plane of
    ``grid`` (first axis) and there must be one entry per visibility channel,
    because the C++ kernels index the grid with these values unchecked.
    """
    if frequency_map is None:
        chan_map = np.arange(n_vis_chan, dtype=np.int64)
    else:
        chan_map = np.ascontiguousarray(frequency_map, dtype=np.int64)
    if chan_map.shape != (n_vis_chan,):
        raise ValueError(
            "frequency_map must contain one grid-plane index per visibility "
            f"channel; received shape {chan_map.shape} for {n_vis_chan} channels."
        )
    n_chan_grid = grid.shape[0]
    if chan_map.size and (chan_map.min() < 0 or chan_map.max() >= n_chan_grid):
        raise ValueError(
            "frequency_map contains an index outside the imaging-weight grid "
            f"({n_chan_grid} channel planes)."
        )
    return chan_map


def grid_imaging_weights(
    grid: np.ndarray,
    sum_weight: np.ndarray,
    uvw: np.ndarray,
    data_weight: np.ndarray,
    freq_chan: np.ndarray,
    n_uv: list,
    delta_lm: list,
    # Ignored by the serial reference kernel (bit-reproducible sums); the
    # threads of kernels weights=fast, which gives the reference's bits.
    processing_function_threads: int = 1,
    frequency_map: np.ndarray | None = None,
    *,
    truncate_uv_cells: bool = False,
    kernels: str | dict | None = None,
):
    """
    Grid per-visibility *data weights* onto a UV grid.

    This is a thin Python wrapper that prepares mapping arrays and basic parameters,
    and then calls the serial C++ kernel
    :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights_cpp.grid_imaging_weights`.

    Parameters
    ----------
    grid : np.ndarray (float64/32), shape (n_chan, n_pol, n_u, n_v)
        Output UV-plane grid of *accumulated data weights*. Updated in-place.
        For each (channel, polarization), nearest-cell mode adds the
        per-visibility data weight at the rounded (u, v) pixel and its
        conjugate location. CASA continuum mode truncates the shifted
        coordinates, skips cell index 0 on either axis, and accepts the direct
        and conjugate cells independently.
    sum_weight : np.ndarray (float64), shape (n_chan, n_pol)
        Per-(channel, polarization) sum of gridded data weights. Updated in-place.
        Nearest-cell mode adds ``2 * weight`` when both Hermitian cells are in
        bounds. CASA continuum mode adds ``weight`` for each independently
        accepted direct or conjugate cell, hence either ``weight`` or
        ``2 * weight``.
    uvw : np.ndarray (float64), shape (n_time, n_baseline, 3)
        UVW coordinates in meters for each time and baseline. Only the
        u and v components ([..., 0] and [..., 1]) are used here.
    data_weight : np.ndarray (float64), shape (n_time, n_baseline, n_vis_chan, n_pol)
        Per-visibility *data weights* (e.g., 1/variance). The kernel currently
        uses polarization index 0 (see Notes).
    freq_chan : np.ndarray (float64), shape (n_vis_chan,)
        Sky frequencies (Hz) for each visibility channel used to scale
        meters -> wavelengths and to compute UV pixel coordinates.
    n_uv : tuple(int, int)
        Target padded image size in pixels along (u, v). This is also
        the UV grid size.
    delta_lm : tuple(float, float)
        Pixel scale (Δl, Δm) in radians along the two image axes.
    processing_function_threads : int, default ``1``
        Threads of the call. The reference kernel is serial and ignores the
        count, so its sums are bit-reproducible. With ``kernels``
        ``"weights=fast"`` the calls that the fast kernel takes run on that
        many threads, at least one and at most the CPUs of the process and
        one per 2**15 samples, with the reference's bits at every count.
        With ``"weights=gpu"`` the count changes neither the GPU's work nor
        its bits; it keeps its meaning for the calls that run on the CPU.
    frequency_map : np.ndarray (int64), shape (n_vis_chan,), optional
        Grid plane (image channel) each visibility channel accumulates into.
        ``None`` (default) uses the identity map, i.e. the grid has one plane
        per visibility channel. Pass the map returned by
        :func:`~astroviper.processing_functions.imaging.utils.frequency_mapping.map_visibility_frequencies_to_image`
        when the visibility channels are a subset of, or offset from, the
        image frequency axis. An all-zero map accumulates all visibility
        channels into one continuum plane.
    truncate_uv_cells : bool, default ``False``
        If True, use CASA continuum integer truncation after shifting UV
        coordinates into the grid domain. If False, use nearest-cell assignment.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    None
        The function operates in-place on ``grid`` and ``sum_weight``.

    Notes
    -----
    * Polarization handling: the wrapper enforces
      ``assert data_weight.shape[3] < 3`` and the kernel currently grids only
      polarization 0. If you intend to combine polarizations (e.g., average PP
      and QQ), adjust the polarization logic in the C++ kernel accordingly.
    * Cell assignment defaults to nearest-cell ``floor(x + 0.5)``. CASA's
      continuum path instead truncates the shifted coordinate toward zero;
      select that behavior with ``truncate_uv_cells=True``.
    """
    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights_cpp import (
        grid_imaging_weights as grid_imaging_weights_cpp,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        grid_imaging_weights_cpp = resolve(kernels, "weights", "grid_imaging_weights")

    chan_map = _resolve_frequency_map(frequency_map, data_weight.shape[2], grid)

    # Only PP or (PP, QQ) is supported here; adjust if more pols are added later.
    assert data_weight.shape[3] < 3, "Polarization should be PP or PP, QQ."

    # Dispatch to the C++ kernel (updates grid and sum_weight in-place).
    grid_imaging_weights_cpp(
        grid,
        sum_weight,
        uvw,
        freq_chan,
        chan_map,
        data_weight,
        np.asarray(n_uv, dtype=np.int64),
        np.asarray(delta_lm, dtype=np.float64),
        processing_function_threads=processing_function_threads,
        truncate_uv_cells=truncate_uv_cells,
    )


def degrid_imaging_weights(
    grid_imaging_weight,
    uvw,
    data_weight,
    briggs_factors,
    freq_chan,
    n_uv,
    delta_lm,
    # Ignored by the serial reference kernel; the threads of kernels
    # weights=fast, which gives the reference's bits.
    processing_function_threads: int = 1,
    frequency_map: np.ndarray | None = None,
    *,
    truncate_uv_cells: bool = False,
    kernels: str | dict | None = None,
):
    """
    Sample a UV *imaging weight grid* at each visibility's (u, v) to form
    per-visibility imaging weights (e.g., natural/Briggs/robust).

    This is a thin Python wrapper around the serial C++ kernel
    :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights_cpp.degrid_imaging_weights`.

    Parameters
    ----------
    grid_imaging_weight : np.ndarray (float64/32), shape (n_chan, n_pol, n_u, n_v)
        UV-plane *imaging weight grid* (already constructed; typically real).
    uvw : np.ndarray (float64), shape (n_time, n_baseline, 3)
        UVW coordinates in meters.
    data_weight : np.ndarray (float64), shape (n_time, n_baseline, n_vis_chan, n_pol)
        Used as the starting point before applying the UV-grid-based reweighting.
    briggs_factors : np.ndarray (float64), shape (2, n_grid_chan, n_pol)
        Pre-computed Briggs/robust factors. The per-sample denominator is:
        ``briggs_factors[0, grid_chan, pol] * grid_imaging_weight + briggs_factors[1, grid_chan, pol]``.
    freq_chan : np.ndarray (float64), shape (n_vis_chan,)
        Frequencies (Hz) of visibility channels.
    n_uv : tuple(int, int)
        UV grid size in pixels along (u, v).
    delta_lm : tuple(float, float)
        Image pixel scale (Δl, Δm) in radians.
    processing_function_threads : int, default ``1``
        As for :func:`grid_imaging_weights`.
    frequency_map : np.ndarray (int64), shape (n_vis_chan,), optional
        Grid plane (image channel) each visibility channel samples for both the
        density grid and Briggs factors; must be the same map used to grid the
        weights. ``None`` (default) uses the identity map. An all-zero map lets
        every visibility channel sample one collapsed continuum plane.
    truncate_uv_cells : bool, default ``False``
        If True, sample the CASA continuum truncated UV cell. If False, sample
        the nearest UV cell used by cube and continuum weighting.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    imaging_weight : np.ndarray (float64), shape like ``data_weight``
        The per-visibility imaging weights after sampling the UV grid and
        applying the Briggs/robust denominator.

    Notes
    -----
    * The polarization map is currently single-pol. If you have more
      polarizations, extend ``pol_map`` accordingly.
    * The output is initialized to zero. Out-of-grid samples therefore remain
      zero; in nearest-cell mode, so do samples whose conjugate cell is off the
      grid, which are not gridded; in CASA continuum mode, samples landing on
      cell index 0 on either axis are also skipped. In-grid samples retain
      their natural weight when the corresponding density-grid value is zero
      or NaN.
    """
    from astroviper.processing_functions.imaging.imaging_setup.imaging_weighting.grid_imaging_weights_cpp import (
        degrid_imaging_weights as degrid_imaging_weights_cpp,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        degrid_imaging_weights_cpp = resolve(
            kernels, "weights", "degrid_imaging_weights"
        )

    # Keep the Python-to-C++ boundary zero-copy: producers must supply the
    # native, contiguous density grid expected by the kernel.
    grid_imaging_weight = np.asarray(grid_imaging_weight)
    if grid_imaging_weight.dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise TypeError(
            "grid_imaging_weight must have native float32 or float64 dtype; received "
            f"{grid_imaging_weight.dtype}."
        )
    if not grid_imaging_weight.flags.c_contiguous:
        raise ValueError("grid_imaging_weight must be C-contiguous.")

    chan_map = _resolve_frequency_map(
        frequency_map, data_weight.shape[2], grid_imaging_weight
    )

    # Single-pol degrid by default (extend to >1 if needed).
    pol_map = (np.arange(0, 1)).astype(int)

    # Output array mirrors data_weight shape.
    imaging_weight = np.zeros(data_weight.shape, dtype=np.double)

    # Dispatch to the C++ kernel (in-place update of imaging_weight).
    degrid_imaging_weights_cpp(
        imaging_weight,
        grid_imaging_weight,
        briggs_factors,
        uvw,
        freq_chan,
        chan_map,
        pol_map,
        data_weight,
        np.asarray(n_uv, dtype=np.int64),
        np.asarray(delta_lm, dtype=np.float64),
        processing_function_threads=processing_function_threads,
        truncate_uv_cells=truncate_uv_cells,
    )

    return imaging_weight
