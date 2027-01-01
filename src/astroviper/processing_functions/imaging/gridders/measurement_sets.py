"""All Measurement Sets of an image for any gridder.

A :class:`~astroviper.processing_functions.imaging.gridders.gridder_base.LayeredGridder` makes
the FFTs of its w layers once for all Measurement Sets of a call: it gets them together. Every
other gridder gets one after the other, and one Taylor term after the other.
"""

import numpy as np

from astroviper.processing_functions.imaging.gridders.gridder_base import (
    LayeredGridder,
)
from astroviper.processing_functions.imaging.gridders.gridder_registry import GRIDDERS


def stokes_from_layers(gridder, ps_xdt, img_xds):
    """Whether the gridder can finish each correlation before starting the next one.

    For four correlations it can add the image of each directly to Stokes I, Q,
    U and V. With different correlations a later Measurement Set can still
    change the normalization of one that was already gridded.

    Parameters
    ----------
    gridder : str
        Registry name of the gridder.
    ps_xdt : mapping
        Measurement Sets of the image.
    img_xds : xarray.Dataset
        The image in the basis of the correlations.

    Returns
    -------
    bool
        Whether all four correlations go through the same set of w layers.
    """
    from astroviper.processing_functions.imaging.utils.imaging_polarization import (
        is_four_correlation_basis,
    )

    return (
        issubclass(GRIDDERS[gridder], LayeredGridder)
        and is_four_correlation_basis(img_xds.polarization.values)
        and len({tuple(ms.polarization.values) for ms in ps_xdt.values()}) == 1
    )


def grid_measurement_sets(
    gridder,
    ps_xdt,
    img_xds,
    gcf_xds,
    weights,
    time_map,
    frequency_map,
    polarization_map,
    grid,
    normalization,
    ms_data_group_in_name,
    fft_padding,
    processing_function_threads,
    *,
    channel_factor=None,
    uv_sampling=False,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Accumulate the weighted visibilities of all Measurement Sets of an image.

    Parameters
    ----------
    gridder : str
        Registry name of the gridder.
    ps_xdt : mapping of str to xarray.DataTree or xarray.Dataset
        Measurement Sets. They can have different correlations.
    polarization_map : mapping of str to numpy.ndarray
        ``{name: value}``, for each Measurement Set what
        :meth:`~astroviper.processing_functions.imaging.gridders.gridder_base.Gridder.grid`
        takes.
    img_xds, gcf_xds, weights, time_map, frequency_map, grid, normalization, ms_data_group_in_name, fft_padding, processing_function_threads, channel_factor, uv_sampling, fft_backend
        As for
        :meth:`~astroviper.processing_functions.imaging.gridders.gridder_base.LayeredGridder.grid_measurement_sets`.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    if issubclass(GRIDDERS[gridder], LayeredGridder):
        for sets in _with_equal_correlations(ps_xdt):
            GRIDDERS[gridder].grid_measurement_sets(
                sets,
                img_xds,
                gcf_xds,
                weights,
                time_map,
                frequency_map,
                polarization_map[next(iter(sets))],
                grid,
                normalization,
                ms_data_group_in_name,
                fft_padding,
                processing_function_threads,
                channel_factor=channel_factor,
                uv_sampling=uv_sampling,
                fft_backend=fft_backend,
                kernels=kernels,
            )
        return

    grid_method = (
        GRIDDERS[gridder].grid_uv_sampling if uv_sampling else GRIDDERS[gridder].grid
    )
    for name, ms_xdt in ps_xdt.items():
        weighted = None
        factors = [None] if channel_factor is None else channel_factor[name]
        for plane, factor in enumerate(factors):
            of_plane, grid_of_plane, sum_of_weights = weights[name], grid, normalization
            if factor is not None:
                planes = np.s_[:, plane : plane + 1]
                grid_of_plane = grid[planes]
                sum_of_weights = np.zeros_like(normalization[planes])
                # A gridder takes contiguous float64 weights, and grid=gpu no others. Those of
                # the data can have another type or another order in memory.
                is_ready = of_plane.dtype == np.float64 and of_plane.flags.c_contiguous
                if np.any(factor != 1.0) or not is_ready:
                    if weighted is None:
                        weighted = np.empty(of_plane.shape)
                    of_plane = np.multiply(of_plane, factor[:, None], out=weighted)
            grid_method(
                ms_xdt,
                img_xds,
                gcf_xds,
                weights=of_plane,
                time_map=time_map[name],
                frequency_map=frequency_map[name],
                polarization_map=polarization_map[name],
                grid=grid_of_plane,
                normalization=sum_of_weights,
                ms_data_group_in_name=ms_data_group_in_name,
                fft_padding=fft_padding,
                processing_function_threads=processing_function_threads,
                fft_backend=fft_backend,
                kernels=kernels,
            )
            if factor is not None:
                normalization[planes] += sum_of_weights


def degrid_measurement_sets(
    gridder,
    ps_xdt,
    img_xds,
    gcf_xds,
    grid,
    time_map,
    frequency_map,
    polarization_map,
    ms_data_group_in_name,
    ms_data_group_out_name,
    ms_data_group_out_modified,
    overwrite,
    fft_padding,
    processing_function_threads,
    description,
    *,
    channel_factor=None,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Predict the model visibilities of all Measurement Sets of an image.

    Parameters
    ----------
    gridder : str
        Registry name of the gridder.
    ps_xdt : mapping of str to xarray.DataTree or xarray.Dataset
        Measurement Sets, changed in place. They can have different correlations.
    polarization_map : mapping of str to numpy.ndarray
        ``{name: value}``, for each Measurement Set what
        :meth:`~astroviper.processing_functions.imaging.gridders.gridder_base.Gridder.degrid`
        takes.
    img_xds, gcf_xds, grid, time_map, frequency_map, ms_data_group_in_name, ms_data_group_out_name, ms_data_group_out_modified, overwrite, fft_padding, processing_function_threads, description, channel_factor, fft_backend
        As for
        :meth:`~astroviper.processing_functions.imaging.gridders.gridder_base.LayeredGridder.degrid_measurement_sets`.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    if issubclass(GRIDDERS[gridder], LayeredGridder):
        for sets in _with_equal_correlations(ps_xdt):
            GRIDDERS[gridder].degrid_measurement_sets(
                sets,
                img_xds,
                gcf_xds,
                grid,
                time_map,
                frequency_map,
                polarization_map[next(iter(sets))],
                ms_data_group_in_name,
                ms_data_group_out_name,
                ms_data_group_out_modified,
                overwrite,
                fft_padding,
                processing_function_threads,
                description,
                channel_factor=channel_factor,
                fft_backend=fft_backend,
                kernels=kernels,
            )
        return

    roles = ms_data_group_out_modified or {"correlated_data": "VISIBILITY_MODEL"}
    for name, ms_xdt in ps_xdt.items():
        total = None
        factors = [None] if channel_factor is None else channel_factor[name]
        for plane, factor in enumerate(factors):
            GRIDDERS[gridder].degrid(
                ms_xdt,
                img_xds,
                gcf_xds,
                grid if factor is None else grid[:, plane : plane + 1],
                time_map[name],
                frequency_map[name],
                polarization_map[name],
                ms_data_group_in_name=ms_data_group_in_name,
                ms_data_group_out_name=ms_data_group_out_name,
                ms_data_group_out_modified=ms_data_group_out_modified,
                # The gridder writes the visibilities of each plane into the same array.
                overwrite=overwrite or plane > 0,
                fft_padding=fft_padding,
                processing_function_threads=processing_function_threads,
                description=description,
                fft_backend=fft_backend,
                kernels=kernels,
            )
            if factor is None:
                continue
            visibility = ms_xdt[roles["correlated_data"]].values
            if np.any(factor != 1.0):
                visibility *= factor[:, None]
            if total is not None:
                total += visibility
            elif len(factors) > 1:
                total = visibility.copy()
        if total is not None:
            visibility[...] = total


def _with_equal_correlations(ps_xdt):
    """The Measurement Sets as ``{name: ms_xdt}``, in groups that have the same correlations in
    the same order."""
    groups = {}
    for name, ms_xdt in ps_xdt.items():
        correlations = tuple(ms_xdt.polarization.values.tolist())
        groups.setdefault(correlations, {})[name] = ms_xdt
    return groups.values()
