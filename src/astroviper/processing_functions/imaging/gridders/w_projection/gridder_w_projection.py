"""The w-projection gridder: the direct Fourier transform, made with FFTs.

It makes the images and the visibilities of
:mod:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform`
in the same convention. With ``u, v, w`` in wavelengths and
``n = sqrt(1 - l**2 - m**2)``:

* prediction: ``V = sum over the pixels of M exp(+2 pi i (u l + v m + w (n - 1))) / n``;
* imaging: ``I = n sum over the samples of W V exp(-2 pi i (u l + v m + w (n - 1))) / sum of W``.

The results differ from these sums by the error of the gridding kernel
(:func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.map_error`)
along three axes: u, v and w.

Layers in w
-----------
The samples are gridded onto layers of constant w, with the same kernel along w
as along u and v: w stacking with a gridding kernel along w (Arras et al. 2021,
arXiv:2010.10122; Ye et al. 2022, arXiv:2101.11172). No kernel depends on w.

Let ``R`` be the largest ``1 - n`` of the pixels, so that ``n - 1`` goes from
``-R`` to 0. The w term of a sample has two factors::

    exp(-2 pi i w (n - 1)) = exp(pi i w R) exp(-2 pi i w (n - 1 + R / 2))

The first factor is a phase of the sample. The second is a Fourier transform
along w, with the image coordinate ``n - 1 + R / 2`` within ``R / 2`` of zero. With
layers at ``w = k D`` and ``x = (n - 1 + R / 2) D`` it is, as along u and v::

    sum over k of C(k - w / D) exp(-2 pi i k x) / (S c(x))

``C`` is the kernel, ``S`` the sum of its values over the layers of the sample and
``c`` its correction. The image is thus the sum over the layers of the images that
the anti-alias gridder makes, each times the screen ``exp(-2 pi i k x)``, times
``n / (c(l) c(m) c(x))``. A prediction goes the same way back, with ``1 / n`` and the
opposite signs of the phases.

The table of the kernel along w is divided by ``S``: the values of a sample on its
layers add up to 1. The normalization is therefore that of the anti-alias gridder,
the sum of the weights times the stencil sums along u and v, and it does not depend
on the number of layers, which differs between the measurement sets of an image.

The distance of the layers is ``D = 0.95 / (p R)``, with ``p`` the larger one of
``fft_padding`` and 1.2. The kernels are designed for ``|x| <= 1 / (2 fft_padding)``,
and the phase centre lies at one end of ``x``. The factor 0.95 keeps it away from the
end of that range, where the error of the default kernel rises from 3e-6 to 1.5e-5.
The least padding of 1.2 is there because the errors grow for a smaller one: that of
CASA's kernel at the phase centre from 0.009 to 0.11 for 1.0. A padding along w costs
layers, no memory.

The number of layers follows from the data. It is ``(largest w - smallest w) / D``
plus the support of the kernel, without the layers that no sample reaches, or one if
the w terms of all samples are below the error of the kernel.

Precision
---------
The padded plane of a layer and the sum over the layers are double precision for
every precision of the image, because the corrections raise their rounding errors:
each is as small as 0.007 at the end of its range for the default kernel, and
smaller for a wider one. An FFT in single precision would give an error of 3e-4 of
a source in the corners of the image, and of 2e-2 in the visibilities of a source
there.
"""

from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import toolviper.utils.logger as logger
from scipy.constants import speed_of_light

from astroviper.processing_functions.imaging.gridders.gridder_base import Gridder

# The part of the range of the kernel that ``n - 1`` takes, and the smallest padding
# along w (see the module docstring).
_KEPT_FRACTION = 0.95
_LEAST_W_PADDING = 1.2
# Stands for a visibility of zero: the C++ gridder leaves zeros out of the
# normalization, the direct Fourier transform does not. It adds nothing to a grid.
_ZERO_VISIBILITY = 1e-200
# Rows times channels that are read at a time, about 10 MB in all arrays.
_BLOCK_SIZE = 2**16


class GridderWProjection(Gridder):
    """The w-projection gridder; its methods follow the contracts of :class:`Gridder`.

    It accumulates into the images themselves, as the direct Fourier transform
    does, with the kernel of the anti-alias gridder and its normalization: the sums
    of the weights times the stencil sums of the kernel along u and v. The phase
    centre is the pixel ``n_pixels // 2`` of both image axes. Pixels outside of the
    celestial sphere are zero in the image and are ignored in a model. All times go
    to time plane 0, polarization ``p`` to plane ``p``.
    """

    name = "w_projection"
    normalization = "sum_of_weights"
    gcf_terms = ("anti_alias",)
    applies_w_term = True
    n_power = 1
    grid_roles = MappingProxyType(
        {
            "sky": "SKY_RESIDUAL",
            "visibility_normalization": "VISIBILITY_NORMALIZATION",
        }
    )
    grid_uv_sampling_roles = MappingProxyType(
        {
            "point_spread_function": "POINT_SPREAD_FUNCTION",
            "uv_sampling_normalization": "UV_SAMPLING_NORMALIZATION",
        }
    )
    degrid_role = "sky"
    degrid_dims = ("l", "m")

    @staticmethod
    def resolve_gridding_kernel_params(gridding_kernel_params):
        """:meth:`Gridder.resolve_gridding_kernel_params` by :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.resolve_gridding_kernel_params`."""
        from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
            resolve_gridding_kernel_params,
        )

        return resolve_gridding_kernel_params(gridding_kernel_params)

    @staticmethod
    def make_gcf_xds(gridding_kernel_params, fft_padding):
        """:meth:`Gridder.make_gcf_xds` by :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`, which caches the kernels.

        A kernel that is too wide for the padding is refused. The corner of the
        image is divided by the corrections of the kernel along u, v and w. Where
        their product is below ``CORRECTION_FLOOR**2``, the rounding errors of double
        precision reach 2e-5 of the image and more.
        """
        from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
            CORRECTION_FLOOR,
            correction,
            make_gridding_kernel,
        )

        gcf_xds = make_gridding_kernel(gridding_kernel_params, fft_padding)
        if fft_padding is not None:
            edge, edge_w = correction(
                gcf_xds, [0.5 / fft_padding, 0.5 * _width_along_w(fft_padding)]
            )
            if edge**2 * edge_w < CORRECTION_FLOOR**2:
                kernel = gcf_xds["ANTI_ALIAS"].attrs
                raise ValueError(
                    f"The gridding kernel {kernel['kernel_type']!r} with support "
                    f"{kernel['support']} is too wide for the gridder 'w_projection' "
                    f"with fft_padding={fft_padding}: its corrections along u, v and w "
                    f"multiply to {edge**2 * edge_w:.0e} at the image corner, below "
                    f"{CORRECTION_FLOOR**2:.0e}. Use a larger fft_padding or a smaller "
                    "support."
                )
        return gcf_xds

    @staticmethod
    def grid_layout(img_xds, leading_shape, uv_sampling, fft_padding, complex_dtype):
        """:meth:`Gridder.grid_layout`: the image size, typed ``"sky"`` or ``"point_spread_function"``.

        The sky is ``complex_dtype`` in a four-correlation basis; otherwise the
        array is float32 for ``complex64`` and float64 for ``complex128``.
        """
        from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
            image_layout,
        )

        return image_layout(img_xds, leading_shape, uv_sampling, complex_dtype)

    @staticmethod
    def grid(
        ms_xds,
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
        fft_backend: str = "scipy",
        kernels: str | dict | None = None,
    ):
        """:meth:`Gridder.grid`: every layer with the C++ ``anti_alias_grid`` and an FFT."""
        _add_image(
            ms_xds,
            img_xds,
            gcf_xds,
            weights,
            (time_map, frequency_map, polarization_map),
            grid,
            normalization,
            ms_data_group_in_name,
            fft_padding,
            processing_function_threads,
            uv_sampling=False,
            fft_backend=fft_backend,
            kernels=kernels,
        )

    @staticmethod
    def grid_uv_sampling(
        ms_xds,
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
        fft_backend: str = "scipy",
        kernels: str | dict | None = None,
    ):
        """:meth:`Gridder.grid_uv_sampling`: :meth:`grid` of visibilities of 1."""
        _add_image(
            ms_xds,
            img_xds,
            gcf_xds,
            weights,
            (time_map, frequency_map, polarization_map),
            grid,
            normalization,
            ms_data_group_in_name,
            fft_padding,
            processing_function_threads,
            uv_sampling=True,
            fft_backend=fft_backend,
            kernels=kernels,
        )

    @staticmethod
    def degrid(
        ms_xds,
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
        fft_backend: str = "scipy",
        kernels: str | dict | None = None,
    ):
        """:meth:`Gridder.degrid`: every layer with an FFT and the C++ ``anti_alias_degrid``.

        It allocates a missing output variable as complex128 zeros, registers
        the output data group at every call and refuses plane maps that do not
        fit the model and the measurement set.
        """
        from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
            anti_alias_degrid,
        )
        from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
            model_visibilities,
        )
        from astroviper.processing_functions.imaging.normalization.fourier_transform import (
            add_padding,
            fft_lm_to_uv,
            remove_padding,
        )
        from astroviper.processing_functions.imaging.utils.plane_mapping import (
            checked_plane_maps,
        )
        from astroviper.utils.data_group_tools import create_data_groups_in_and_out

        if kernels is not None:
            from astroviper._kernels import resolve

            anti_alias_degrid = resolve(kernels, "grid", "anti_alias_degrid")
            fft_lm_to_uv = resolve(kernels, "fft", "fft_lm_to_uv")
        if ms_data_group_out_modified is None:
            ms_data_group_out_modified = {"correlated_data": "VISIBILITY_MODEL"}
        ms_data_group_in, ms_data_group_out = create_data_groups_in_and_out(
            ms_xds,
            data_group_in_name=ms_data_group_in_name,
            data_group_out_name=ms_data_group_out_name,
            data_group_out_modified=dict(ms_data_group_out_modified),
            overwrite=overwrite,
        )
        plane_maps = checked_plane_maps(
            ms_xds, grid.shape[:3], time_map, frequency_map, polarization_map
        )
        output_visibilities = model_visibilities(
            ms_xds,
            ms_data_group_in,
            ms_data_group_out,
            ms_data_group_out_name,
            description=description,
        ).values
        # The contributions of the layers cancel where the correction along w is small:
        # their sum is made in double precision, in the output itself if it is that.
        predicted = output_visibilities.astype(np.complex128, copy=False)
        uvw = np.asarray(ms_xds[ms_data_group_in["uvw"]].values, dtype=np.float64)
        frequency = np.asarray(ms_xds.frequency.values, dtype=np.float64)
        n_uv, arguments, options = _kernel_arguments(
            img_xds, gcf_xds, fft_padding, processing_function_threads
        )
        layers = _make_layers(
            uvw, frequency, img_xds, gcf_xds, fft_padding, n_uv, sign=1
        )
        padded = np.empty(n_uv, dtype=np.complex128)

        for plane, samples in _planes(uvw, frequency, plane_maps, grid.shape[:3]):
            # A uv plane of zeros sets the samples that the C++ degridder predicts to
            # zero. It leaves those that are NaN or beyond the uv grid as they are.
            padded[...] = 0
            for rows, _ in _blocks(samples, layers):
                index, uvw_rows = _select(samples, rows)
                visibilities = predicted[index]
                anti_alias_degrid(
                    padded[None, None, None],
                    visibilities[None],
                    uvw_rows[None],
                    samples.frequency,
                    *_zero_maps(visibilities),
                    *arguments,
                    **options,
                )
                predicted[index] = visibilities
            for screen, blocks in _layers_with_samples(samples, layers):
                add_padding(grid[plane], padded)
                _multiply_symmetric(
                    remove_padding(padded, grid.shape[3:]), screen, layers.beyond
                )
                uv_plane = fft_lm_to_uv(
                    padded,
                    processing_function_threads=processing_function_threads,
                    fft_backend=fft_backend,
                    overwrite_input=True,
                )
                for index, uvw_rows, along_w, phase in blocks:
                    visibilities = np.zeros(
                        (*along_w.shape[:2], samples.correlations.size), np.complex128
                    )
                    anti_alias_degrid(
                        uv_plane[None, None, None],
                        visibilities[None],
                        uvw_rows[None],
                        samples.frequency,
                        *_zero_maps(visibilities),
                        *arguments,
                        **options,
                    )
                    predicted[index] += along_w * phase * visibilities
        if predicted is not output_visibilities:
            output_visibilities[...] = predicted

    @staticmethod
    def uv_to_image(
        img_xds,
        image_params,
        gcf_xds,
        image_data_group_in_name,
        image_data_group_out_name,
        image_data_group_out_modified,
        overwrite,
        image_data_variables_keep,
        processing_function_threads,
        fft_backend,
        complex_dtype,
        *,
        kernels: str | dict | None = None,
    ):
        """:meth:`Gridder.uv_to_image`: it divides the images by their normalization in place.

        The accumulated arrays are the images of the roles of
        ``image_data_group_out_modified`` in the output data group
        (:func:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform.normalize_dft_image`).
        The other parameters are not used.
        """
        from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
            normalize_dft_image,
        )

        for role in image_data_group_out_modified:
            normalize_dft_image(
                img_xds,
                image_data_group_out_name,
                uv_sampling=role == "point_spread_function",
            )

    @staticmethod
    def image_to_uv(
        img_xds,
        image_params,
        gcf_xds,
        plane_dim,
        image_data_group_in_name,
        image_data_group_out_name,
        image_data_group_out_modified,
        overwrite,
        image_data_variables_keep,
        processing_function_threads,
        fft_backend,
        data_variables_to_process,
        complex_dtype,
        new_polarization_basis,
        *,
        kernels: str | dict | None = None,
    ):
        """:meth:`Gridder.image_to_uv` without a transform: :meth:`degrid` reads the images.

        The images get the new polarization basis and the output data group by
        :func:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform.register_model_images`.
        The settings of the FFT and of the uv grids are not used.
        """
        from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
            register_model_images,
        )

        register_model_images(
            img_xds,
            plane_dim,
            image_data_group_in_name,
            image_data_group_out_name,
            data_variables_to_process,
            new_polarization_basis,
        )


def _add_image(
    ms_xds,
    img_xds,
    gcf_xds,
    weights,
    plane_maps,
    grid,
    normalization,
    ms_data_group_in_name,
    fft_padding,
    processing_function_threads,
    *,
    uv_sampling,
    fft_backend,
    kernels: str | dict | None = None,
):
    """Add the image of the visibilities, or of visibilities of 1, to ``grid``.

    The body of :meth:`GridderWProjection.grid` and of
    :meth:`GridderWProjection.grid_uv_sampling`, whose other parameters it takes.
    One padded plane is in memory at a time.

    Parameters
    ----------
    plane_maps : tuple of numpy.ndarray
        The time, frequency and polarization maps.
    uv_sampling : bool
        ``True`` for visibilities of 1 (the point spread function).
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
        anti_alias_grid,
    )
    from astroviper.processing_functions.imaging.normalization.fourier_transform import (
        ifft_uv_to_lm,
        remove_padding,
    )
    from astroviper.processing_functions.imaging.utils.plane_mapping import (
        checked_plane_maps,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        anti_alias_grid = resolve(kernels, "grid", "anti_alias_grid")
        ifft_uv_to_lm = resolve(kernels, "fft", "ifft_uv_to_lm")
    ms_data_group_in = ms_xds.attrs["data_groups"][ms_data_group_in_name]
    plane_maps = checked_plane_maps(ms_xds, grid.shape[:3], *plane_maps)
    uvw = np.asarray(ms_xds[ms_data_group_in["uvw"]].values, dtype=np.float64)
    frequency = np.asarray(ms_xds.frequency.values, dtype=np.float64)
    n_uv, arguments, options = _kernel_arguments(
        img_xds, gcf_xds, fft_padding, processing_function_threads
    )
    layers = _make_layers(uvw, frequency, img_xds, gcf_xds, fft_padding, n_uv, sign=-1)
    correlated_data = (
        None if uv_sampling else ms_xds[ms_data_group_in["correlated_data"]].values
    )
    padded = np.empty(n_uv, dtype=np.complex128)
    image_sum = np.empty(grid.shape[3:], dtype=np.result_type(grid, np.float64))

    for plane, samples in _planes(uvw, frequency, plane_maps, grid.shape[:3]):
        plane_normalization = np.zeros((1, 1, 1))
        image_sum[...] = 0
        for screen, blocks in _layers_with_samples(samples, layers, weights):
            padded[...] = 0
            for index, uvw_rows, along_w, phase in blocks:
                if uv_sampling:
                    visibilities = phase.repeat(samples.correlations.size, axis=-1)
                else:
                    visibilities = correlated_data[index] * phase
                    visibilities[visibilities == 0] = _ZERO_VISIBILITY
                anti_alias_grid(
                    padded[None, None, None],
                    plane_normalization,
                    visibilities[None],
                    uvw_rows[None],
                    samples.frequency,
                    *_zero_maps(visibilities),
                    (weights[index] * along_w)[None],
                    *arguments,
                    **options,
                )
            image = remove_padding(
                ifft_uv_to_lm(
                    padded,
                    processing_function_threads=processing_function_threads,
                    fft_backend=fft_backend,
                    overwrite_input=True,
                ),
                grid.shape[3:],
            )
            _multiply_symmetric(image, screen)
            image_sum += image if np.iscomplexobj(grid) else image.real
        grid[plane] += image_sum
        normalization[plane] += plane_normalization[0, 0, 0]


def _kernel_arguments(img_xds, gcf_xds, fft_padding, processing_function_threads):
    """The size of the padded plane and the last arguments of the C++ kernels."""
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        anti_alias_kernel_arguments,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )

    n_uv = padded_grid_size([img_xds.sizes["l"], img_xds.sizes["m"]], fft_padding)
    table, support, oversampling, interpolation = anti_alias_kernel_arguments(gcf_xds)
    options = {
        "support": support,
        "oversampling": oversampling,
        "interpolation": interpolation,
        "processing_function_threads": processing_function_threads,
    }
    return n_uv, (table, n_uv, img_xds.xr_img.get_lm_cell_size()), options


def _zero_maps(visibilities):
    """The plane maps of one time of ``[row, channel, correlation]`` samples of a plane."""
    _, n_channels, n_correlations = visibilities.shape
    return (np.zeros(n, dtype=np.int64) for n in (n_channels, 1, n_correlations))


class _Samples(NamedTuple):
    """The samples of an image plane, ``[row, channel, correlation]``.

    A row is a time and a baseline. The arrays of the measurement set are read in
    blocks of rows (:func:`_blocks`): copies of all samples of a plane would take
    several times their memory.
    """

    #: Index of the times, channels and correlations in the measurement set.
    times: np.ndarray
    channels: np.ndarray
    correlations: np.ndarray
    #: Of the channels, Hz.
    frequency: np.ndarray
    #: ``[time, baseline, uvw]`` of the measurement set, metres.
    uvw: np.ndarray
    #: ``[row]``, metres; NaN for a row without finite ``u, v, w``.
    w: np.ndarray


def _planes(uvw, frequency, plane_maps, n_planes):
    """Yield every image plane with samples, a tuple of int, and its :class:`_Samples`."""
    w = np.where(np.isfinite(uvw).all(axis=-1), uvw[..., 2], np.nan)
    for plane in np.ndindex(*n_planes):
        times, channels, correlations = (
            np.flatnonzero(plane_map == index)
            for plane_map, index in zip(plane_maps, plane, strict=True)
        )
        if times.size and channels.size and correlations.size:
            yield (
                plane,
                _Samples(
                    times,
                    channels,
                    correlations,
                    frequency[channels],
                    uvw,
                    w[times].ravel(),
                ),
            )


def _blocks(samples, layers):
    """Yield the rows with finite ``u, v, w`` in blocks, and the place of their samples.

    Yields
    ------
    rows : numpy.ndarray
        ``[row]``, numbers of the rows.
    position : numpy.ndarray
        ``[row, channel]``, w in distances of the layers.
    """
    scale = samples.frequency / (speed_of_light * layers.distance)
    n_rows = max(1, _BLOCK_SIZE // scale.size)
    for start in range(0, samples.w.size, n_rows):
        w = samples.w[start : start + n_rows]
        finite = np.flatnonzero(np.isfinite(w))
        if finite.size:
            yield start + finite, w[finite, None] * scale


def _select(samples, rows):
    """The index of rows of samples in the measurement set, and their uvw.

    Returns
    -------
    index : tuple of numpy.ndarray
        Index of the ``[row, channel, correlation]`` samples in an array
        ``[time, baseline, frequency, polarization]``.
    uvw : numpy.ndarray
        ``[row, uvw]``, metres.
    """
    time, baseline = np.divmod(rows, samples.uvw.shape[1])
    time = samples.times[time]
    index = (
        time[:, None, None],
        baseline[:, None, None],
        samples.channels[:, None],
        samples.correlations,
    )
    return index, samples.uvw[time, baseline]


def _multiply_symmetric(image, quadrant, beyond=None):
    """Multiply an image in place by a function that is symmetric about its centre.

    ``quadrant[i, j]`` is the function ``i`` rows and ``j`` columns from the pixel
    ``n_pixels // 2`` of both axes. The pixels of ``beyond``, a quadrant of bool, are
    set to zero, NaN pixels too.
    """
    rows, columns = (
        (
            (slice(n // 2, None), slice(0, n - n // 2)),
            (slice(0, n // 2), slice(n // 2, 0, -1)),
        )
        for n in image.shape
    )
    for image_rows, quadrant_rows in rows:
        for image_columns, quadrant_columns in columns:
            part = image[image_rows, image_columns]
            if beyond is not None:
                part[beyond[quadrant_rows, quadrant_columns]] = 0
            part *= quadrant[quadrant_rows, quadrant_columns]


class _Layers(NamedTuple):
    """The layers in w of an image, and the kernel along w.

    The arrays of pixels are one quadrant of the image, because every factor of the
    pixels is symmetric about the phase centre (see :func:`_multiply_symmetric`).
    """

    #: Between two layers, wavelengths.
    distance: float
    #: The layers on each side of the nearest one that a sample is gridded onto.
    half_support: int
    #: The table of the kernel along w, its oversampling and its interpolation.
    kernel: tuple
    #: The phase of a sample over its w in distances of the layers, radians.
    phase: float
    #: What all layers have in common: ``n`` or ``1 / n``, and the corrections.
    factor: np.ndarray
    #: The factor from one layer to the next one, ``exp(+-2 pi i x)``.
    step: np.ndarray | float
    #: The pixels beyond the celestial sphere; None for none.
    beyond: np.ndarray | None


def _width_along_w(fft_padding):
    """The range of ``x`` of the pixels, ``R D`` (see the module docstring)."""
    return _KEPT_FRACTION / max(fft_padding, _LEAST_W_PADDING)


def _make_layers(uvw, frequency, img_xds, gcf_xds, fft_padding, n_uv, sign):
    """The layers in w for the samples of a measurement set.

    Parameters
    ----------
    uvw : numpy.ndarray
        ``[time, baseline, uvw]``, metres.
    frequency : numpy.ndarray
        Channel frequencies, Hz.
    img_xds : xarray.Dataset
        Image dataset with the ``l`` and ``m`` coordinates.
    gcf_xds : xarray.Dataset
        The kernel.
    fft_padding : float
        The padding factor, which sets the distance of the layers.
    n_uv : numpy.ndarray
        Pixels of the padded image.
    sign : {-1, 1}
        Sign of the phases: -1 for an image, 1 for a prediction.

    Returns
    -------
    _Layers
    """
    from scipy.interpolate import CubicSpline

    from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
        image_direction_cosines,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        correction_1D,
        map_error,
    )

    l, m = (axis[axis.size // 2 :: -1] for axis in image_direction_cosines(img_xds))
    correction_l, correction_m = (
        correction_1D(gcf_xds, size)[size // 2 :: -1][: axis.size]
        for size, axis in zip(n_uv, (l, m), strict=True)
    )
    n_squared = 1 - l[:, None] ** 2 - m**2
    beyond = n_squared <= 0
    n = np.sqrt(n_squared, out=np.ones_like(n_squared), where=~beyond)
    factor = np.where(beyond, 0, n if sign < 0 else 1 / n)
    factor /= correction_l[:, None] * correction_m
    if sign < 0:
        # The inverse FFT divides by the number of pixels.
        factor *= np.prod(n_uv)
    if not beyond.any():
        beyond = None

    w_range = 1 - n.min()
    largest_w = np.abs(uvw[..., 2][np.isfinite(uvw[..., 2])]).max(initial=0)
    largest_w *= frequency.max(initial=0) / speed_of_light
    # The error of the kernel halfway to the edge of the image: at the edge itself it
    # is far larger for a small padding.
    if 2 * np.pi * largest_w * w_range < map_error(gcf_xds, 0.25 / fft_padding):
        # One layer without a phase: a kernel along w of one point.
        return _Layers(
            distance=np.inf,
            half_support=0,
            kernel=(np.ones(1), 1, "nearest"),
            phase=0.0,
            factor=factor,
            step=1.0,
            beyond=beyond,
        )
    width = _width_along_w(fft_padding)
    x = (n - 1) * (width / w_range) + width / 2
    # The transform of the kernel table at every pixel takes a minute for an image
    # of 4000 pixels. A spline through 1024 values follows it to 1e-9; correction_1D
    # keeps the values.
    values = correction_1D(gcf_xds, 2048)[1024:]
    factor /= CubicSpline(np.arange(1024) / 2048, values)(np.abs(x))
    kernel = gcf_xds["ANTI_ALIAS"].attrs
    return _Layers(
        distance=width / w_range,
        half_support=kernel["support"] // 2,
        kernel=(
            _table_along_w(gcf_xds),
            kernel["oversampling"],
            kernel["interpolation"],
        ),
        phase=-sign * np.pi * width,
        factor=factor,
        step=np.exp(2j * np.pi * sign * x),
        beyond=beyond,
    )


def _table_along_w(gcf_xds):
    """The table of the kernel, divided by the sum of its values over the layers.

    The sum depends on the distance of a sample from the nearest layer. The entries
    of the table that a sample takes on its layers belong to one such distance.
    """
    from astroviper.processing_functions.imaging.gridding_convolution_functions.kernel_lookup import (
        stencil_values,
    )

    kernel = gcf_xds["ANTI_ALIAS"]
    oversampling = kernel.attrs["oversampling"]
    sums = stencil_values(
        kernel.values,
        kernel.attrs["support"],
        oversampling,
        kernel.attrs["interpolation"],
        np.arange(oversampling // 2 + 1) / oversampling,
    ).sum(axis=-1)
    entry = np.arange(kernel.size) % oversampling
    return kernel.values / sums[np.minimum(entry, oversampling - entry)]


def _layers_with_samples(samples, layers, weights=None):
    """Yield the layers that samples of a plane reach.

    Parameters
    ----------
    samples : _Samples
        The samples of the plane.
    layers : _Layers
        The layers of the image.
    weights : numpy.ndarray, optional
        ``[time, baseline, frequency, polarization]``: samples whose weights are all
        zero or NaN do not count.

    Yields
    ------
    screen : numpy.ndarray
        One quadrant of the factor of the pixels. The next layer overwrites it.
    blocks : generator
        The samples of the layer (:func:`_samples_of_layer`).
    """
    nearest = set()
    for rows, position in _blocks(samples, layers):
        if weights is not None:
            index, _ = _select(samples, rows)
            position = position[(np.nan_to_num(weights[index]) != 0).any(axis=-1)]
        nearest.update(np.unique(np.floor(position + 0.5)).astype(int).tolist())
    reach = range(-layers.half_support, layers.half_support + 1)
    numbers = sorted({number + step for number in nearest for step in reach})
    logger.debug(f"w_projection: {len(numbers)} layers in w for an image plane")
    screen, previous = None, None
    for number in numbers:
        if screen is not None and number == previous + 1:
            screen *= layers.step
        else:
            screen = layers.step**number
            screen *= layers.factor
        previous = number
        yield screen, _samples_of_layer(samples, layers, number)


def _samples_of_layer(samples, layers, number):
    """Yield the samples within the reach of the kernel of a layer, in blocks of rows.

    Yields
    ------
    index, uvw : tuple of numpy.ndarray, numpy.ndarray
        The rows of the samples (:func:`_select`).
    along_w : numpy.ndarray
        ``[row, channel, 1]``, the kernel along w, zero for samples beyond its reach.
    phase : numpy.ndarray
        ``[row, channel, 1]``, the factor of the w term that belongs to the samples
        (see the module docstring).
    """
    from astroviper.processing_functions.imaging.gridding_convolution_functions.kernel_lookup import (
        kernel_values,
    )

    for rows, position in _blocks(samples, layers):
        inside = np.abs(number - np.floor(position + 0.5)) <= layers.half_support
        reached = np.flatnonzero(inside.any(axis=1))
        if not reached.size:
            continue
        position, inside = position[reached], inside[reached]
        along_w = np.zeros(position.shape)
        along_w[inside] = kernel_values(*layers.kernel, number - position[inside])
        phase = np.exp(1j * layers.phase * position)
        yield (
            *_select(samples, rows[reached]),
            along_w[..., None],
            phase[..., None],
        )
