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

from astroviper.processing_functions.imaging.gridders.gridder_base import (
    LayeredGridder,
)
from astroviper.processing_functions.imaging.utils.image_blocks import (
    clear_planes,
    for_blocks_of_image,
    parts_of_axis,
)
from astroviper.processing_functions.imaging.utils.plane_mapping import (
    checked_measurement_set_maps,
)
from astroviper.processing_functions.imaging.utils.row_blocks import for_row_blocks
from astroviper.processing_functions.imaging.utils.stokes_planes import (
    add_to_image,
    images_of_planes,
)

# The part of the range of the kernel that ``n - 1`` takes, and the smallest padding
# along w (see the module docstring).
_KEPT_FRACTION = 0.95
_LEAST_W_PADDING = 1.2
# Stands for a visibility of zero: the C++ gridder leaves zeros out of the
# normalization, the direct Fourier transform does not. It adds nothing to a grid.
_ZERO_VISIBILITY = 1e-200
# Rows times channels that are read at a time, about 10 MB in all arrays.
_BLOCK_SIZE = 2**16


class GridderWProjection(LayeredGridder):
    """The w-projection gridder; its methods follow the contracts of :class:`Gridder` and
    :class:`LayeredGridder`.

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
        """:meth:`Gridder.grid`: :meth:`grid_measurement_sets` with one set."""
        GridderWProjection.grid_measurement_sets(
            {"": ms_xds},
            img_xds,
            gcf_xds,
            {"": weights},
            {"": time_map},
            {"": frequency_map},
            polarization_map,
            grid,
            normalization,
            ms_data_group_in_name,
            fft_padding,
            processing_function_threads,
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
        GridderWProjection.grid_measurement_sets(
            {"": ms_xds},
            img_xds,
            gcf_xds,
            {"": weights},
            {"": time_map},
            {"": frequency_map},
            polarization_map,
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
        """:meth:`Gridder.degrid`: :meth:`degrid_measurement_sets` with one set."""
        GridderWProjection.degrid_measurement_sets(
            {"": ms_xds},
            img_xds,
            gcf_xds,
            grid,
            {"": time_map},
            {"": frequency_map},
            polarization_map,
            ms_data_group_in_name,
            ms_data_group_out_name,
            ms_data_group_out_modified,
            overwrite,
            fft_padding,
            processing_function_threads,
            description,
            fft_backend=fft_backend,
            kernels=kernels,
        )

    @staticmethod
    def grid_measurement_sets(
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
        """:meth:`LayeredGridder.grid_measurement_sets` by :func:`w_projection_image`."""
        time_map, _, polarization_map, channel_factor = checked_measurement_set_maps(
            ps_xdt,
            img_xds,
            grid.shape[:3],
            time_map,
            frequency_map,
            polarization_map,
            channel_factor,
        )
        ms_data_groups = {
            name: ms_xds.attrs["data_groups"][ms_data_group_in_name]
            for name, ms_xds in ps_xdt.items()
        }
        planes, correlation = _planes(grid.shape[:2], polarization_map)
        normalization_of_planes = np.zeros(len(planes))
        make_images = w_projection_image
        if kernels is not None:
            from astroviper._kernels import resolve

            make_images = resolve(kernels, "w_image", "w_projection_image")
        make_images(
            images_of_planes(grid, planes, normalization_of_planes),
            normalization_of_planes,
            correlation,
            [
                samples
                for name, ms_xds in ps_xdt.items()
                for samples in _samples_of_measurement_set(
                    ms_xds,
                    ms_data_groups[name],
                    None
                    if uv_sampling
                    else ms_xds[ms_data_groups[name]["correlated_data"]].values,
                    weights[name],
                    time_map[name],
                    channel_factor[name],
                    grid.shape[0],
                )
            ],
            img_xds,
            gcf_xds,
            fft_padding,
            processing_function_threads,
            fft_backend=fft_backend,
            kernels=kernels,
        )
        for plane, value in zip(planes, normalization_of_planes, strict=True):
            normalization[plane] += value

    @staticmethod
    def degrid_measurement_sets(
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
        """:meth:`LayeredGridder.degrid_measurement_sets` by :func:`w_projection_predict`.

        It allocates a missing output variable as complex128 zeros, registers
        the output data group at every call and refuses plane maps that do not
        fit the model and the measurement sets.
        """
        from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
            model_visibilities,
        )
        from astroviper.utils.data_group_tools import create_data_groups_in_and_out

        if ms_data_group_out_modified is None:
            ms_data_group_out_modified = {"correlated_data": "VISIBILITY_MODEL"}
        ms_data_groups = {
            name: create_data_groups_in_and_out(
                ms_xds,
                data_group_in_name=ms_data_group_in_name,
                data_group_out_name=ms_data_group_out_name,
                data_group_out_modified=dict(ms_data_group_out_modified),
                overwrite=overwrite,
            )
            for name, ms_xds in ps_xdt.items()
        }
        time_map, _, polarization_map, channel_factor = checked_measurement_set_maps(
            ps_xdt,
            img_xds,
            grid.shape[:3],
            time_map,
            frequency_map,
            polarization_map,
            channel_factor,
        )
        sample_sets, single_precision = [], []
        for name, ms_xds in ps_xdt.items():
            ms_data_group_in, ms_data_group_out = ms_data_groups[name]
            visibilities = model_visibilities(
                ms_xds,
                ms_data_group_in,
                ms_data_group_out,
                ms_data_group_out_name,
                description=description,
            ).values
            # The contributions of the layers cancel where the correction along w is
            # small: their sum is made in double precision, in the output itself if it
            # is that.
            predicted = visibilities.astype(np.complex128, copy=False)
            if predicted is not visibilities:
                single_precision.append((visibilities, predicted))
            sample_sets += _samples_of_measurement_set(
                ms_xds,
                ms_data_group_in,
                predicted,
                None,
                time_map[name],
                channel_factor[name],
                grid.shape[0],
            )
        _set_to_zero(
            sample_sets,
            img_xds,
            gcf_xds,
            fft_padding,
            processing_function_threads,
            kernels=kernels,
        )
        planes, correlation = _planes(grid.shape[:2], polarization_map)
        predict = w_projection_predict
        if kernels is not None:
            from astroviper._kernels import resolve

            predict = resolve(kernels, "w_image", "w_projection_predict")
        predict(
            sample_sets,
            [grid[plane] for plane in planes],
            correlation,
            img_xds,
            gcf_xds,
            fft_padding,
            processing_function_threads,
            fft_backend=fft_backend,
            kernels=kernels,
        )
        for visibilities, predicted in single_precision:
            visibilities[...] = predicted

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
        to_stokes=False,
        kernels: str | dict | None = None,
    ):
        """:meth:`Gridder.uv_to_image`: it divides the images by their normalization in place.

        The accumulated arrays are the images of the roles of
        ``image_data_group_out_modified`` in the output data group
        (:func:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform.normalize_dft_image`),
        in ``processing_function_threads``. The other parameters are not used.
        """
        if to_stokes:
            raise ValueError("to_stokes: w_projection has no uv grid.")
        from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
            normalize_dft_image,
        )

        for role in image_data_group_out_modified:
            normalize_dft_image(
                img_xds,
                image_data_group_out_name,
                uv_sampling=role == "point_spread_function",
                processing_function_threads=processing_function_threads,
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


class WSamples(NamedTuple):
    """Samples of one Measurement Set, for :func:`w_projection_image` and
    :func:`w_projection_predict`."""

    #: ``[n_time, n_baseline, n_frequency, n_correlation]``, Jy. ``None`` stands for 1, for
    #: a point spread function. A prediction adds to it, in complex128.
    visibility: np.ndarray | None
    #: The same shape. Samples with the weight 0 or NaN are left out. A prediction does not
    #: read it.
    weight: np.ndarray | None
    #: ``[n_time, n_baseline, 3]``, m. Baselines with a value that is not finite are left
    #: out.
    uvw: np.ndarray
    #: ``[n_frequency]``, Hz.
    frequency: np.ndarray
    #: ``[n_plane, n_frequency]``, what each channel counts in each image. A channel is left
    #: out of the images for which it is 0.
    channel_factor: np.ndarray


def w_projection_image(
    images,
    normalization,
    correlation,
    sample_sets,
    img_xds,
    gcf_xds,
    fft_padding,
    processing_function_threads=1,
    *,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Add the images of the samples of some Measurement Sets.

    Every layer in w of an image has one FFT, for the samples of all sets. One padded plane
    is in memory at a time.

    Parameters
    ----------
    images : sequence of numpy.ndarray, [n_plane][n_l, n_m]
        Changed in place. A real image gets the real part.
    normalization : numpy.ndarray, [n_plane]
        float64. Changed in place: the sums of the weights, times the factors of the channels
        and the stencil sums of the kernel along u and v, are added.
    correlation : sequence of int, [n_plane]
        Number of the correlation of the samples that each image shows.
    sample_sets : sequence of WSamples
    img_xds : xarray.Dataset
        Image dataset; its ``l`` and ``m`` coordinates give the image size and the cell size.
    gcf_xds : xarray.Dataset
        The kernel, from :meth:`GridderWProjection.make_gcf_xds`.
    fft_padding : float
        Padding factor of the uv grid. The distance of the layers follows from it, too.
    processing_function_threads : int, optional
        Threads of the C++ kernels and of the FFTs.
    fft_backend : str, optional
        FFT library (see :mod:`astroviper.processing_functions.fft`).
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
        anti_alias_grid,
    )
    from astroviper.processing_functions.imaging.normalization.fourier_transform import (
        ifft_uv_to_lm,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        anti_alias_grid = resolve(kernels, "grid", "anti_alias_grid")
        ifft_uv_to_lm = resolve(kernels, "fft", "ifft_uv_to_lm")
    n_uv, arguments, options = kernel_arguments(
        img_xds, gcf_xds, fft_padding, processing_function_threads
    )
    fft_options = _fft_options(
        sample_sets, img_xds, gcf_xds, n_uv, processing_function_threads, fft_backend
    )
    layers = _make_layers(sample_sets, img_xds, gcf_xds, fft_padding, n_uv, sign=-1)
    screen = np.empty(layers.step.shape, layers.step.dtype)
    padded = np.empty(n_uv, dtype=np.complex128)
    image_sum = np.empty(
        images[0].shape, dtype=np.result_type(images[0].dtype, np.float64)
    )

    for plane, image in enumerate(images):
        parts = _samples_of_plane(sample_sets, plane, correlation[plane])
        if not parts:
            continue
        plane_normalization = np.zeros((1, 1, 1))
        image_sum[...] = 0
        for blocks in _layers_with_samples(
            parts, layers, screen, processing_function_threads, weighted=True
        ):
            clear_planes(padded, processing_function_threads)
            for part, index, uvw_rows, along_w, phase in blocks:
                if part.samples.visibility is None:
                    visibilities = phase
                else:
                    visibilities = part.samples.visibility[index] * phase
                    visibilities[visibilities == 0] = _ZERO_VISIBILITY
                anti_alias_grid(
                    padded[None, None, None],
                    plane_normalization,
                    visibilities[None],
                    uvw_rows[None],
                    part.frequency,
                    *_zero_maps(visibilities),
                    (part.samples.weight[index] * along_w)[None],
                    *arguments,
                    **options,
                )
            _add_image_of_layer(
                image_sum,
                ifft_uv_to_lm(padded, **fft_options),
                screen,
                processing_function_threads,
            )
        # An image that is no array needs the complete normalization with its pixels.
        normalization[plane] += plane_normalization[0, 0, 0]
        for_row_blocks(
            lambda rows, image=image: add_to_image(image, rows, image_sum[rows]),
            image.shape,
            processing_function_threads,
        )


def w_projection_predict(
    sample_sets,
    images,
    correlation,
    img_xds,
    gcf_xds,
    fft_padding,
    processing_function_threads=1,
    *,
    fft_backend: str = "scipy",
    kernels: str | dict | None = None,
):
    """Add the visibilities of model images to the samples of some Measurement Sets.

    Every layer in w of an image has one FFT, for the samples of all sets. One padded plane
    is in memory at a time.

    Parameters
    ----------
    sample_sets : sequence of WSamples
        Changed in place: ``visibility`` gets the sum over the images, each times the factor
        of the channel. Samples beyond the uv grid keep their values.
    images : sequence of numpy.ndarray, [n_plane][n_l, n_m]
        They are only read.
    correlation, img_xds, gcf_xds, fft_padding, processing_function_threads, fft_backend
        As for :func:`w_projection_image`.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
        anti_alias_degrid,
    )
    from astroviper.processing_functions.imaging.normalization.fourier_transform import (
        fft_lm_to_uv,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        anti_alias_degrid = resolve(kernels, "grid", "anti_alias_degrid")
        fft_lm_to_uv = resolve(kernels, "fft", "fft_lm_to_uv")
    n_uv, arguments, options = kernel_arguments(
        img_xds, gcf_xds, fft_padding, processing_function_threads
    )
    fft_options = _fft_options(
        sample_sets, img_xds, gcf_xds, n_uv, processing_function_threads, fft_backend
    )
    layers = _make_layers(sample_sets, img_xds, gcf_xds, fft_padding, n_uv, sign=1)
    screen = np.empty(layers.step.shape, layers.step.dtype)
    padded = np.empty(n_uv, dtype=np.complex128)

    for plane, image in enumerate(images):
        parts = _samples_of_plane(sample_sets, plane, correlation[plane])
        for blocks in _layers_with_samples(
            parts, layers, screen, processing_function_threads
        ):
            clear_planes(padded, processing_function_threads)
            _set_image_of_layer(
                padded, image, screen, layers.beyond, processing_function_threads
            )
            uv_plane = fft_lm_to_uv(padded, **fft_options)
            for part, index, uvw_rows, along_w, phase in blocks:
                visibilities = np.zeros(along_w.shape, np.complex128)
                anti_alias_degrid(
                    uv_plane[None, None, None],
                    visibilities[None],
                    uvw_rows[None],
                    part.frequency,
                    *_zero_maps(visibilities),
                    *arguments,
                    **options,
                )
                part.samples.visibility[index] += along_w * phase * visibilities


def _set_to_zero(
    sample_sets,
    img_xds,
    gcf_xds,
    fft_padding,
    processing_function_threads,
    *,
    kernels: str | dict | None = None,
):
    """Set the visibilities that :func:`w_projection_predict` predicts to zero.

    The C++ degridder does this with a uv plane of zeros. It leaves the samples that are NaN
    or beyond the uv grid as they are. The parameters are those of
    :func:`w_projection_predict`.
    """
    from astroviper.processing_functions.imaging.gridders.anti_alias.anti_alias_grid_cpp import (
        anti_alias_degrid,
    )

    if kernels is not None:
        from astroviper._kernels import resolve

        anti_alias_degrid = resolve(kernels, "grid", "anti_alias_degrid")
    n_uv, arguments, options = kernel_arguments(
        img_xds, gcf_xds, fft_padding, processing_function_threads
    )
    uv_plane = np.zeros(n_uv, dtype=np.complex128)
    for samples in sample_sets:
        is_used = samples.channel_factor.any(axis=0, keepdims=True)
        for correlation in range(samples.visibility.shape[-1]):
            for part in _samples_of_plane(
                [samples._replace(channel_factor=is_used)], 0, correlation
            ):
                for rows in _blocks(part):
                    index, uvw_rows = _select(part, rows)
                    visibilities = samples.visibility[index]
                    anti_alias_degrid(
                        uv_plane[None, None, None],
                        visibilities[None],
                        uvw_rows[None],
                        part.frequency,
                        *_zero_maps(visibilities),
                        *arguments,
                        **options,
                    )
                    samples.visibility[index] = visibilities


def _planes(n_planes, polarization_map):
    """The index of each image, for ``n_planes`` times and frequencies (or Taylor terms), and
    the number of the correlation that it shows."""
    planes = [
        (*plane, polarization)
        for plane in np.ndindex(*n_planes)
        for polarization in polarization_map
    ]
    return planes, np.resize(np.arange(polarization_map.size), len(planes))


def _samples_of_measurement_set(
    ms_xds, ms_data_group_in, visibility, weight, time_map, channel_factor, n_time
):
    """The samples of a Measurement Set, a :class:`WSamples` for each of the ``n_time`` time
    planes that it has. The images are in the order of :func:`_planes`."""
    uvw = np.asarray(ms_xds[ms_data_group_in["uvw"]].values, dtype=np.float64)
    frequency = np.asarray(ms_xds.frequency.values, dtype=np.float64)
    n_plane = n_time * len(channel_factor)
    sample_sets = []
    for time_plane in np.unique(time_map):
        in_plane = time_map == time_plane
        factor = np.zeros((n_time, *channel_factor.shape))
        factor[time_plane] = channel_factor
        sample_sets.append(
            WSamples(
                visibility,
                weight,
                uvw
                if in_plane.all()
                else np.where(in_plane[:, None, None], uvw, np.nan),
                frequency,
                factor.reshape(n_plane, frequency.size).repeat(
                    ms_xds.sizes["polarization"], axis=0
                ),
            )
        )
    return sample_sets


def kernel_arguments(img_xds, gcf_xds, fft_padding, processing_function_threads):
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


class _PlaneSamples(NamedTuple):
    """The samples of one Measurement Set for one image, ``[row, channel, correlation]``.

    A row is a time and a baseline. The arrays of the measurement set are read in
    blocks of rows (:func:`_blocks`): copies of all samples of a plane would take
    several times their memory.
    """

    samples: WSamples
    #: Index of the channels and of the one correlation in the measurement set.
    channels: np.ndarray
    correlations: np.ndarray
    #: Of the channels: what they count in the image, and Hz.
    factor: np.ndarray
    frequency: np.ndarray
    #: ``[row]``, metres; NaN for a row without finite ``u, v, w``.
    w: np.ndarray


def _samples_of_plane(sample_sets, plane, correlation):
    """The :class:`_PlaneSamples` of the Measurement Sets that have samples for an image."""
    parts = []
    for samples in sample_sets:
        factor, uvw = samples.channel_factor[plane], samples.uvw
        channels = np.flatnonzero(factor)
        if uvw.size and channels.size:
            parts.append(
                _PlaneSamples(
                    samples,
                    channels,
                    np.array([correlation]),
                    factor[channels],
                    samples.frequency[channels],
                    np.where(
                        np.isfinite(uvw).all(axis=-1), uvw[..., 2], np.nan
                    ).ravel(),
                )
            )
    return parts


def _blocks(part):
    """Yield the numbers of the rows with finite ``u, v, w``, in blocks."""
    n_rows = max(1, _BLOCK_SIZE // part.frequency.size)
    for start in range(0, part.w.size, n_rows):
        rows = start + np.flatnonzero(np.isfinite(part.w[start : start + n_rows]))
        if rows.size:
            yield rows


def _positions(part, layers):
    """Yield the blocks of rows, and the place of their samples: ``[row, channel]``, w in
    distances of the layers."""
    scale = part.frequency / (speed_of_light * layers.distance)
    for rows in _blocks(part):
        yield rows, part.w[rows, None] * scale


def _select(part, rows):
    """The index of rows of samples in the measurement set, and their uvw.

    Returns
    -------
    index : tuple of numpy.ndarray
        Index of the ``[row, channel, correlation]`` samples in an array
        ``[time, baseline, frequency, polarization]``.
    uvw : numpy.ndarray
        ``[row, uvw]``, metres.
    """
    time, baseline = np.divmod(rows, part.samples.uvw.shape[1])
    index = (
        time[:, None, None],
        baseline[:, None, None],
        part.channels[:, None],
        part.correlations,
    )
    return index, part.samples.uvw[time, baseline]


def _fft_options(
    sample_sets, img_xds, gcf_xds, n_uv, processing_function_threads, fft_backend
):
    """The arguments of both FFTs: the image is not centred, and only the rows with pixels
    and the columns with cells of the samples count."""
    n_u, n_v = n_uv
    cell_m = abs(img_xds.xr_img.get_lm_cell_size()[1])
    reach = 0.0
    for samples in sample_sets:
        v = np.abs(samples.uvw[..., 1])
        largest_v = np.max(v, initial=0.0, where=np.isfinite(v))
        largest_v *= samples.frequency.max(initial=0.0) / speed_of_light
        reach = max(reach, largest_v * cell_m * n_v)
    # The nearest cell, and half of the kernel. One more cell for the rounding.
    n_reach = int(reach + 0.5) + gcf_xds["ANTI_ALIAS"].attrs["support"] // 2 + 1
    return {
        "processing_function_threads": processing_function_threads,
        "fft_backend": fft_backend,
        "overwrite_input": True,
        "centred_image": False,
        "image_rows": [
            in_plane for _, in_plane, _ in parts_of_axis(img_xds.sizes["l"], n_u)
        ],
        # Samples beyond the edge of the grid are left out.
        "uv_columns": slice(max(0, n_v // 2 - n_reach), n_v // 2 + n_reach + 1),
    }


def _add_image_of_layer(image, layer_image, screen, processing_function_threads):
    """Add the image of a layer, as the FFT gives it, times the quadrant ``screen`` of the
    factor of the pixels to ``image``."""

    def add(rows, columns):
        in_image, in_plane, distance = rows
        for of_image, of_plane, column_distance in columns:
            part = layer_image[in_plane, of_plane]
            part *= screen[distance, column_distance]
            image[in_image, of_image] += part if np.iscomplexobj(image) else part.real

    for_blocks_of_image(
        add, image.shape, layer_image.shape, processing_function_threads
    )


def _set_image_of_layer(
    layer_image, image, screen, beyond, processing_function_threads
):
    """Write ``image`` times the quadrant ``screen`` of the factor of the pixels into
    ``layer_image``, as the FFT takes it. The pixels of the quadrant ``beyond`` become zero,
    NaN pixels too."""

    def write(rows, columns):
        in_image, in_plane, distance = rows
        for of_image, of_plane, column_distance in columns:
            part = layer_image[in_plane, of_plane]
            part[...] = image[in_image, of_image]
            if beyond is not None:
                part[beyond[distance, column_distance]] = 0
            part *= screen[distance, column_distance]

    for_blocks_of_image(
        write, image.shape, layer_image.shape, processing_function_threads
    )


class LayerAxes(NamedTuple):
    """The layers in w of an image, the kernel along w, and the factors of the pixels by their
    parts along each axis.

    The arrays along l and m begin at the phase centre and end at the farthest pixel, because
    every factor of the pixels is symmetric about the phase centre.
    """

    #: Between two layers, wavelengths; infinite for a single layer without a kernel along w.
    distance: float
    #: The layers on each side of the nearest one that a sample is gridded onto.
    half_support: int
    #: The table of the kernel along w, its oversampling and its interpolation.
    kernel: tuple
    #: The phase of a sample over its w in distances of the layers, radians.
    phase: float
    #: Direction cosines of the pixels.
    l: np.ndarray
    m: np.ndarray
    #: Corrections of the kernel along u and v at these pixels.
    correction_l: np.ndarray
    correction_m: np.ndarray
    #: The image coordinate along w (see the module docstring) is
    #: ``x = x_per_n (n - 1) + x_at_one``.
    x_per_n: float
    x_at_one: float
    #: The correction along w over ``|x|``, a scipy.interpolate.CubicSpline; None for a single
    #: layer.
    correction_w: object


class _Layers(NamedTuple):
    """The layers in w of an image, and one quadrant of the factors of the pixels: ``[i, j]``
    belongs to the four pixels ``i`` rows and ``j`` columns from the phase centre."""

    #: As in :class:`LayerAxes`.
    distance: float
    half_support: int
    kernel: tuple
    phase: float
    #: What all layers have in common: ``n`` or ``1 / n``, the corrections, and the signs of
    #: an image that is not centred (see
    #: :mod:`~astroviper.processing_functions.imaging.utils.image_blocks`).
    factor: np.ndarray
    #: The factor from one layer to the next one, ``exp(+-2 pi i x)``.
    step: np.ndarray
    #: The pixels beyond the celestial sphere; None for none.
    beyond: np.ndarray | None


def _width_along_w(fft_padding):
    """The range of ``x`` of the pixels, ``R D`` (see the module docstring)."""
    return _KEPT_FRACTION / max(fft_padding, _LEAST_W_PADDING)


def layer_axes(sample_sets, img_xds, gcf_xds, fft_padding, n_uv, sign):
    """The layers in w for the samples of some measurement sets.

    Parameters
    ----------
    sample_sets : sequence of WSamples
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
    LayerAxes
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
    of_pixels = {
        "l": l, "m": m, "correction_l": correction_l, "correction_m": correction_m,
    }  # fmt: skip

    # In each row n is smallest for the last pixel on the celestial sphere.
    rest = 1 - l**2
    last = np.searchsorted(m**2, rest) - 1
    w_range = 1 - np.sqrt((rest - m[last] ** 2)[last >= 0].min())
    largest_w = 0.0
    for samples in sample_sets:
        w = samples.uvw[..., 2]
        largest_w_of_set = np.abs(w[np.isfinite(w)]).max(initial=0)
        largest_w_of_set *= samples.frequency.max(initial=0) / speed_of_light
        largest_w = max(largest_w, largest_w_of_set)
    # The error of the kernel halfway to the edge of the image: at the edge itself it
    # is far larger for a small padding.
    if 2 * np.pi * largest_w * w_range < map_error(gcf_xds, 0.25 / fft_padding):
        # One layer without a phase: a kernel along w of one point.
        return LayerAxes(
            distance=np.inf,
            half_support=0,
            kernel=(np.ones(1), 1, "nearest"),
            phase=0.0,
            x_per_n=0.0,
            x_at_one=0.0,
            correction_w=None,
            **of_pixels,
        )
    width = _width_along_w(fft_padding)
    # The transform of the kernel table at every pixel takes a minute for an image
    # of 4000 pixels. A spline through 1024 values follows it to 1e-9; correction_1D
    # keeps the values.
    values = correction_1D(gcf_xds, 2048)[1024:]
    kernel = gcf_xds["ANTI_ALIAS"].attrs
    return LayerAxes(
        distance=width / w_range,
        half_support=kernel["support"] // 2,
        kernel=(
            _table_along_w(gcf_xds),
            kernel["oversampling"],
            kernel["interpolation"],
        ),
        phase=-sign * np.pi * width,
        x_per_n=width / w_range,
        x_at_one=width / 2,
        correction_w=CubicSpline(np.arange(1024) / 2048, values),
        **of_pixels,
    )


def _make_layers(sample_sets, img_xds, gcf_xds, fft_padding, n_uv, sign):
    """The :class:`_Layers` for the samples of some measurement sets, with the parameters of
    :func:`layer_axes`."""
    axes = layer_axes(sample_sets, img_xds, gcf_xds, fft_padding, n_uv, sign)
    n_squared = 1 - axes.l[:, None] ** 2 - axes.m**2
    beyond = n_squared <= 0
    n = np.sqrt(n_squared, out=np.ones_like(n_squared), where=~beyond)
    factor = np.where(beyond, 0, n if sign < 0 else 1 / n)
    factor /= axes.correction_l[:, None] * axes.correction_m
    factor[1::2] *= -1
    factor[:, 1::2] *= -1
    if sign < 0:
        # The inverse FFT divides by the number of pixels.
        factor *= np.prod(n_uv)
    step = np.broadcast_to(1.0, factor.shape)
    if axes.correction_w is not None:
        x = (n - 1) * axes.x_per_n + axes.x_at_one
        factor /= axes.correction_w(np.abs(x))
        step = np.exp(2j * np.pi * sign * x)
    return _Layers(
        axes.distance,
        axes.half_support,
        axes.kernel,
        axes.phase,
        factor=factor,
        step=step,
        beyond=beyond if beyond.any() else None,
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


def _layers_with_samples(
    parts, layers, screen, processing_function_threads, weighted=False
):
    """Yield the layers that samples of a plane reach.

    Parameters
    ----------
    parts : list of _PlaneSamples
        The samples of the plane.
    layers : _Layers
        The layers of the image.
    screen : numpy.ndarray
        Changed in place: one quadrant of the factor of the pixels for the layer whose
        samples were yielded last.
    processing_function_threads : int
        Threads of the factor of the pixels.
    weighted : bool, optional
        Whether samples with the weight 0 or NaN do not count.

    Yields
    ------
    blocks : generator
        The samples of the layer (:func:`_samples_of_layer`).
    """
    nearest = set()
    for part in parts:
        for rows, position in _positions(part, layers):
            if weighted:
                index, _ = _select(part, rows)
                weights = part.samples.weight[index]
                position = position[(np.nan_to_num(weights) != 0).any(axis=-1)]
            nearest.update(np.unique(np.floor(position + 0.5)).astype(int).tolist())
    reach = range(-layers.half_support, layers.half_support + 1)
    numbers = sorted({number + step for number in nearest for step in reach})
    logger.debug(f"w_projection: {len(numbers)} layers in w for an image plane")
    previous = None
    for number in numbers:
        _write_screen(screen, layers, number, previous, processing_function_threads)
        previous = number
        yield _samples_of_layer(parts, layers, number)


def _write_screen(screen, layers, number, previous, processing_function_threads):
    """Write one quadrant of the factor of the pixels of the layer ``number`` into
    ``screen``, which has that of the layer ``previous``."""

    def write(rows):
        if number - 1 == previous:
            screen[rows] *= layers.step[rows]
        else:
            np.multiply(
                layers.step[rows] ** number, layers.factor[rows], out=screen[rows]
            )

    for_row_blocks(write, screen.shape, processing_function_threads)


def _samples_of_layer(parts, layers, number):
    """Yield the samples within the reach of the kernel of a layer, in blocks of rows.

    Yields
    ------
    part : _PlaneSamples
        Where the samples are from.
    index, uvw : tuple of numpy.ndarray, numpy.ndarray
        The rows of the samples (:func:`_select`).
    along_w : numpy.ndarray
        ``[row, channel, 1]``, the kernel along w times the factor of the channel, zero for
        samples beyond its reach.
    phase : numpy.ndarray
        ``[row, channel, 1]``, the factor of the w term that belongs to the samples
        (see the module docstring).
    """
    from astroviper.processing_functions.imaging.gridding_convolution_functions.kernel_lookup import (
        kernel_values,
    )

    for part in parts:
        for rows, position in _positions(part, layers):
            inside = np.abs(number - np.floor(position + 0.5)) <= layers.half_support
            reached = np.flatnonzero(inside.any(axis=1))
            if not reached.size:
                continue
            position, inside = position[reached], inside[reached]
            along_w = np.zeros(position.shape)
            along_w[inside] = kernel_values(*layers.kernel, number - position[inside])
            along_w *= part.factor
            phase = np.exp(1j * layers.phase * position)
            yield (
                part,
                *_select(part, rows[reached]),
                along_w[..., None],
                phase[..., None],
            )
