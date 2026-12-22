"""The direct Fourier transform between the visibilities and the image.

It sums over the visibilities and the image pixels with the threaded C++
kernels of ``gridders/direct_fourier_transform/direct_fourier_transform_cpp``,
in the convention of
:mod:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform`: no uv
grid, padding, FFT or correction.
"""

from types import MappingProxyType

import numpy as np

from astroviper.processing_functions.imaging.gridders.gridder_base import Gridder


class GridderDirectFourierTransform(Gridder):
    """The direct Fourier transform; its methods follow the contracts of :class:`Gridder`.

    It accumulates into the images themselves, typed ``"sky"`` and
    ``"point_spread_function"``, and its normalization holds the sums of the
    weights. It applies no term of ``gcf_xds``: its methods accept and ignore
    ``gcf_xds`` and ``fft_padding``. All times go to time plane 0,
    polarization ``p`` to plane ``p``.
    """

    name = "direct_fourier_transform"
    normalization = "sum_of_weights"
    gcf_terms = ()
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
        """:meth:`Gridder.resolve_gridding_kernel_params`: ``None``, and it refuses a recipe."""
        if gridding_kernel_params is not None:
            raise ValueError(
                f"gridder={GridderDirectFourierTransform.name!r} has no gridding "
                "kernel: gridding_kernel_params must be None."
            )

    @staticmethod
    def make_gcf_xds(gridding_kernel_params, fft_padding):
        """:meth:`Gridder.make_gcf_xds`: ``None``, and it refuses a recipe."""
        GridderDirectFourierTransform.resolve_gridding_kernel_params(
            gridding_kernel_params
        )

    @staticmethod
    def grid_layout(img_xds, leading_shape, uv_sampling, fft_padding, complex_dtype):
        """:meth:`Gridder.grid_layout`: the image size, typed ``"sky"`` or ``"point_spread_function"``.

        The sky is ``complex_dtype`` in a four-correlation basis; otherwise the
        array is float32 for ``complex64`` and float64 for ``complex128``.
        """
        from astroviper.processing_functions.imaging.utils.imaging_polarization import (
            is_four_correlation_basis,
        )

        # The sky in a four-correlation basis is complex (a cross hand is not
        # conjugate symmetric on its own), as the anti-alias gridder makes it.
        float_dtype = (
            np.float32 if np.dtype(complex_dtype) == np.complex64 else np.float64
        )
        image_dtype = (
            np.dtype(complex_dtype)
            if not uv_sampling
            and is_four_correlation_basis(img_xds.polarization.values)
            else float_dtype
        )
        return (
            (*leading_shape, img_xds.sizes["l"], img_xds.sizes["m"]),
            np.dtype(image_dtype),
            ("l", "m"),
            "point_spread_function" if uv_sampling else "sky",
        )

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
        kernels: str | dict | None = None,
    ):
        """:meth:`Gridder.grid` with the C++ ``dft_image``."""
        from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp import (
            dft_image,
        )

        if kernels is not None:
            from astroviper._kernels import resolve

            dft_image = resolve(kernels, "dft_image", "dft_image")

        GridderDirectFourierTransform._call_kernel(
            dft_image,
            True,
            ms_xds,
            img_xds,
            weights,
            time_map,
            frequency_map,
            polarization_map,
            grid,
            normalization,
            ms_data_group_in_name,
            processing_function_threads,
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
        kernels: str | dict | None = None,
    ):
        """:meth:`Gridder.grid_uv_sampling` with the C++ ``dft_image_uv_sampling``."""
        from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp import (
            dft_image_uv_sampling,
        )

        if kernels is not None:
            from astroviper._kernels import resolve

            dft_image_uv_sampling = resolve(
                kernels, "dft_image", "dft_image_uv_sampling"
            )

        GridderDirectFourierTransform._call_kernel(
            dft_image_uv_sampling,
            False,
            ms_xds,
            img_xds,
            weights,
            time_map,
            frequency_map,
            polarization_map,
            grid,
            normalization,
            ms_data_group_in_name,
            processing_function_threads,
        )

    @staticmethod
    def _call_kernel(
        kernel,
        with_correlated_data,
        ms_xds,
        img_xds,
        weights,
        time_map,
        frequency_map,
        polarization_map,
        grid,
        normalization,
        ms_data_group_in_name,
        processing_function_threads,
    ):
        """Call ``kernel``, the C++ transform of the visibilities or of the weights."""
        from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
            image_direction_cosines,
        )
        from astroviper.processing_functions.imaging.utils.plane_mapping import (
            checked_plane_maps,
        )

        ms_data_group_in = ms_xds.attrs["data_groups"][ms_data_group_in_name]
        time_map, frequency_map, polarization_map = checked_plane_maps(
            ms_xds, grid.shape[:3], time_map, frequency_map, polarization_map
        )
        # The bindings take the visibilities, uvw and weights without conversion.
        uvw = np.ascontiguousarray(
            ms_xds[ms_data_group_in["uvw"]].values, dtype=np.float64
        )
        weight = np.ascontiguousarray(weights, dtype=np.float64)
        frequency_coord = np.ascontiguousarray(
            ms_xds.frequency.values, dtype=np.float64
        )
        l, m = image_direction_cosines(img_xds)
        correlated_data = (
            (
                np.ascontiguousarray(
                    ms_xds[ms_data_group_in["correlated_data"]].values,
                    dtype=np.complex128,
                ),
            )
            if with_correlated_data
            else ()
        )
        kernel(
            grid,
            normalization,
            *correlated_data,
            uvw,
            frequency_coord,
            frequency_map,
            time_map,
            polarization_map,
            weight,
            l,
            m,
            processing_function_threads=processing_function_threads,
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
        kernels: str | dict | None = None,
    ):
        """:meth:`Gridder.degrid` with the C++ ``dft_predict``.

        It allocates a missing output variable as complex128 zeros, registers
        the output data group at every call and refuses an image whose
        polarization axis differs from the measurement set's and a frequency
        map that does not fit the model and the measurement set.
        """
        from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform import (
            image_direction_cosines,
            model_visibilities,
        )
        from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform_cpp import (
            dft_predict,
        )
        from astroviper.processing_functions.imaging.utils.plane_mapping import (
            checked_plane_maps,
        )
        from astroviper.utils.data_group_tools import create_data_groups_in_and_out

        if kernels is not None:
            from astroviper._kernels import resolve

            dft_predict = resolve(kernels, "dft", "dft_predict")
        if ms_data_group_out_modified is None:
            ms_data_group_out_modified = {"correlated_data": "VISIBILITY_MODEL"}
        ms_data_group_in, ms_data_group_out = create_data_groups_in_and_out(
            ms_xds,
            data_group_in_name=ms_data_group_in_name,
            data_group_out_name=ms_data_group_out_name,
            data_group_out_modified=dict(ms_data_group_out_modified),
            overwrite=overwrite,
        )
        time_map, frequency_map, polarization_map = checked_plane_maps(
            ms_xds, grid.shape[:3], time_map, frequency_map, polarization_map
        )
        output_visibilities = model_visibilities(
            ms_xds,
            ms_data_group_in,
            ms_data_group_out,
            ms_data_group_out_name,
            description=description,
        )
        l, m = image_direction_cosines(img_xds)
        dft_predict(
            np.ascontiguousarray(grid),
            output_visibilities.values,
            np.ascontiguousarray(
                ms_xds[ms_data_group_in["uvw"]].values, dtype=np.float64
            ),
            np.ascontiguousarray(ms_xds.frequency.values, dtype=np.float64),
            frequency_map,
            time_map,
            polarization_map,
            l,
            m,
            processing_function_threads=processing_function_threads,
        )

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
        """:meth:`Gridder.uv_to_image` by :func:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform.normalize_dft_image`.

        The accumulated arrays are the images of the roles of
        ``image_data_group_out_modified`` in the output data group; they are
        divided by their normalization in place. It transforms nothing, so it
        accepts and does not use ``image_params``, ``gcf_xds``,
        ``image_data_group_in_name``, ``overwrite``,
        ``image_data_variables_keep``, ``processing_function_threads``,
        ``fft_backend``, ``complex_dtype`` and ``kernels``.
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

        With a ``new_polarization_basis`` the images of the roles of
        ``data_variables_to_process`` are replaced in ``img_xds`` by new images
        in that basis. An output data group of another name than the input
        group is registered with these images. The settings of the FFT and of
        the uv grids are not used.
        """
        if plane_dim not in ("frequency", "taylor_term") or (
            plane_dim == "taylor_term" and new_polarization_basis is not None
        ):
            raise ValueError(
                "plane_dim must be 'frequency', or 'taylor_term' without "
                f"new_polarization_basis; received plane_dim={plane_dim!r} and "
                f"new_polarization_basis={new_polarization_basis!r}."
            )
        data_group_in = img_xds.attrs["data_groups"][image_data_group_in_name]
        roles = data_variables_to_process or ["sky"]
        if new_polarization_basis is not None:
            from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
                transform_polarization_basis,
            )

            for role in roles:
                name = data_group_in[role]
                converted = transform_polarization_basis(
                    img_xds[[name]], new_polarization_basis, overwrite=False
                )[name]
                img_xds[name] = (converted.dims, converted.values, converted.attrs)
        if image_data_group_out_name != image_data_group_in_name:
            from astroviper.utils.data_group_tools import modify_data_groups_xds

            modify_data_groups_xds(
                img_xds,
                image_data_group_out_name,
                {role: data_group_in[role] for role in roles},
                description="Model images for the direct Fourier transform.",
            )
