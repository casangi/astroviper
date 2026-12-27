"""The gridder with the beams of the antennas, without the w term."""

from types import MappingProxyType

from astroviper.processing_functions.imaging.gridders.gridder_base import (
    LayeredGridder,
)


class GridderAProjection(LayeredGridder):
    """The gridder ``aw_projection`` without the w term, for short baselines.

    Its methods follow the contracts of :class:`Gridder` and :class:`LayeredGridder`, and
    :class:`~astroviper.processing_functions.imaging.gridders.aw_projection.gridder_aw_projection.GridderAWProjection`
    tells how it applies the beams. All visibilities are in one layer, at ``w = 0``, and the
    kernel has no w term. So there is no parameter ``n_w_layers``.

    The phase that is left out is ``w (cos(theta) - 1)`` turns, with ``w`` along the
    direction of the tangent point and ``theta`` the angle between a source and the pointing
    of a visibility. So the size of the beam counts, not that of the image.
    """

    name = "a_projection"
    normalization = "sum_of_weights"
    gcf_terms = ("anti_alias", "a_term")
    applies_w_term = False
    applies_beam = True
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
        """:meth:`Gridder.resolve_gridding_kernel_params`: the parameters of the anti-alias
        kernel and ``mueller_selection`` of the table."""
        from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
            resolve_gridding_kernel_params,
        )
        from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
            split_aw_term_params,
        )

        aw_term_params, anti_alias_params = split_aw_term_params(
            gridding_kernel_params, has_w_term=False
        )
        return {**resolve_gridding_kernel_params(anti_alias_params), **aw_term_params}

    @staticmethod
    def make_gcf_xds(gridding_kernel_params, fft_padding):
        """:meth:`Gridder.make_gcf_xds`: the anti-alias kernel, for :meth:`grid_uv_sampling`.

        :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`
        adds the table of the beams, which needs the data.
        """
        from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
            make_gridding_kernel,
        )
        from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
            split_aw_term_params,
        )

        _, anti_alias_params = split_aw_term_params(
            gridding_kernel_params, has_w_term=False
        )
        return make_gridding_kernel(anti_alias_params, fft_padding)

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
        GridderAProjection.grid_measurement_sets(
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
        """:meth:`Gridder.grid_uv_sampling`: without the beams, as w_projection.

        The centre of the image, the pixel ``n // 2`` of each axis, must be the tangent
        point.
        """
        GridderAProjection.grid_measurement_sets(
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
        GridderAProjection.degrid_measurement_sets(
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
        """:meth:`LayeredGridder.grid_measurement_sets`: ``aw_projection_grid`` and an FFT.

        With ``uv_sampling`` it is that of the w-projection gridder, without the beams.
        """
        if uv_sampling:
            from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
                check_center_of_uv_sampling,
            )
            from astroviper.processing_functions.imaging.gridders.w_projection.gridder_w_projection import (
                GridderWProjection,
            )

            check_center_of_uv_sampling(img_xds)
            GridderWProjection.grid_measurement_sets(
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
                channel_factor=channel_factor,
                uv_sampling=True,
                fft_backend=fft_backend,
                kernels=kernels,
            )
            return
        from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
            add_aw_projection_image,
        )

        add_aw_projection_image(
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
            processing_function_threads,
            channel_factor=channel_factor,
            fft_backend=fft_backend,
            kernels=kernels,
        )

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
        """:meth:`LayeredGridder.degrid_measurement_sets`: an FFT and
        ``aw_projection_degrid``.

        It allocates a missing output variable as complex128 zeros and registers the output
        data group at every call. The beams end at ``BEAM_RADIUS`` of the table: a
        visibility whose beam does not reach the images is 0.
        The images can have all four correlations when the data have two: the beams take
        parts of the others into RR and LL.
        """
        from astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image import (
            predict_aw_projection_visibilities,
        )

        predict_aw_projection_visibilities(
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
            processing_function_threads,
            description,
            channel_factor=channel_factor,
            fft_backend=fft_backend,
            kernels=kernels,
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
            raise ValueError("to_stokes: a_projection has no uv grid.")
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
