"""The gridder with the beams of the antennas and the w term."""

from types import MappingProxyType

from astroviper.processing_functions.imaging.gridders.gridder_base import (
    LayeredGridder,
)


class GridderAWProjection(LayeredGridder):
    """Gridder of the visibilities of many pointings into one image, with their beams.

    Its methods follow the contracts of :class:`Gridder` and :class:`LayeredGridder`. Each
    visibility gets the beam of its two antennas while it is gridded. The kernel is the
    Fourier transform of this beam and of the w term, from the table of
    :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term.make_aw_term`.
    So the image is the sum over the pointings of what each of them sees, times its beam
    once more, as a weight. The residual update divides it by the weight matrix.

    ``mueller_selection`` of ``gridding_kernel_params`` selects the beam:

    - ``None`` (default): one round beam for all antennas and correlations, the mean power
      beam. It is a weight only: the weight matrix has the true beams, so the fluxes are
      right.
    - all 16 elements of the Mueller matrix: the Jones matrices of the beam models. A
      source then has the noise of the best possible weights also where the beams are not
      round, or have leakage. For the VLASS an image takes 5 to 7 times as long, and the
      table needs up to 0.07 GB for each pair of beam models and channel. For circular
      receptors a part of the elements is possible: 0, 5, 10 and 15 (0 and 15 for two
      correlations), and ``(ba, dc)`` for each ``(ab, cd)``.

    The Measurement Sets need ``tangent_plane_geometry_xds``, and ``gcf_xds`` the variables
    of the table: both come from
    :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`.
    The images have no factor ``n`` (``n_power`` is 0). The centre of an image of the sky
    can be any place around the tangent point; that of a point spread function must be the
    tangent point. All times go to time plane 0, polarization ``p`` to plane ``p``.
    """

    name = "aw_projection"
    normalization = "sum_of_weights"
    gcf_terms = ("anti_alias", "a_term", "w_term")
    applies_w_term = True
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
        kernel and ``mueller_selection`` and ``n_w_layers`` of the table."""
        from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
            resolve_gridding_kernel_params,
        )
        from astroviper.processing_functions.imaging.gridding_convolution_functions.aw_term import (
            split_aw_term_params,
        )

        aw_term_params, anti_alias_params = split_aw_term_params(
            gridding_kernel_params, has_w_term=True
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
            gridding_kernel_params, has_w_term=True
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
        GridderAWProjection.grid_measurement_sets(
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
        GridderAWProjection.grid_measurement_sets(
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
        GridderAWProjection.degrid_measurement_sets(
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
        """:meth:`LayeredGridder.grid_measurement_sets`: every w layer with
        ``aw_projection_grid`` and an FFT.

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
        """:meth:`LayeredGridder.degrid_measurement_sets`: every w layer with an FFT
        and ``aw_projection_degrid``.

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
            raise ValueError("to_stokes: aw_projection has no uv grid.")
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
