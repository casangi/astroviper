"""The interface of the imagers.

An imager holds the stages of one imaging mode that the imaging cycle calls:
the setup, the residual update, the combination of its parts, the automatic
mask, the statistics of the stop test, the model update, the accumulation
and installation of a continuum model, and the conclusion.
"""

from astroviper.utils.interface import Interface


class Imager(metaclass=Interface):
    """Base class of the imagers.

    An interface class (:class:`~astroviper.utils.interface.Interface`): the
    constants declare an imager, and its static methods are called through
    the class. Here the methods raise ``NotImplementedError``. The arguments
    and the return value of each method follow :attr:`imaging_kind` (see
    Notes).

    Attributes
    ----------
    name : str or None
        Registry key of the imager.
    imaging_kind : str or None
        ``"cube"`` or ``"continuum"``.
    field_layout : str or None
        ``"single_field"``.
    continuum_mode : str or None
        The ``continuum_mode`` of a continuum imager; ``None`` for a cube.
    image_formation : str or None
        Where a continuum imager forms its images: ``"partition"``, each map
        task those of its own channels; ``"reduced"``, once, from the reduced
        products. ``None`` for a cube.
    static_variables : tuple of str
        The variables of a continuum imager's map tasks that the reducer
        ``combine_continuum_chunks`` takes from the first input holding each
        and requires to agree in the others, unless its parameters give
        ``static_variables``; ``()`` for a cube.
    model_state_variables : tuple of str
        The variables of a continuum imager's model state, which
        :meth:`accumulate_model` copies from a model-update image;
        ``()`` for a cube.
    approximate_hessian : bool or None
        Whether the model update of a continuum imager uses an approximate
        Hessian, so that the model-update node checks the refreshed residual
        for divergence (except with Asp); ``None`` for a cube.

    Notes
    -----
    The imagers form two families, by :attr:`imaging_kind`; within a family
    each method has one signature and one return structure.

    ``"cube"``
        Implements :meth:`imaging_setup`, :meth:`residual_update`,
        :meth:`combine`, :meth:`auto_mask`, :meth:`residual_imaging_dict`,
        :meth:`model_update` and :meth:`imaging_conclude` with the arguments
        and return values listed in each;
        :func:`~astroviper.processing_functions.imaging.imaging_cycle.imaging_cycle`
        calls them, on frequency planes. The other methods are left to this
        class.
    ``"continuum"``
        The subclasses of
        :class:`~astroviper.processing_functions.imaging.imager_continuum_base.ImagerContinuum`.
        They implement every method, on Taylor terms, with the
        ``"continuum"`` arguments and return values that each method states
        (those listed, for a method for ``"continuum"`` only); the caller is
        named in each method.
    """

    name = None
    imaging_kind = None
    field_layout = None
    continuum_mode = None
    image_formation = None
    static_variables = ()
    model_state_variables = ()
    approximate_hessian = None

    @staticmethod
    def imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        imaging_weights_params,
        cycle_control_params,
        processing_set_data_group_name="corrected",
        single_precision_image=True,
        processing_function_threads=1,
        fft_backend="pyfftw",
        image_data_variables_keep=None,
        image_data_group_out_name="residual",
        psf_fitting_method="astroviper",
        gridding_kernel_params=None,
        primary_beam_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
    ):
        """Make the once-per-chunk products before the imaging cycles.

        For ``"continuum"``: the arguments ``ps_xdt, img_xds, image_params,
        n_taylor_terms, reference_frequency, processing_set_data_group_name,
        ps_data_group_name, image_data_group_out_name, image_data_variables_keep,
        make_primary_beam_taylor, gridding_kernel_params,
        processing_function_threads, fft_backend, complex_dtype, float_dtype, *,
        gridder, kernels``, which
        :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_setup.imaging_setup_continuum_single_field`
        passes under these names; it makes the PSFs and the primary beam and
        returns ``(img_xds, point_spread_function_return_df,
        T_make_point_spread_function, T_primary_beam)``.

        Parameters
        ----------
        ps_xdt, img_xds, image_params, imaging_weights_params, processing_set_data_group_name, single_precision_image, processing_function_threads, fft_backend, image_data_variables_keep, image_data_group_out_name, psf_fitting_method, gridding_kernel_params, primary_beam_params, input_checked, gridder
            As for
            :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_setup.imaging_setup_single_field`.
        cycle_control_params : dict or None
            The cycle controls of the imaging cycles; with
            ``exact_psf_subtraction`` and ``max_iter > 0`` the setup also
            makes the PSF of twice the image size. ``None`` for a setup
            without imaging cycles (the PSF node task), which does not make it.
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

        Returns
        -------
        img_xds : xarray.Dataset
            The image dataset with the setup's products.
        timing_df : pandas.DataFrame
            One-row timing frame of the setup; its last column
            ``T_subtraction_psf`` when the PSF of twice the image size is made.
        setup_deconvolve_params : dict
            Entries for the deconvolution parameters of every model update:
            ``{"subtraction_psf_cube": ...}`` when that PSF is made, else empty.
        """
        raise NotImplementedError

    @staticmethod
    def residual_update(
        ps_xdt,
        img_xds,
        image_params,
        model_exists,
        processing_set_data_group_name="corrected",
        instrument_polarization_basis="linear",
        single_precision_image=True,
        processing_function_threads=1,
        fft_backend="pyfftw",
        image_data_variables_keep=None,
        image_data_group_in_name="model",
        image_data_group_out_name="residual",
        last_residual_update=False,
        gridding_kernel_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
    ):
        """Make the residual of the current model.

        For ``"continuum"``: the arguments ``ps_xdt, img_xds, model_uv_xds,
        image_params, is_first_cycle, model_xds, primary_beam_xds,
        instrument_polarization_basis, single_precision_image,
        processing_function_threads, fft_backend, visibility_memory_mode,
        observed_visibility_grid_xds, image_data_group_in_name,
        image_data_group_out_name, gridding_kernel_params, n_taylor_terms,
        reference_frequency, complex_dtype, ps_data_group_name, fft_padding,
        gcf_xds, *, gridder, kernels``, which
        :func:`~astroviper.processing_functions.imaging.residual_update.residual_update.residual_update_grid_continuum_single_field`
        passes under these names; in a later cycle it predicts the model
        visibilities and forms the residual, then grids, and returns
        ``(img_xds, T_degrid, T_residual_vis, T_grid,
        make_undeconvolved_image_return_df)``.

        Parameters
        ----------
        ps_xdt, img_xds, image_params, model_exists, processing_set_data_group_name, instrument_polarization_basis, single_precision_image, processing_function_threads, fft_backend, image_data_variables_keep, image_data_group_in_name, image_data_group_out_name, last_residual_update, gridding_kernel_params, input_checked, gridder
            As for
            :func:`~astroviper.processing_functions.imaging.residual_update.residual_update.residual_update_cube_single_field`.
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

        Returns
        -------
        img_xds : xarray.Dataset
            The image dataset with the residual.
        timing_df : pandas.DataFrame
            One-row timing frame of the residual update.
        """
        raise NotImplementedError

    @staticmethod
    def prepare_combine(
        img_xds,
        image_params,
        primary_beam_xds,
        single_precision_image,
        processing_function_threads,
        fft_backend,
        visibility_memory_mode,
        is_first_cycle,
        primary_beam_limit,
        mvc_model_update_approximation,
        gridding_kernel_params,
        *,
        kernels: str | dict | None = None,
    ):
        """Prepare the products of a continuum map task for their reduction.

        For ``"continuum"`` only:
        :func:`~astroviper.processing_functions.imaging.imager_continuum_base.residual_update_continuum_single_field`
        calls it after the residual update.

        Parameters
        ----------
        img_xds, image_params, primary_beam_xds, single_precision_image, processing_function_threads, fft_backend, visibility_memory_mode, is_first_cycle, primary_beam_limit, mvc_model_update_approximation, gridding_kernel_params
            As for
            :func:`~astroviper.processing_functions.imaging.imager_continuum_base.residual_update_continuum_single_field`.
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

        Returns
        -------
        img_xds : xarray.Dataset
            The image dataset with the products the reduction combines.
        T_local_ifft : float
            Seconds of the preparation; ``0.0`` without one.
        """
        raise NotImplementedError

    @staticmethod
    def additive_variables(
        gridder, is_first_cycle, restore, mvc_model_update_approximation
    ):
        """Name the variables of the continuum map tasks that their reduction sums.

        For ``"continuum"`` only:
        :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.image_continuum_single_field`
        calls it in each imaging cycle; its reducer
        :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.combine_continuum_chunks`
        sums these variables of the map tasks over the frequency partitions.

        Parameters
        ----------
        gridder, restore, mvc_model_update_approximation
            As for
            :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.image_continuum_single_field`.
        is_first_cycle : bool
            Whether the map tasks are those of the first imaging cycle.

        Returns
        -------
        tuple of str
            The names of the variables to sum.
        """
        raise NotImplementedError

    @staticmethod
    def combine(img_xds):
        """Make the image from the products of the residual update.

        For ``"continuum"``: the arguments ``img_xds, input_params, config,
        image_params, n_taylor_terms, reference_frequency,
        image_data_group_name, mvc_model_update_approximation,
        residual_output_name, gridder, *, initialize_static_products``, which
        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field._prepare_continuum_image`
        passes under these names; it makes the residual Taylor images of the
        reduced products (with ``initialize_static_products`` also the Taylor
        PSFs) and returns ``img_xds``.

        Parameters
        ----------
        img_xds : xarray.Dataset
            The image dataset of one residual update.

        Returns
        -------
        xarray.Dataset
            The image dataset; a cube has nothing to combine.
        """
        raise NotImplementedError

    @staticmethod
    def static_products(
        img_xds,
        input_params,
        reference_frequency,
        image_data_group_name,
        mvc_model_update_approximation,
        static_image_variable_names,
    ):
        """Make or check the primary beam of the static products and name them.

        For ``"continuum"`` only:
        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field._prepare_continuum_image`
        calls it in the first imaging cycle, after the PSF fit.

        Parameters
        ----------
        img_xds, input_params, reference_frequency, image_data_group_name, mvc_model_update_approximation
            As in
            :func:`~astroviper.node_tasks.imaging.image_continuum_single_field._prepare_continuum_image`.
        static_image_variable_names : tuple of str
            The image variables of the static products common to the imagers.

        Returns
        -------
        img_xds : xarray.Dataset
            The image dataset with the primary beam of the static products.
        static_image_variable_names : tuple of str
            The image variables of the static products.
        static_variable_names : tuple of str
            Those and the other variables the static products keep.
        """
        raise NotImplementedError

    @staticmethod
    def fit_primary_beam_taylor(input_data, input_params):
        """Fit the primary-beam Taylor terms of the restore to the reduced products.

        For ``"continuum"`` only:
        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field.continuum_cycle_append_node`
        calls it in the first imaging cycle.

        Parameters
        ----------
        input_data : dict
            The reduced result; its ``"image"`` holds the reduced products.
        input_params : dict
            The parameters of the append node.

        Returns
        -------
        xarray.Dataset or None
            The fitted primary-beam Taylor terms; ``None`` without a fit.
        """
        raise NotImplementedError

    @staticmethod
    def auto_mask(
        img_xds,
        auto_mask_params,
        primary_beam_limit=0.0,
        planes_stopped=None,
        threshold_reached=None,
        processing_function_threads=1,
        image_data_group_in_name="residual",
        image_data_group_out_name="residual",
        image_data_group_out_modified=None,
        fft_backend="scipy",
        *,
        input_checked: bool = False,
    ):
        """Update the automatic clean mask from the residual.

        For ``"continuum"``: the arguments ``img_xds, auto_mask_params,
        auto_mask_state, primary_beam_limit, threshold_reached,
        processing_function_threads, image_data_group_in_name,
        image_data_group_out_name, fft_backend, *, input_checked`` of
        :func:`~astroviper.processing_functions.imaging.imager_continuum_base.make_auto_mask_continuum`,
        which
        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field.continuum_cycle_append_node`
        passes; it updates the mask from Taylor term zero and returns what
        that function returns.

        Parameters
        ----------
        img_xds, auto_mask_params, primary_beam_limit, planes_stopped, threshold_reached, processing_function_threads, image_data_group_in_name, image_data_group_out_name, image_data_group_out_modified, fft_backend, input_checked
            As for
            :func:`~astroviper.processing_functions.image_analysis.make_auto_mask.make_auto_mask`.

        Returns
        -------
        numpy.ndarray
            ``(time, frequency, polarization)`` bool ``planes_stopped``,
            updated.
        """
        raise NotImplementedError

    @staticmethod
    def residual_imaging_dict(img_xds, image_data_group_in_name, cycle_control_params):
        """Record the statistics of the residual for the stop test of cycle control.

        For ``"continuum"``: those of Taylor term zero as one frequency plane
        (:func:`~astroviper.processing_functions.imaging.imager_continuum_base.build_continuum_residual_imaging_dict`),
        for
        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field.model_update_continuum_single_field`.

        Parameters
        ----------
        img_xds, image_data_group_in_name, cycle_control_params
            As for
            :func:`~astroviper.processing_functions.imaging.utils.cycle_control.build_residual_imaging_dict`.

        Returns
        -------
        dict
            The per-plane statistics of the residual.
        """
        raise NotImplementedError

    @staticmethod
    def model_update(
        img_xds,
        deconvolver,
        deconvolve_params,
        model_exists,
        processing_function_threads=1,
        image_data_group_in_name="residual",
        image_data_group_out_name="model",
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
    ):
        """Update the model from the residual.

        For ``"continuum"``: the arguments ``img_xds, deconvolver,
        deconvolve_params, is_first_cycle, processing_function_threads,
        image_data_group_in_name, image_data_group_out_name,
        write_back_deconvolver_residual, *, kernels, input_checked,
        product_config, hessian_cache`` of
        :func:`~astroviper.processing_functions.imaging.model_update.model_update.model_update_mtmfs_single_field`,
        which
        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field.model_update_continuum_single_field`
        passes; it returns what that function returns.

        Parameters
        ----------
        img_xds, deconvolver, deconvolve_params, model_exists, processing_function_threads, image_data_group_in_name, image_data_group_out_name, input_checked
            As for
            :func:`~astroviper.processing_functions.imaging.model_update.model_update.model_update_cube_single_field`.
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

        Returns
        -------
        imaging_dict : dict
            The statistics of the model update.
        timing_df : pandas.DataFrame
            One-row timing frame of the model update.
        """
        raise NotImplementedError

    @staticmethod
    def accumulate_model(
        model_increment_xds,
        previous_model_xds,
        model_state_variables,
        input_checked=False,
    ):
        """Make the accumulated model for the next residual update.

        For ``"continuum"`` only:
        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field._prepare_post_update_continuum_model_state`
        calls it after the model update, with the imager's
        :attr:`model_state_variables`.

        Parameters
        ----------
        model_increment_xds, previous_model_xds, model_state_variables, input_checked
            As for
            :func:`~astroviper.processing_functions.imaging.imager_continuum_base.accumulate_continuum_model`.

        Returns
        -------
        xarray.Dataset
            The accumulated model state.
        """
        raise NotImplementedError

    @staticmethod
    def prepare_model_uv(model_xds, input_params, *, input_checked=False):
        """Prepare the model for the visibility prediction of the next residual update.

        For ``"continuum"`` only:
        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field._prepare_post_update_continuum_model_state`
        calls it after accumulating the model.

        Parameters
        ----------
        model_xds : xarray.Dataset
            The accumulated image-domain Taylor model.
        input_params : dict
            The parameters of the append node.
        input_checked : bool, optional
            As in
            :func:`~astroviper.node_tasks.imaging.image_continuum_single_field._prepare_post_update_continuum_model_state`.

        Returns
        -------
        xarray.Dataset or None
            The model that the visibility prediction of the next residual
            update reads; ``None`` when that prediction starts from the
            image-domain model.
        """
        raise NotImplementedError

    @staticmethod
    def install_model(img_xds, model_xds):
        """Install the accumulated model in the final image.

        For ``"continuum"`` only:
        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field.continuum_finalize_node`
        and
        :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field._finalize_continuum_image`
        call it.

        Parameters
        ----------
        img_xds, model_xds
            As for
            :func:`~astroviper.processing_functions.imaging.imager_continuum_base.install_continuum_model`.

        Returns
        -------
        xarray.Dataset
            The image with the model.
        """
        raise NotImplementedError

    @staticmethod
    def imaging_conclude(
        img_xds,
        cycle_control_params,
        model_exists,
        restore,
        restoration_output,
        restoring_beam,
        image_data_variables_keep,
        processing_function_threads,
        fft_backend,
        *,
        input_checked: bool = False,
    ):
        """Make the products of the image after the last imaging cycle.

        Without a model update, a zero model (and the mask a model update
        would have made); with ``restore``, the restored image.

        For ``"continuum"``: the arguments ``img_xds,
        image_data_group_in_residual_name, processing_function_threads,
        primary_beam_limit, primary_beam_key, restoration_output,
        restoring_beam, fft_backend, restoration_residual_da, image_dims,
        residual_ordered, model_ordered, taylor_coord, beam_taylor,
        pixel_size``, which
        :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.restore_continuum_image`
        passes under these names when it corrects for the primary beam; it
        restores the Taylor terms with that correction and returns
        ``(products, array_timing, corrected_spectral_residual,
        correction_primary_beam)``.

        Parameters
        ----------
        img_xds : xarray.Dataset
            The image dataset after the last residual update.
        cycle_control_params : dict
            The cycle controls of the imaging cycles.
        model_exists : bool
            Whether a model update ran.
        restore, restoration_output, restoring_beam, image_data_variables_keep, processing_function_threads, fft_backend
            As for
            :func:`~astroviper.processing_functions.imaging.imaging_cycle.imaging_cycle`
            (``image_data_variables_keep`` a list).
        input_checked : bool, optional
            Skip the configuration check of the restore.

        Returns
        -------
        img_xds : xarray.Dataset
            The image dataset with the conclusion's products.
        timing_df : pandas.DataFrame or None
            One-row timing frame of the restore; ``None`` without it.
        """
        raise NotImplementedError
