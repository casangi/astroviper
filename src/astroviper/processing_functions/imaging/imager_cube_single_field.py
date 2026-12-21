"""The imager of a single-field cube."""

from astroviper.processing_functions.imaging.imager_base import Imager
from astroviper.utils.param_docs import shares_param_docs


class ImagerCubeSingleField(Imager):
    """Single-field cube imaging; its methods follow the contracts of :class:`Imager`."""

    name = "cube_single_field"
    imaging_kind = "cube"
    field_layout = "single_field"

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
        """:meth:`Imager.imaging_setup` by :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_setup.imaging_setup_single_field`, then the PSF of the exact PSF subtraction (none with ``cycle_control_params`` ``None``)."""
        import time

        import numpy as np

        from astroviper.processing_functions.imaging.imaging_setup.imaging_setup import (
            imaging_setup_single_field,
        )
        from astroviper.processing_functions.imaging.imaging_setup.make_point_spread_function import (
            make_subtraction_point_spread_function_single_field,
        )

        exact_psf_subtraction = (
            cycle_control_params is not None
            and cycle_control_params.get("exact_psf_subtraction", False)
        )
        # The polarization basis of the imaging weights, which the setup below
        # turns to Stokes on img_xds.
        correlation_coords = img_xds.polarization.values.copy()

        img_xds, timing_df = imaging_setup_single_field(
            ps_xdt,
            img_xds,
            image_params,
            imaging_weights_params,
            processing_set_data_group_name=processing_set_data_group_name,
            single_precision_image=single_precision_image,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            image_data_variables_keep=image_data_variables_keep,
            image_data_group_out_name=image_data_group_out_name,
            psf_fitting_method=psf_fitting_method,
            gridding_kernel_params=gridding_kernel_params,
            primary_beam_params=primary_beam_params,
            kernels=kernels,
            input_checked=input_checked,
            gridder=gridder,
        )

        # exact_psf_subtraction: the PSF of twice the image size, made once and
        # used by the model updates only for the subtraction.
        setup_deconvolve_params = {}
        if exact_psf_subtraction and cycle_control_params["max_iter"] > 0:
            start = time.time()
            subtraction_psf_cube, _ = (
                make_subtraction_point_spread_function_single_field(
                    ps_xdt,
                    img_xds,
                    image_params,
                    correlation_coords,
                    ms_data_group_in_name=processing_set_data_group_name,
                    gridding_kernel_params=gridding_kernel_params,
                    processing_function_threads=processing_function_threads,
                    fft_backend=fft_backend,
                    complex_dtype=np.complex64
                    if single_precision_image
                    else np.complex128,
                    kernels=kernels,
                    gridder=gridder,
                )
            )
            timing_df["T_subtraction_psf"] = time.time() - start
            setup_deconvolve_params["subtraction_psf_cube"] = subtraction_psf_cube
        return img_xds, timing_df, setup_deconvolve_params

    @staticmethod
    @shares_param_docs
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
        """Run one residual update (:meth:`Imager.residual_update`).

        Degrids the current sky model, forms the residual visibilities, grids them
        and inverse-transforms the grid to a residual image.  The once-per-chunk
        setup (imaging weights, PSF, primary beam and PSF fit) is done beforehand in
        :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_setup.imaging_setup_single_field`,
        so this method only performs the per-cycle work.

        With ``gridder="direct_fourier_transform"`` the model visibilities and
        the residual image are the exact direct Fourier transforms, w term
        included, of the model and of the residual visibilities over the unpadded
        image (no kernel, padding, FFT or correction; see
        :mod:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform`
        for the convention); everything else is unchanged.

        Parameters
        ----------
        ps_xdt : xarray.DataTree
            Visibility data for this chunk.  Model and residual visibilities are
            written into it in place on every non-first cycle.
        img_xds : xarray.Dataset
            Image dataset holding the sky model (input) and residual image (output).
            Modified in place; the model is left as it is.
        image_params : dict
            Image geometry and output coordinates: ``image_size``, ``cell_size``,
            ``phase_direction``, ``time_coords``, ``polarization_coords`` and the
            ``fft_padding`` gridding/FFT padding factor. ``polarization_coords`` is
            ``["I", "Q"]`` (linear feeds) or ``["I", "V"]`` (circular feeds) to image
            the two parallel hands, or ``["I", "Q", "U", "V"]`` to image all four
            correlations (see ``instrument_polarization_basis``). The labels must be a
            nonempty one-dimensional vector. An xarray DataArray must have exactly
            the dimension ``polarization``; other dimension names are rejected.
            ``time_coords`` accepts XRADIO image-factory time formats: numeric MJD
            (UTC) days, numeric strings, ISO time strings, datetime64 values, Python
            datetime objects, or Astropy Time, as scalars or one-dimensional sequences.
            Times must be finite and nonempty; validation preserves the supplied values.
            Distributed single-field imagers require exactly one image time plane and
            an explicit ``fft_padding``. Designed kernels, including the default,
            require padding at least 1.05; CASA's fixed kernel permits 1.0.
        model_exists : bool
            ``False`` for the first residual update (the dirty image: there is no
            sky model to degrid yet); ``True`` once a model update has run, in
            which case the current model is degridded and subtracted first.
        processing_set_data_group_name : str, optional
            Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
        instrument_polarization_basis : str, optional
            Correlation (instrument) polarization basis the gridding is performed in:
            ``"linear"`` or ``"circular"``. The residual update grids and degrids the
            correlations of this basis and the model update deconvolves in the
            Stokes basis, in which the image is written. The Stokes planes requested
            in ``image_params["polarization_coords"]`` fix the correlations that are
            loaded and gridded: the two parallel hands give ``I, Q`` (linear) or
            ``I, V`` (circular), all four correlations give ``I, Q, U, V``. A sample
            is used only if none of its loaded correlations is flagged.
        single_precision_image : bool, optional
            If ``True`` the image-domain arrays (gridded uv grids and sky/PSF/model
            images) are single precision (``complex64`` / ``float32``) and the model
            update runs in single precision; the visibilities always stay double
            precision. If ``False`` the image-domain arrays are double precision.
        processing_function_threads : int, optional
            Number of threads handed to the per-processing-function (C++ / FFT)
            kernels. A distributed application resolves ``0`` (auto) once, before
            its checks, to the CPUs per Dask worker thread of the host with the
            fewest, at least 1 (1 where these are not known, as under MPI), and
            warns when a host's worker threads times the count exceed its CPUs
            (see
            :func:`~astroviper.utils.data_partitioning.resolve_processing_function_threads`).
            Node tasks and processing functions do not resolve ``0``; those that
            check the count refuse it. Given a count below 1, a C++ kernel and the
            PSF fit run one thread, and the Python FFTs pass the count to scipy.fft
            and pyfftw, whose scipy interfaces refuse ``0`` and read a negative
            ``n`` (down to ``-os.cpu_count()``) as ``os.cpu_count() + 1 + n``.
            numpy.fft takes no count: under ``"numpy"`` the Python FFTs run one
            thread.
        fft_backend : str, optional
            FFT library: ``"numpy"`` (``numpy.fft``), ``"scipy"`` (``scipy.fft``) or
            ``"pyfftw"`` (FFTW through pyFFTW). The three round differently; the C++
            kernels' FFTs do not use it.
        image_data_variables_keep : list of str, optional
            Logical image-variable keys to retain on disk (e.g. ``"sky_residual"``,
            ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``).
            The distributed cube writer does not publish UV grids; standalone
            processing functions may retain their working grids in memory.
        image_data_group_in_name : str, optional
            Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
            ``"mask"``) roles name the input data variables.  Datasets without
            data groups fall back to the conventional ``"SKY"`` variable.
        image_data_group_out_name : str, optional
            Image data group that the residual image is written into.  Default
            ``"residual"``.
        last_residual_update : bool, optional
            Unused placeholder retained for call-site compatibility.
        gridding_kernel_params : dict, optional
            The gridding convolution kernel the gridder and degridder use:
            ``type`` (``"prolate_spheroidal_casa"``, Schwab's rational
            approximation of the ``m = 6``, ``alpha = 1`` function with its
            analytic correction, the kernel CASA uses; ``"prolate_spheroidal"``,
            the generalised prolate spheroidal function of Schwab 1984 with its
            bandwidth and weight exponent chosen for the image region the
            ``fft_padding`` keeps; ``"exponential_semicircle"``, the modified
            exponential of a semicircle of Barnett et al. 2019 and Arras et al.
            2021 shaped for that region; or
            ``"least_misfit"``, the table that minimises the map error over that
            region for the lookup used, after Ye et al. 2020), ``support`` (the
            odd number of grid points the kernel spans along one axis; 7 for the
            ``prolate_spheroidal_casa`` kernel, any odd number from 3 for the others),
            ``oversampling`` (samples of the kernel table per uv cell) and
            ``interpolation`` (how the gridders read the table at a stencil
            point: ``"nearest"`` takes the nearest sample, so the lookup error,
            and with it the floor the imaging cycle converges to, falls as 1 over
            the oversampling; ``"linear"`` interpolates the two neighbouring
            samples and the error falls as 1 over its square). Missing keys take
            the defaults ``{"type": "least_misfit", "support": 9,
            "oversampling": 300, "interpolation": "linear"}``, the kernel RADPS
            Memo 13a selects for kernel errors of at most 0.1 sigma at a dynamic
            range of 1e4 (its table for ``fft_padding`` 1.2 ships with the
            package, other paddings solve it at run time); ``None`` is all
            defaults. With the type ``"prolate_spheroidal_casa"`` missing keys
            take CASA's values instead, so that type alone is CASA's kernel and
            sampling, ``{"type": "prolate_spheroidal_casa", "support": 7,
            "oversampling": 100, "interpolation": "nearest"}``, with Schwab's
            analytic correction. A ``prolate_spheroidal``,
            ``exponential_semicircle`` or ``least_misfit`` kernel whose image
            plane correction falls below 1e-6 of its centre value at the edge of
            the image kept (a support too large for the ``fft_padding``, e.g. 17
            at 1.05) is refused. The kernel of the
            former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
            not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
            uses no kernel: ``gridding_kernel_params`` must then be ``None``.
        kernels : str, dict or None, optional
            Implementations of the compute kernels: the DFT prediction (``dft``),
            the DFT imaging (``dft_image``), the Hogbom and Asp model updates
            (``hogbom``, ``asp``), the uv <-> lm FFTs (``fft``), the gridder
            (``grid``) and the imaging-weight gridder (``weights``). It does not
            choose the gridding convolution kernel (the table that ``grid``
            convolves with). ``None`` (default) calls the reference kernels, as
            without this parameter. A string selects implementations: an optional
            leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
            tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
            stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
            bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``,
            ``dft_image=fast`` and ``dft_image=gpu``, which agree to rounding, and
            ``grid=fast`` and ``grid=gpu``, which give ``grid=ref1``'s bits on the
            calls they take; a call they decline (a float32 ``weight`` or a strided
            ``vis_data``, for example: see :mod:`astroviper._kernels.fast.grid`) runs
            the reference as given, on ``processing_function_threads`` threads.
            ``grid=ref1`` is the reference gridder at one thread, whose grids do
            not change from run to run. A dict holds the string under ``"selection"``
            with the options ``"gpu_min_size"`` (a dict ``{kernel: size}``: for each
            kernel, the size, in its unit, below which a ``gpu`` call of it runs on
            the CPU), ``"gpu_memory_limit"`` (bytes, or a percentage such as
            ``"50%"``, of the device memory; a ``gpu`` call that does not fit in it or
            in the free device memory runs on the CPU) and ``"trace"`` (a directory
            for one JSON line per kernel call); see :mod:`astroviper._kernels`.

        input_checked : bool, optional
            Skip configuration checks already performed by the calling layer.
            Runtime checks on newly created data always remain active. For graph nodes
            using an input_params dictionary, its input_checked entry also carries this
            flag. Set it only for an unchanged configuration in the same imaging mode.
        gridder : str, optional
            Registry name of the gridder (a key of
            :data:`~astroviper.processing_functions.imaging.gridders.gridder_registry.GRIDDERS`):
            ``"anti_alias"`` (the default), convolutional gridding with the
            anti-aliasing kernel of ``gridding_kernel_params`` (by default the
            ``least_misfit`` kernel of support 9, oversampling 300 and linear
            lookup), or ``"direct_fourier_transform"``, which replaces the gridding
            and the FFTs by the exact direct Fourier transform over the unpadded
            image, w term included: with the phase
            ``2 pi (u l + v m + w (n - 1))`` and ``n = sqrt(1 - l**2 - m**2)``, the
            model visibilities are ``sum M exp(+i phase) / n`` over the model pixels
            and the image is ``n sum W V exp(-i phase) / sum W`` over the samples,
            the measurement equation of ``simulate_processing_set``. It uses no
            kernel and no ``fft_padding``. Its cost is proportional to the samples
            times the image pixels (30 to 40 s per residual update of 451,500
            samples, four correlations and 160 x 160 pixels on one core), so give
            it several ``processing_function_threads``; its results do not depend
            on their number. Its ``VISIBILITY_NORMALIZATION`` and
            ``UV_SAMPLING_NORMALIZATION`` hold the sum of the imaging weights, the
            anti-alias gridder's that sum times the kernel's stencil sums.

        Returns
        -------
        img_xds : xarray.Dataset
            Image dataset with the updated residual image (Stokes basis).
        return_df : pandas.DataFrame
            One-row timing frame for this cycle (``T_gcf``, ``T_degrid``,
            ``T_fft_degrid``, ``T_residual_vis``, ``T_grid``, ``T_fft_grid``,
            ``T_transform_pol`` and the fine-grained gridding timings). With the
            direct Fourier transform
            ``T_degrid`` and ``T_grid`` time the two transforms, ``T_fft_grid``
            the normalization of the image and ``T_fft_degrid`` the gridder's
            ``image_to_uv``, which transforms nothing.
        """
        if not input_checked:
            from astroviper.processing_functions.imaging.config_check import (
                CUBE_SINGLE_FIELD,
                check_residual_update,
            )

            check_residual_update(locals(), mode=CUBE_SINGLE_FIELD)

        import time

        import numpy as np
        import pandas as pd
        import toolviper.utils.logger as logger
        from toolviper.utils.memory_management import get_rss_gb

        from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
            transform_polarization_basis,
        )
        from astroviper.processing_functions.imaging.gridders.gridder_registry import (
            GRIDDERS,
        )
        from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
            make_gridding_kernel,
        )
        from astroviper.processing_functions.imaging.residual_update.calculate_residual_visibilities import (
            calculate_residual_visibilities,
        )
        from astroviper.processing_functions.imaging.residual_update.make_undeconvolved_image import (
            make_undeconvolved_image_single_field,
        )
        from astroviper.processing_functions.imaging.residual_update.make_visibility_model import (
            predict_model_visibilities_single_field,
        )

        if image_data_variables_keep is None:
            image_data_variables_keep = []
        complex_dtype = np.complex64 if single_precision_image else np.complex128
        ps_data_group_name = processing_set_data_group_name

        start = time.time()
        if "anti_alias" in GRIDDERS[gridder].gcf_terms:
            fft_padding = image_params["fft_padding"]
            gcf_xds = make_gridding_kernel(gridding_kernel_params, fft_padding)
        else:
            fft_padding = None
            gcf_xds = None
        T_gcf = time.time() - start

        # The degrid and residual visibility times stay zero on the first (dirty
        # image) cycle.
        T_fft_degrid = T_degrid = T_residual_vis = 0.0
        if model_exists:
            # Delete the SKY_RESIDUAL so the gridded residual image is rebuilt below.
            residual_data_group = img_xds.attrs["data_groups"][
                image_data_group_out_name
            ]
            img_xds.xr_img.delete_data_variables(variables=[residual_data_group["sky"]])

            # The model stays out of the dataset, in the Stokes basis, until the
            # dataset is back in that basis below.
            img_xds, model, T_fft_degrid, T_transform_pol, T_degrid = (
                predict_model_visibilities_single_field(
                    ps_xdt,
                    img_xds,
                    image_params,
                    gcf_xds,
                    ms_data_group_in_name=ps_data_group_name,
                    image_data_group_in_name=image_data_group_in_name,
                    instrument_polarization_basis=instrument_polarization_basis,
                    processing_function_threads=processing_function_threads,
                    fft_backend=fft_backend,
                    fft_padding=fft_padding,
                    complex_dtype=complex_dtype,
                    gridder=gridder,
                    kernels=kernels,
                )
            )

            start = time.time()
            calculate_residual_visibilities(
                ps_xdt,
                ms_data_group_out_residual="residual",
                ms_data_group_in_model="model",
                ms_data_group_in_observed=ps_data_group_name,
            )
            T_residual_vis = time.time() - start
            ps_data_group_name = "residual"
        else:
            # imaging_setup returns the dataset in the Stokes basis; the residual
            # is gridded in the correlation (instrument) basis.
            start = time.time()
            img_xds = transform_polarization_basis(
                img_xds,
                new_polarization_basis=instrument_polarization_basis,
                overwrite=True,
            )
            T_transform_pol = time.time() - start

        # Only the visibility grid: the setup has made the PSF.
        start = time.time()
        img_xds, make_undeconvolved_image_return_df = (
            make_undeconvolved_image_single_field(
                ps_xdt,
                img_xds,
                image_params,
                gcf_xds,
                False,
                ms_data_group_in_name=ps_data_group_name,
                image_data_group_out_name=image_data_group_out_name,
                processing_function_threads=processing_function_threads,
                complex_dtype=complex_dtype,
                gridder=gridder,
                kernels=kernels,
            )
        )
        T_grid = time.time() - start

        start = time.time()
        img_xds = GRIDDERS[gridder].uv_to_image(
            img_xds,
            image_params=image_params,
            image_data_group_in_name=image_data_group_out_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified={
                "sky": "SKY_RESIDUAL",
            },
            overwrite=True,
            image_data_variables_keep=image_data_variables_keep,
            processing_function_threads=processing_function_threads,
            fft_backend=fft_backend,
            complex_dtype=complex_dtype,
            gcf_xds=gcf_xds,
            kernels=kernels,
        )
        T_fft_grid = time.time() - start
        logger.debug("Memory usage after residual update " + str(get_rss_gb()) + " GB")

        start = time.time()
        img_xds = transform_polarization_basis(
            img_xds, new_polarization_basis="stokes", overwrite=True
        )
        if model_exists:
            img_xds[model.name] = model
        T_transform_pol += time.time() - start
        logger.debug(
            "Memory usage after transform polarization " + str(get_rss_gb()) + " GB"
        )

        return_df = pd.DataFrame(
            {
                "T_gcf": [T_gcf],
                "T_degrid": [T_degrid],
                "T_fft_degrid": [T_fft_degrid],
                "T_residual_vis": [T_residual_vis],
                "T_grid": [T_grid],
                "T_fft_grid": [T_fft_grid],
                "T_transform_pol": [T_transform_pol],
            }
        )
        # The fine-grained gridding timings (T_vis_mask, T_uv_sampling_grid, zero
        # as the setup makes that grid, and T_vis_grid).
        return_df = pd.concat([return_df, make_undeconvolved_image_return_df], axis=1)
        return img_xds, return_df

    @staticmethod
    def combine(img_xds):
        """:meth:`Imager.combine`: one task makes the whole cube."""
        return img_xds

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
        """:meth:`Imager.auto_mask` by :func:`~astroviper.processing_functions.image_analysis.make_auto_mask.make_auto_mask`."""
        from astroviper.processing_functions.image_analysis.make_auto_mask import (
            make_auto_mask,
        )

        return make_auto_mask(
            img_xds,
            auto_mask_params,
            primary_beam_limit=primary_beam_limit,
            planes_stopped=planes_stopped,
            threshold_reached=threshold_reached,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            image_data_group_out_modified=image_data_group_out_modified,
            fft_backend=fft_backend,
            input_checked=input_checked,
        )

    @staticmethod
    def residual_imaging_dict(img_xds, image_data_group_in_name, cycle_control_params):
        """:meth:`Imager.residual_imaging_dict` by :func:`~astroviper.processing_functions.imaging.utils.cycle_control.build_residual_imaging_dict`."""
        from astroviper.processing_functions.imaging.utils import (
            build_residual_imaging_dict,
        )

        return build_residual_imaging_dict(
            img_xds,
            image_data_group_in_name=image_data_group_in_name,
            cycle_control_params=cycle_control_params,
        )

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
        """:meth:`Imager.model_update` by :func:`~astroviper.processing_functions.imaging.model_update.model_update.model_update_cube_single_field`."""
        from astroviper.processing_functions.imaging.model_update.model_update import (
            model_update_cube_single_field,
        )

        return model_update_cube_single_field(
            img_xds,
            deconvolver,
            deconvolve_params,
            model_exists,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            kernels=kernels,
            input_checked=input_checked,
        )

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
        """:meth:`Imager.imaging_conclude`: the zero model and the restore."""
        if not model_exists:
            # No model update ran. Make what one without components would have
            # left, so that every channel of a node task holds the same
            # variables: a zero model, as continuum imaging writes, and, when a
            # model update could run, the mask it would have made.
            import xarray as xr

            from astroviper.processing_functions.image_analysis.make_mask import (
                make_mask,
            )
            from astroviper.utils.data_group_tools import (
                create_data_groups_in_and_out,
                modify_data_groups_xds,
            )

            if (
                cycle_control_params["max_iter"] > 0
                and cycle_control_params["max_cycles"] != 0
                and img_xds.attrs["data_groups"]["residual"].get("mask") is None
            ):
                make_mask(
                    img_xds,
                    primary_beam_limit=cycle_control_params.get(
                        "primary_beam_limit", 0.0
                    ),
                    image_data_group_in_name="residual",
                    image_data_group_out_name="residual",
                    combine_mask=False,
                    overwrite=False,
                )
            residual_group, model_group = create_data_groups_in_and_out(
                img_xds,
                data_group_in_name="residual",
                data_group_out_name="model",
                data_group_out_modified={"sky": "SKY_MODEL"},
                overwrite=True,
            )
            img_xds[model_group["sky"]] = xr.zeros_like(img_xds[residual_group["sky"]])
            modify_data_groups_xds(
                img_xds, "model", model_group, description="Created model."
            )

        restore_return_df = None
        if restore:
            from astroviper.processing_functions.imaging.imaging_conclude.restore import (
                restore_image,
            )

            img_xds, restore_return_df = restore_image(
                img_xds,
                image_data_group_in_residual_name="residual",
                image_data_group_in_model_name="model",
                image_data_group_out_restore_name="restored",
                processing_function_threads=processing_function_threads,
                # The model cube is dead weight after the restore unless it is
                # written to the output store; let the restore reuse its buffer
                # instead of allocating a fresh restored cube.
                consume_model="sky_model" not in image_data_variables_keep,
                restoration_output=restoration_output,
                restoring_beam=restoring_beam,
                input_checked=input_checked,
                primary_beam_limit=(
                    cycle_control_params.get("primary_beam_limit", 0.0) or 0.2
                ),
                fft_backend=fft_backend,
            )
        return img_xds, restore_return_df
