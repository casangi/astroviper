"""The interface of the cube imagers."""

from abc import abstractmethod

from astroviper.processing_functions.imaging.imager_base import Imager
from astroviper.utils.param_docs import shares_param_docs


class ImagerCube(Imager):
    """Base class of the cube imagers, not registered.

    :func:`~astroviper.processing_functions.imaging.imaging_cycle.imaging_cycle`
    calls their methods, and the node task of the PSF :meth:`imaging_setup`,
    on image datasets of frequency planes. Here the methods raise
    ``NotImplementedError``; every cube imager implements them with the
    signatures and return structures declared here.
    """

    imaging_kind = "cube"
    uses_refinement_fraction = True
    images_channels = True

    @staticmethod
    @abstractmethod
    def imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        imaging_weights_params,
        cycle_control_params,
        processing_set_data_group_name="corrected",
        single_precision_image=True,
        processing_function_threads=1,
        fft_backend="scipy",
        image_data_variables_keep=None,
        image_data_group_out_name="residual",
        psf_fitting_method="astroviper",
        gridding_kernel_params=None,
        primary_beam_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
        beam_models=None,
        beam_params=None,
    ):
        """Make the once-per-chunk products before the imaging cycles.

        Parameters
        ----------
        ps_xdt, img_xds, image_params, imaging_weights_params, processing_set_data_group_name, single_precision_image, processing_function_threads, fft_backend, image_data_variables_keep, image_data_group_out_name, psf_fitting_method, gridding_kernel_params, primary_beam_params, input_checked, gridder, beam_models, beam_params
            As for
            :func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_setup.imaging_setup_single_field`.
            ``img_xds`` is changed in place: the setup's products are added.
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
        timing_df : pandas.DataFrame
            One-row timing frame of the setup; its last column
            ``T_subtraction_psf`` when the PSF of twice the image size is made, or
            ``T_region_psf`` with the PSFs of the regions of a mosaic.
        setup_products : dict
            What the cycles take from the setup beside ``img_xds``.
            ``"deconvolve_params"`` holds entries for the deconvolution parameters
            of every model update: ``{"subtraction_psf_cube": ...}`` when that PSF is
            made, ``{"region_psf_xds": ...}`` for a mosaic with regions, else it is
            empty. With ``beam_models`` also the products of
            :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_wide_field_products`,
            ``"antenna_responses"``, ``"normalization_xds"`` and, for a gridder with
            ``applies_beam``, ``"gcf_xds"``.
        """

    @staticmethod
    @abstractmethod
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
        fft_backend="scipy",
        image_data_variables_keep=None,
        image_data_group_in_name="model",
        image_data_group_out_name="residual",
        gridding_kernel_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
        setup_products=None,
        visibility_prediction_params=None,
    ):
        """Run one residual update.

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
        for the convention); everything else is unchanged. ``gridder="w_projection"``
        makes the same visibilities and image with FFTs, to the error of the
        gridding kernel.

        Parameters
        ----------
        ps_xdt : xarray.DataTree
            Visibility data for this chunk. On every non-first cycle it gets the
            residual visibilities, in the data group ``cycle_residual``. The model
            visibilities are not kept.
        img_xds : xarray.Dataset
            Image dataset holding the sky model (input) and residual image (output).
            Changed in place: the residual image is updated (Stokes basis);
            the model is left as it is.
        image_params : dict
            Image geometry and output coordinates: ``image_size`` (pixels), ``cell_size``
            and ``phase_direction`` (rad), ``frequency_coords``, the centres of the image
            channels (Hz), ``time_coords``, ``polarization_coords`` and the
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
            ``direction_reference``, the frame of ``phase_direction`` and of the image, is
            ``"fk5"`` (default) or ``"icrs"``. With ``beam_models`` the applications
            ``image_cube_single_field`` and ``image_continuum_single_field`` take that of the
            phase centre of the data by default, and their node tasks need it.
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
            update runs in single precision. If ``False`` they are double precision.
            The visibilities that a gridder predicts always have double precision.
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
            ``"sky_model"``, ``"point_spread_function"``, ``"primary_beam"``, ``"mask"``).
            The distributed cube writer does not publish UV grids; standalone
            processing functions may retain their working grids in memory. If the sky
            model can have a list of point sources (``max_point_sources``), the
            distributed applications add ``"point_source_flux"`` and
            ``"point_source_ra_dec"``: the pixels of the model do not hold them.
        image_data_group_in_name : str, optional
            Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
            ``"mask"``) roles name the input data variables.  Datasets without
            data groups fall back to the conventional ``"SKY"`` variable.
        image_data_group_out_name : str, optional
            Image data group that the residual image is written into.  Default
            ``"residual"``.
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
            at 1.05) is refused. ``"w_projection"`` divides by the corrections of
            three axes and refuses narrower kernels, e.g. a support of 13 at 1.05.
            The kernel of the
            former ``gridder="prolate_spheroidal"`` is ``"prolate_spheroidal_casa"``,
            not ``"prolate_spheroidal"``. The gridder ``"direct_fourier_transform"``
            uses no kernel: ``gridding_kernel_params`` must then be ``None``.
            For ``"aw_projection"`` and ``"a_projection"`` this is the kernel of the point
            spread function only. They have other keys for the images of the sky.
            ``mueller_selection`` is the beam that they give to the data: ``None``
            (default) for one round beam for all antennas and correlations, or a list of
            elements of the Mueller matrix, 0 to 15, for the Jones matrices of the beam
            models. The round beam is the right choice for most images: the weight matrix
            and the prediction of the sky model have the Jones matrices in any case, so
            the sky is the same. With Jones matrices in the gridder an image of the VLASS
            takes 5 to 7 times as long, and their table needs up to 0.07 GB for each
            channel and pair of beam models. Where the image reaches the end of beams that
            turn on the sky, they need a ``min_psf_fraction`` of 0.33 or more (the default
            with beam models is 0.5). Dishes of two sizes need them if a
            ``primary_beam_limit`` below 0.05 lets in sources near the first null of the
            large dishes: with the round beam the cycles stop there, with a few 1e-3 of the
            brightest source left. All 16 elements always work. A part of them needs
            circular receptors, the elements 0, 5, 10 and 15 (0 and 15 for two
            correlations), and with an element ``(ab, cd)`` also ``(ba, dc)``.
            ``n_w_layers``, for ``"aw_projection"`` only, is the number of w layers. It
            changes the time and the memory, not the result, and ``None`` (default)
            chooses it from the data.
        kernels : str, dict or None, optional
            Implementations of the compute kernels: the DFT prediction (``dft``),
            the DFT imaging (``dft_image``), the Hogbom and Asp model updates
            (``hogbom``, ``asp``), the uv <-> lm FFTs, and in the model update of
            a mosaic the subtraction of many components by FFTs (``fft``), the
            gridder (``grid``), the gridder with the beams of the antennas (``aw``), the
            gridders with w layers as a whole (``aw_image``, ``w_image``), the
            imaging-weight gridder (``weights``) and the visibilities
            of point sources with the beam of each antenna (``vis``). It does not
            choose the gridding convolution kernel (the table that ``grid``
            convolves with). ``None`` (default) calls the reference kernels, as
            without this parameter. A string selects implementations: an optional
            leading ``<impl>`` for every kernel that has it, then ``<kernel>=<impl>``
            tokens, such as ``"fast"`` or ``"fast,hogbom=gpu"``; kernels not named
            stay ``"ref"``. ``fast`` and ``gpu`` give the reference's results
            bit for bit except ``dft=fast``, ``dft=gpu``, ``fft=gpu``, ``aw=fast``,
            ``aw_image=gpu``, ``w_image=gpu``,
            ``dft_image=fast``, ``dft_image=gpu``, ``vis=fast`` and ``vis=gpu``,
            which agree to rounding, and ``grid=fast`` and ``grid=gpu``, which give
            ``grid=ref1``'s bits on the calls they take; a call they decline (a
            float32 ``weight`` or a strided ``vis_data``, for example: see
            :mod:`astroviper._kernels.fast.grid`) runs the reference as given, on
            ``processing_function_threads`` threads. ``vis=gpu`` calculates in single
            precision only: where double precision is needed, as in the simulator, it
            runs ``vis=fast``.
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
            ``"anti_alias"`` (the default) only while ``|w| (1 - n)``, the phase
            error in turns, is small over the image (``w`` in wavelengths,
            ``n = sqrt(1 - l**2 - m**2)``), ``"w_projection"`` otherwise, and
            ``"direct_fourier_transform"`` as the exact reference for small images.
            ``"anti_alias"`` is convolutional gridding with the anti-aliasing kernel
            of ``gridding_kernel_params`` (by default the ``least_misfit`` kernel of
            support 9, oversampling 300 and linear lookup), without a w term.
            ``"w_projection"`` convolves with that kernel along ``w`` too, onto
            layers of constant ``w``, and agrees with ``"direct_fourier_transform"``
            to the error of the kernel: about 1e-5 of a source with the default
            kernel, 5e-7 with an ``exponential_semicircle`` of support 13 and
            oversampling 10000 (both at ``fft_padding`` 1.2), but 1e-2 with CASA's
            kernel, also at the phase centre. Every sample is gridded onto as many
            layers as the support of the kernel. There is one FFT of the padded image
            for each layer, image plane and measurement set, so a continuum image of
            16 spectral windows takes 16 times the FFTs of one. The layers are about
            ``max(fft_padding, 1.2) (w_max - w_min) max(1 - n)`` plus the support of
            the kernel. ``"direct_fourier_transform"`` replaces the gridding and the FFTs
            by the exact direct Fourier transform over the unpadded image: with the
            phase ``2 pi (u l + v m + w (n - 1))``, the model visibilities are
            ``sum M exp(+i phase) / n`` over the model pixels and the image is
            ``n sum W V exp(-i phase) / sum W`` over the samples, so that a source of
            flux density ``S`` has the value ``n S``. It uses no kernel and no
            ``fft_padding``. Its cost is proportional to the samples times the image
            pixels (30 to 40 s per residual update of 451,500 samples, four
            correlations and 160 x 160 pixels on one core), so give it several
            ``processing_function_threads``; its results do not depend on their
            number. Its ``VISIBILITY_NORMALIZATION`` and ``UV_SAMPLING_NORMALIZATION``
            hold the sum of the imaging weights, those of the other gridders that sum
            times the kernel's stencil sums.
            Two more gridders need ``beam_models``. ``"aw_projection"`` gives each
            visibility the beam of its two antennas while it grids it, with the ``w``
            term, and ``"a_projection"`` does it without the ``w`` term, for short
            baselines. They image the data of many pointings together: the beam is the
            weight of a pointing in the image, and the weight matrix takes it out again.
            With their default, a round beam, the image ends at the first minimum of the
            beams. A strong source beyond it cannot be cleaned, and its pattern stays in
            the image: give it in ``sky_components``, or image a single field with
            ``"w_projection"`` and a low ``primary_beam_limit``. Their normalization is
            the sum of the imaging weights.
        setup_products : dict or None, optional
            The products of :meth:`imaging_setup`. With its ``antenna_responses`` and
            ``normalization_xds`` (``beam_models``) the model visibilities are those
            through the beams of the antennas
            (:func:`~astroviper.processing_functions.imaging.residual_update.predict_sky_model.predict_sky_model_visibilities`,
            which adds the products of its degridder: changed in place), and the
            residual image gets flat noise and is free of the mixture of the Stokes
            parameters
            (:func:`~astroviper.processing_functions.imaging.normalization.weight_matrix.apply_flat_noise_matrix`).
            Q and U of the residual and of the model refer to the axis ``m`` of the image.
            A gridder with ``applies_beam`` needs its ``gcf_xds``, too, and the products
            must be those of the same gridder. After a sky model was predicted there is
            also ``model_pixels``, its pixels with flux as
            :func:`~astroviper.processing_functions.imaging.residual_update.sky_model_pixels.find_model_pixels`
            returns them.
        visibility_prediction_params : dict or None, optional
            How the visibilities of the sky model are predicted with ``beam_models``;
            ``None`` without them. ``None`` or a dict with some of these keys:

            - ``predict``: ``"dft"``, the exact sum over all pixels of the sky model that
              are not zero, or ``"gridded"``, this sum over the ``n_dft_pixels`` pixels
              with the largest absolute value in any Stokes parameter or channel, and a
              degridder for the others. The degridder is that of
              ``gridder="aw_projection"`` with the Jones matrices of the beam models, for
              every ``gridder``. ``None`` (default): ``"gridded"`` where there can be a
              table of the beams, else ``"dft"``. There is none for a beam model that
              depends on the elevation, for a ``mueller_selection`` without all 16
              elements for linear receptors, or with an element ``(ab, cd)`` but not
              ``(ba, dc)``, and if the tables at one frequency need more than 2 GiB: for
              many beam models, or for a beam that ends with an edge, as beam polynomials
              do, with a small tolerance.
            - ``n_dft_pixels``: with fewer pixels the degridder is not used. ``None``
              (default): 1000000, or fewer if these pixels times the visibilities of a
              channel of the data are more than 3.1e11. For one channel of the VLASS
              (303000 visibilities, an image of 7200 x 7200 pixels, 4 threads) the sum with
              its fast kernel takes about as long for 1000000 pixels as the degridder. With
              the reference kernel this is so for 60000 pixels, and in a smaller image for
              fewer, too. 0: no sum. The attribute ``measurement_equation`` of the image
              has the number.
            - ``convolution_function_tolerance`` (default 1e-4, 3e-5 to 1e-2): the error
              of the degridder, rms, in units of the visibilities of its pixels. It sets
              the steps, the support and the radius of the tables of the beams, and their
              number: with the default nearly each channel of the data has its own.

            One table for one beam model takes 0.44 GiB at a tolerance of 1e-4 and 0.02
            GiB at 1e-3 for the VLASS. Each prediction makes them again, for one channel
            of the image after the other, and has at most 2 GiB of them in the memory at a
            time, unless one alone has more.

            Of the ``data_effects`` the degridder has the aberration only. The pixels that go
            through it do not get the mean over a channel or its smoothing, nor the mean over an
            integration. A larger ``n_dft_pixels`` keeps these effects. In a continuum image with
            these effects the sum gets the pixels for which the degridder would make the largest
            error, and far from the phase centres these can be faint.

            The degridder takes the mean of the pointings and of the parallactic angles of
            two antennas. If they differ, its error is larger than the tolerance: for the
            VLASS 7e-4 (2e-3 in RL and LR) with 20 arcsec between the pointings (rms), and
            more for antennas with different beams. Each prediction measures the error
            with a part of the data. There is a warning if it is more than 10 times the
            tolerance in units of the visibilities of all pixels. The record of the
            deconvolution has the error in units of the visibilities of the faint pixels
            as ``gridded_prediction_error`` (NaN: not measured), and as
            ``gridded_model_flux`` the flux that went through the degridder.

        Returns
        -------
        return_df : pandas.DataFrame
            One-row timing frame for this cycle (``T_gcf``, ``T_degrid``,
            ``T_fft_degrid``, ``T_residual_vis``, ``T_grid``, ``T_fft_grid``,
            ``T_transform_pol`` and the fine-grained gridding timings). With a
            gridder that makes the images itself (all but ``"anti_alias"``)
            ``T_degrid`` and ``T_grid`` time the two transforms, ``T_fft_grid``
            the normalization of the image and ``T_fft_degrid`` the gridder's
            ``image_to_uv``, which transforms nothing.
        """

    @staticmethod
    @abstractmethod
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
        planes_without_model=None,
        input_checked: bool = False,
    ):
        """Update the automatic clean mask from the residual.

        Parameters
        ----------
        img_xds, auto_mask_params, primary_beam_limit, planes_stopped, threshold_reached, processing_function_threads, image_data_group_in_name, image_data_group_out_name, image_data_group_out_modified, fft_backend, planes_without_model, input_checked
            As for
            :func:`~astroviper.processing_functions.image_analysis.make_auto_mask.make_auto_mask`.

        Returns
        -------
        numpy.ndarray
            ``(time, frequency, polarization)`` bool ``planes_stopped``,
            updated.
        """

    @staticmethod
    @abstractmethod
    def residual_imaging_dict(
        img_xds,
        image_data_group_in_name,
        cycle_control_params,
        processing_function_threads=1,
    ):
        """Record the statistics of the residual for the stop test of cycle control.

        Parameters
        ----------
        img_xds, image_data_group_in_name, cycle_control_params, processing_function_threads
            As for
            :func:`~astroviper.processing_functions.imaging.utils.cycle_control.build_residual_imaging_dict`.

        Returns
        -------
        dict
            The per-plane statistics of the residual.
        """

    @staticmethod
    @abstractmethod
    def model_update(
        img_xds,
        deconvolver,
        deconvolve_params,
        processing_function_threads=1,
        image_data_group_in_name="residual",
        image_data_group_out_name="model",
        *,
        n_planes_at_once: int | None = None,
        kernels: str | dict | None = None,
        input_checked: bool = False,
    ):
        """Update the model from the residual.

        Parameters
        ----------
        img_xds, deconvolver, deconvolve_params, processing_function_threads, image_data_group_in_name, image_data_group_out_name, n_planes_at_once, input_checked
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

    @staticmethod
    @abstractmethod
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
        With ``beam_models`` Q and U of all images of the sky, which refer to the axis
        ``m`` of the image during the cycles, are turned to north at each pixel
        (:func:`~astroviper.processing_functions.imaging.imaging_conclude.polarization_to_north.turn_polarization_to_north`).

        Parameters
        ----------
        img_xds : xarray.Dataset
            The image dataset after the last residual update. Changed in place:
            the conclusion's products are added.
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
        timing_df : pandas.DataFrame or None
            One-row timing frame of the restore and of the turn to north; ``None``
            without both.
        """
