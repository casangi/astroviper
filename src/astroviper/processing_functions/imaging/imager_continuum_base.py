"""The base class of the continuum imagers."""

from abc import abstractmethod

from astroviper.processing_functions.imaging.imager_base import Imager
from astroviper.processing_functions.imaging.model_update.continuum_clean_mask import (
    make_auto_mask_continuum,
)
from astroviper.processing_functions.imaging.model_update.continuum_model import (
    accumulate_continuum_model,
    install_continuum_model,
)
from astroviper.processing_functions.imaging.model_update.continuum_residual_statistics import (
    build_continuum_residual_imaging_dict,
)
from astroviper.utils.param_docs import shares_param_docs


class ImagerContinuum(Imager):
    """Base class of the continuum imagers, not registered.

    The continuum driver, its node tasks and their processing functions call
    their methods (each method names its caller). Every continuum imager has
    all methods with the signatures and return structures declared here. This
    class implements
    :meth:`auto_mask`, :meth:`residual_imaging_dict`, :meth:`model_update`,
    :meth:`accumulate_model` and :meth:`install_model` for all of them; the
    others raise ``NotImplementedError`` here and each subclass implements
    them.

    Attributes
    ----------
    map_task_model : str or None
        The model that the map tasks of a later imaging cycle predict from, by
        its name in their parameters: ``"model_uv_xds"``, the Fourier-domain
        model that the append node prepares; ``"model_xds"``, the image
        model; ``"sky_xds"``, the pixels of the model that are not 0, without
        the primary beam, which :meth:`model_update` returns.
    static_variables : tuple of str
        The variables of the map tasks that the reducer
        :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.combine_continuum_chunks`
        takes from the first input holding each and requires to agree in the
        others, unless its parameters give ``static_variables``.
    model_state_variables : tuple of str
        The variables of the model state, which :meth:`accumulate_model`
        copies from a model-update image.
    approximate_hessian : bool or None
        Whether the model update uses an approximate Hessian, so that the
        model-update node checks the refreshed residual for divergence
        (except with Asp).
    caches : tuple of (str, str)
        The caches of the imager besides the imaging weights: the name of each
        in :data:`~astroviper.utils.io.continuum_cache.CONTINUUM_CACHES` and the
        memory-mode parameter that places it
        (:func:`~astroviper.utils.io.continuum_cache.kept_caches`).
    """

    imaging_kind = "continuum"
    uses_beam_models = False
    map_task_model = None
    static_variables = ()
    model_state_variables = ()
    approximate_hessian = None
    caches = ()

    @staticmethod
    @abstractmethod
    @shares_param_docs
    def imaging_setup(
        ps_xdt,
        img_xds,
        image_params,
        imaging_weights_params,
        processing_set_data_group_name="corrected",
        single_precision_image=True,
        processing_function_threads=1,
        fft_backend="scipy",
        image_data_variables_keep=None,
        image_data_group_out_name="residual",
        make_primary_beam_taylor=True,
        gridding_kernel_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
        beam_models=None,
        beam_params=None,
        taylor_setup_sums_xds=None,
        psf_region_size=None,
        restoring_beam=None,
    ):
        """Prepare the static products of one continuum partition.

        :func:`~astroviper.processing_functions.imaging.residual_update_continuum_single_field.residual_update_continuum_single_field`
        calls it in the first imaging cycle. It attaches the continuum metadata, reads the imaging weights or calculates them
        per channel when a measurement set has none
        (:func:`~astroviper.processing_functions.imaging.imaging_setup.imaging_setup.prepare_continuum_setup`),
        then makes the imager's PSFs and primary beam: MFS
        ``2*n_taylor_terms-1`` Taylor sampling planes and the beam at the
        reference frequency, MVC frequency planes for the map task's FFT and
        Taylor conversion and the channel beams. Residual calculation and
        global beam fitting follow in later stages.

        For an imager with :attr:`uses_beam_models`
        :func:`~astroviper.processing_functions.imaging.residual_update_continuum_wide_field.continuum_wide_field_setup`
        calls it once for each image channel, before the first imaging cycle.

        Parameters
        ----------
        ps_xdt : xarray.DataTree or mapping
            Processing-set partition containing the visibility data and previously
            prepared imaging weights.
        img_xds : xarray.Dataset
            Empty continuum image dataset. Changed in place: the
            partition-local static imaging products are added (MFS Taylor or
            MVC frequency UV-sampling products, the primary beam, and continuum
            metadata).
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
            Continuum imaging also requires
            ``n_taylor_terms`` (CASA ``nterms``) and ``reference_frequency`` in Hz.
            ``spectral_reference``
            sets the spectral frame (default ``"lsrk"``). ``taylor_variable`` is the
            variable ``x`` of the Taylor terms: ``"frequency"`` (default), ``nu /
            reference_frequency - 1``, or, only for the imager with beam models of the
            antennas, ``"log_frequency"``, ``ln(nu / reference_frequency)``. That imager
            refuses the keys that follow, of a round beam. ``primary_beam_model``
            selects ``airy`` (default) or ``casa_airy``; ``list_dish_diameters`` and
            ``list_blockage_diameters`` are arrays in metres,
            ``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz, and
            ``primary_beam_ipower`` is the exponent applied to the voltage pattern
            (default 2, the power beam). A diameter that is left out is that of the
            antennas of the data
            (:func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`).
        imaging_weights_params : dict
            Weighting configuration: ``weighting`` is ``"natural"``, ``"uniform"``,
            ``"briggs"`` or ``"briggs_abs"``. Both Briggs variants require an
            explicit finite real ``robust`` in ``[-2, 2]``; no default is inferred.
            ``weighting_scope`` is ``"local"`` (default) for a density per
            frequency channel or ``"global"`` for one density across all selected
            channels in distributed continuum imaging. Natural weighting is
            independent of this scope.
        processing_set_data_group_name : str, optional
            Measurement-set data group to image (e.g. ``"base"`` or ``"corrected"``).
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
        image_data_group_out_name : str, optional
            Name of the continuum image data group. Defaults to ``"residual"``.
        make_primary_beam_taylor : bool, optional
            Collect the first-cycle inputs needed for primary-beam Taylor products.
            Distributed MFS and MVC form additive Taylor-fit inputs in map tasks,
            fit the globally reduced beam in the first append node, and keep the
            fitted diagnostic outside the iterative image and static cache.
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

        beam_models : list of dict or xarray.Dataset, optional
            Beams of the antennas
            (:mod:`~astroviper.processing_functions.antenna_beams.beam_models`): analytic
            dicts, and beam polynomials and aperture (Zernike) models as open datasets. As in
            a cube, each antenna has its own beam with its own pointing and parallactic angle,
            every pixel of the sky model is a point source, and its visibilities are the exact
            sum, here with the beams and the flux of each channel of the data. If there are many
            pixels, a degridder predicts the faint ones (``visibility_prediction_params``).
            ``PRIMARY_BEAM`` is the effective primary beam of the whole band, one for all
            Stokes planes and Taylor terms
            (:mod:`~astroviper.processing_functions.imaging.normalization.taylor_normalization`).
            In a mosaic it is that of all pointings, and each time of the data has its own phase
            centre
            (:class:`~astroviper.processing_functions.imaging.imager_continuum_mvc_mosaic.ImagerContinuumMvcMosaic`).
            ``None`` (default) for an imager without beam models, which refuses them.
        beam_params : dict, optional
            Evaluation of ``beam_models``: ``mueller_selection``, the row-major indices
            of the elements of the 4x4 Mueller matrix of a baseline to apply, the others
            being zero (default all 16; it needs 0, 5, 10 and 15, or 0 and 15 for an
            image from two correlations); ``frequency_interpolation``, how an aperture
            model is taken between its frequencies: ``"linear"`` (default) or
            ``"nearest"``; and ``beyond_valid_radius``, the beam of an aperture model
            beyond its valid radius: ``"extrapolate"`` (default), the far field of the
            fitted aperture field, with sidelobes at the right places, but not measured
            there (the attribute ``measurement_equation`` of the image tells how far it
            was used), or ``"zero"``, the default of ``simulate_processing_set``. Analytic
            models and beam polynomials always end at their own radius.
            Where a beam model ends inside the image above about 2 per cent of its power,
            the spectrum of a source is not reliable.
        taylor_setup_sums_xds : xarray.Dataset, optional
            For an imager with beam models: the sums of the setup over other image channels
            of the same task, as the setup returns them
            (:mod:`~astroviper.processing_functions.imaging.imaging_setup.taylor_setup_sums`).
            Changed in place: the image channel of the call is added. ``None`` (default):
            new sums are made.
        psf_region_size : float or None, optional
            For an imager with beam models: the largest side of the regions of the image
            that have point spread functions of their own, in rad. The point spread
            function of the image then has only order 0 without a ``restoring_beam``.
            ``None`` (default) for no regions.
        restoring_beam : list of float or None, optional
            For an imager with beam models: the ``restoring_beam`` of the images, of which
            the setup reads only whether there is one. Then it also makes all
            ``2 n_taylor_terms - 1`` orders of the point spread function for an image with
            regions (``psf_region_size``), as the restoration needs them. ``None``
            (default): the clean beam is the fit to the PSF.

        Returns
        -------
        timing_df : pandas.DataFrame
            One-row timing dataframe summarizing the setup stage.
        setup_products : dict
            What the later stages take from the setup beside ``img_xds``. It is
            empty without ``beam_models``; else ``"antenna_responses"`` from
            :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_antenna_responses`,
            ``"taylor_setup_sums_xds"`` and ``"region_weights"`` from
            :func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions.make_region_weights`,
            ``None`` without regions; for a gridder with a beam also ``"gcf_xds"``, its tables,
            from
            :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_gridder_tables`.
            They have the size of the uv grid that all data of the image channel need
            (:func:`~astroviper.processing_functions.imaging.gridders.aw_projection.aw_projection_image.keep_uv_grid`),
            so that a residual update can take these data in parts.
        """

    @staticmethod
    @abstractmethod
    @shares_param_docs
    def residual_update(
        ps_xdt,
        img_xds,
        model_uv_xds,
        image_params,
        is_first_cycle,
        model_xds=None,
        primary_beam_xds=None,
        processing_set_data_group_name="corrected",
        instrument_polarization_basis="linear",
        single_precision_image=True,
        processing_function_threads=1,
        fft_backend="scipy",
        image_data_variables_keep=None,
        visibility_memory_mode="recompute",
        observed_visibility_grid_xds=None,
        image_data_group_in_name="model",
        image_data_group_out_name="residual",
        gridding_kernel_params=None,
        *,
        kernels: str | dict | None = None,
        input_checked: bool = False,
        gridder="anti_alias",
        sky_xds=None,
        setup_products=None,
        visibility_prediction_params=None,
    ):
        """Grid residual products for one continuum visibility partition.

        Use prepared imaging weights. The first cycle grids observed data; later
        cycles predict the model and grid residuals, or model contributions for
        subtraction from cached observed grids. MFS produces Taylor UV planes;
        MVC produces frequency-resolved UV planes. FFT and normalization occur
        in the calling workflow.

        With ``gridder="direct_fourier_transform"`` (with
        ``visibility_memory_mode="recompute"`` only) the model visibilities are
        predicted from the correlation-basis model images that ``model_uv_xds``
        then holds, the Taylor terms with MFS and the channels with MVC, and the
        residual images are made, by the exact direct Fourier transforms over the
        unpadded image
        (:mod:`~astroviper.processing_functions.imaging.gridders.direct_fourier_transform.direct_fourier_transform`):
        the products are the unnormalised images, which the calling workflow
        normalises instead of transforming them. ``gridder="w_projection"`` makes
        the same products with FFTs, to the error of the gridding kernel.

        :func:`~astroviper.processing_functions.imaging.residual_update_continuum_single_field.residual_update_continuum_single_field`
        calls it in every imaging cycle. The shared steps are
        :func:`~astroviper.processing_functions.imaging.residual_update.residual_update.continuum_gridding_inputs`
        and
        :func:`~astroviper.processing_functions.imaging.residual_update.residual_update.continuum_residual_update_timing`.

        Parameters
        ----------
        model_xds : xarray.Dataset, optional
            Accumulated image-domain Taylor model used for MVC prediction.
        primary_beam_xds : xarray.Dataset, optional
            Cached primary beam for this MVC partition.
        observed_visibility_grid_xds : xarray.Dataset, optional
            Task-local cached observed visibility grid used by later residual-update
            cycles. The distributed application supplies this only for in-memory MVC
            caching; other modes and first cycles leave it unset.
        ps_xdt : xarray.DataTree or mapping
            Processing-set partition containing the observed (or residual)
            visibilities together with previously prepared imaging weights.
        img_xds : xarray.Dataset
            Continuum image dataset containing the partition-local static products.
            Changed in place: the partition-local residual Taylor products are
            added.
        model_uv_xds : xarray.Dataset
            Globally prepared Fourier-domain Taylor model (with a gridder that
            predicts from images, the Taylor model images in the correlation
            basis). This is only used after the first imaging cycle.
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
            Continuum imaging also requires
            ``n_taylor_terms`` (CASA ``nterms``) and ``reference_frequency`` in Hz.
            ``spectral_reference``
            sets the spectral frame (default ``"lsrk"``). ``taylor_variable`` is the
            variable ``x`` of the Taylor terms: ``"frequency"`` (default), ``nu /
            reference_frequency - 1``, or, only for the imager with beam models of the
            antennas, ``"log_frequency"``, ``ln(nu / reference_frequency)``. That imager
            refuses the keys that follow, of a round beam. ``primary_beam_model``
            selects ``airy`` (default) or ``casa_airy``; ``list_dish_diameters`` and
            ``list_blockage_diameters`` are arrays in metres,
            ``primary_beam_max_radius_1ghz`` is a radius in radians at 1 GHz, and
            ``primary_beam_ipower`` is the exponent applied to the voltage pattern
            (default 2, the power beam). A diameter that is left out is that of the
            antennas of the data
            (:func:`~astroviper.processing_functions.antenna_beams.beam_models.airy_disk_diameters`).
        is_first_cycle : bool
            True for the first imaging cycle, in which no model prediction is required.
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
        visibility_memory_mode : {"in_memory", "in_place", "recompute"}, optional
            Continuum residual-update storage policy for observed visibility grids.
            ``"in_memory"`` retains the first-cycle grid in driver memory, while
            ``"in_place"`` stores it temporarily in the image Zarr store. Later
            cycles grid only the predicted-model contribution and subtract it from
            the cached observed grid. ``"recompute"`` instead reloads the original
            observed visibilities and grids their visibility-domain residual every
            cycle. MFS caches the globally reduced Taylor UV grid; MVC caches each
            map task's exclusively owned frequency-resolved UV planes.
        image_data_group_in_name : str, optional
            Key in the image's ``data_groups`` whose ``"sky"`` (and, optionally,
            ``"mask"``) roles name the input data variables.  Datasets without
            data groups fall back to the conventional ``"SKY"`` variable.
        image_data_group_out_name : str, optional
            Image data group receiving the residual Taylor products.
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

        sky_xds : xarray.Dataset, optional
            For an imager with beam models: the sky model, as its model update returns it.
            It is a list of the pixels with a component: ``SKY`` ``(pixel, taylor_term,
            polarization)`` has the Taylor terms of the sky without the primary beam, in
            Jy, with Q and U relative to the axis ``m`` of the image, and ``L_INDEX`` and
            ``M_INDEX`` ``(pixel)`` have the numbers of the pixel. ``None``: there is no
            model yet. The other imagers have their model in an image.
        setup_products : dict, optional
            For an imager with beam models: what stays the same in all imaging cycles.
            ``"antenna_responses"``, which only the residual update reads, has the beams of
            the antennas for the data of the call. It is in the second return value of the
            setup of the same data, or, for a part of their channels, from
            :func:`~astroviper.processing_functions.imaging.imaging_setup.wide_field_products.make_antenna_responses`.
            ``"gcf_xds"``, also for the residual update, has the tables of a gridder with a beam. It is
            in the second return value of the setup of all data of the image channel. A part of these
            data needs the same tables, and its Measurement Sets need
            :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_tangent_plane_geometry`.
            In a mosaic they need, before it,
            :func:`~astroviper.processing_functions.imaging.imaging_setup.tangent_plane_geometry.add_mosaic_data_group`
            for the integrations that ``LARGEST_POINTING_DISTANCE`` of the tables tells
            (:func:`~astroviper.processing_functions.imaging.config_check.mosaic.find_times_that_reach_image`).
            ``"taylor_normalization_xds"`` is for the whole band. It is from
            :func:`~astroviper.processing_functions.imaging.normalization.taylor_normalization.make_taylor_normalization`,
            which makes it of the sums of all setups.
            ``"regions_xds"`` and ``"read_region"``, which only the model update reads, are for an
            image with regions (``psf_region_size``): the regions, from
            :func:`~astroviper.processing_functions.imaging.imaging_setup.make_region_point_spread_functions.make_regions`,
            and a function ``read_region(region)`` that returns what
            :func:`~astroviper.processing_functions.imaging.imaging_setup.taylor_region_functions.make_taylor_region_functions`
            makes for a region. The model update asks for one region after the other, for some of
            them more than once. Without these two entries the whole image has the point spread
            functions of its centre.
        visibility_prediction_params : dict, optional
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

            In a continuum image each channel of the data has the flux densities that the
            Taylor terms give there. The pixels with the exact sum are those with the largest
            value of the sky model times ``PRIMARY_BEAM`` in the band, and the same ones for all
            channels. There are tables at some frequencies only, and a channel between two of
            them takes both, with the weights of a linear interpolation. The tables are as near
            to each other as the ``convolution_function_tolerance`` needs, for the VLA in the
            band S about 50 MHz. The two of a channel have at most 2 GiB together. If this is
            not possible at the frequency of one image channel, all pixels have the exact sum in
            the whole run, and there is one warning before it.

        Returns
        -------
        return_df : pandas.DataFrame
            Timing summary for the residual-update stage.
        """

    @staticmethod
    @abstractmethod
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
        imager_params,
        gridding_kernel_params,
        gridder,
        *,
        kernels: str | dict | None = None,
        taylor_sums_xds=None,
        setup_products=None,
    ):
        """Prepare the products of a continuum map task for their reduction.

        :func:`~astroviper.processing_functions.imaging.residual_update_continuum_single_field.residual_update_continuum_single_field`
        calls it after the residual update.

        Parameters
        ----------
        img_xds, image_params, primary_beam_xds, single_precision_image, processing_function_threads, fft_backend, visibility_memory_mode, is_first_cycle, primary_beam_limit, imager_params, gridding_kernel_params, gridder
            As for
            :func:`~astroviper.processing_functions.imaging.residual_update_continuum_single_field.residual_update_continuum_single_field`.
            ``img_xds`` is changed in place: the products the reduction
            combines are added.
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
        taylor_sums_xds : xarray.Dataset, optional
            As for
            :func:`~astroviper.processing_functions.imaging.residual_update_continuum_wide_field.residual_update_continuum_wide_field`:
            the products that the reduction combines.
        setup_products : dict, optional
            As for :meth:`residual_update`.

        Returns
        -------
        T_local_ifft : float
            Seconds of the preparation; ``0.0`` without one.
        """

    @staticmethod
    @abstractmethod
    def additive_variables(gridder, is_first_cycle, restore, imager_params):
        """Name the variables of the continuum map tasks that their reduction sums.

        :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.image_continuum_single_field`
        calls it in each imaging cycle; its reducer
        :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.combine_continuum_chunks`
        sums these variables of the map tasks over the frequency partitions.

        Parameters
        ----------
        gridder, restore
            As for
            :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field.image_continuum_single_field`.
        is_first_cycle : bool
            Whether the map tasks are those of the first imaging cycle. For an imager with
            :attr:`uses_beam_models`: whether they are those of the setup, which has a graph
            of its own. The residual update of every imaging cycle then has ``False``.
        imager_params : dict or None
            The options of :attr:`own_params`.

        Returns
        -------
        tuple of str
            The names of the variables to sum.
        """

    @staticmethod
    @abstractmethod
    def combine(img_xds, config, static_xds, *, initialize_static_products):
        """Make the residual Taylor images from the reduced products.

        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field._prepare_continuum_image`
        calls it in each imaging cycle.

        Parameters
        ----------
        img_xds : xarray.Dataset
            The reduced products. Changed in place: the residual Taylor images
            ``SKY_RESIDUAL``, if the products have a residual, and, with
            ``initialize_static_products``, the Taylor PSFs are added.
        config : dict
            The configuration of the append node
            (:func:`~astroviper.node_tasks.imaging.image_continuum_single_field._resolve_continuum_append_configuration`).
            For an imager with :attr:`uses_beam_models` also ``primary_beam_limit``
            and ``setup_products`` with the ``"taylor_normalization_xds"`` of all
            image channels.
        static_xds : xarray.Dataset or None
            The static products of the first imaging cycle; not used with
            ``initialize_static_products``.
        initialize_static_products : bool
            Whether this is the first imaging cycle, which makes the static
            products. For an imager with :attr:`uses_beam_models`: whether the products are
            those of the setup, as ``is_first_cycle`` of :meth:`additive_variables`.
        """

    @staticmethod
    @abstractmethod
    def static_products(img_xds, config, static_image_variable_names):
        """Make or check the primary beam of the static products and name them.

        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field._prepare_continuum_image`
        calls it in the first imaging cycle, after the PSF fit.

        Parameters
        ----------
        img_xds : xarray.Dataset
            The continuum image. Changed in place: the primary beam of the
            static products is added.
        config : dict
            As for :meth:`combine`.
        static_image_variable_names : tuple of str
            The image variables of the static products common to the imagers.

        Returns
        -------
        static_image_variable_names : tuple of str
            The image variables of the static products.
        static_variable_names : tuple of str
            Those and the other variables the static products keep.
        """

    @staticmethod
    @abstractmethod
    def fit_primary_beam_taylor(input_data, input_params):
        """Fit the primary-beam Taylor terms of the restore to the reduced products.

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

    @staticmethod
    def auto_mask(
        img_xds,
        auto_mask_params,
        auto_mask_state=None,
        primary_beam_limit=0.0,
        threshold_reached=None,
        processing_function_threads=1,
        image_data_group_in_name="residual",
        image_data_group_out_name="residual",
        fft_backend="scipy",
        *,
        planes_without_model=None,
        input_checked: bool = False,
    ):
        """Update the automatic clean mask from the residual, by default its Taylor term zero.

        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field.continuum_cycle_append_node`
        calls it with ``auto_mask_params``, before the model update.

        Parameters
        ----------
        img_xds, auto_mask_params, auto_mask_state, primary_beam_limit, threshold_reached, processing_function_threads, image_data_group_in_name, image_data_group_out_name, fft_backend, planes_without_model, input_checked
            As for
            :func:`~astroviper.processing_functions.imaging.model_update.continuum_clean_mask.make_auto_mask_continuum`.

        Returns
        -------
        dict
            The ``auto_mask_state`` of the next call: ``"mask"``, ``(time, 1,
            polarization, l, m)`` bool, or with a mask for each Taylor term in the
            place of the 1, and ``"planes_stopped"``, ``(time, 1, polarization)``
            bool.
        """
        return make_auto_mask_continuum(
            img_xds,
            auto_mask_params,
            auto_mask_state=auto_mask_state,
            primary_beam_limit=primary_beam_limit,
            threshold_reached=threshold_reached,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            fft_backend=fft_backend,
            planes_without_model=planes_without_model,
            input_checked=input_checked,
        )

    @staticmethod
    def residual_imaging_dict(img_xds, image_data_group_in_name, cycle_control_params):
        """Record the statistics of the residual for the stop test of cycle control.

        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field.model_update_continuum_single_field`
        calls it.

        Parameters
        ----------
        img_xds, image_data_group_in_name, cycle_control_params
            As for
            :func:`~astroviper.processing_functions.imaging.model_update.continuum_residual_statistics.build_continuum_residual_imaging_dict`.

        Returns
        -------
        dict
            The statistics of Taylor term zero, or of all terms together, as one
            frequency plane.
        """
        return build_continuum_residual_imaging_dict(
            img_xds, image_data_group_in_name, cycle_control_params
        )

    @staticmethod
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
        product_config=None,
        hessian_cache=None,
        setup_products=None,
        sky_xds=None,
    ):
        """Update the Taylor model from the residual.

        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field.model_update_continuum_single_field`
        calls it.

        Parameters
        ----------
        img_xds, deconvolver, deconvolve_params, processing_function_threads, image_data_group_in_name, image_data_group_out_name, n_planes_at_once, input_checked, product_config, hessian_cache
            As for
            :func:`~astroviper.processing_functions.imaging.model_update.model_update.model_update_continuum_single_field`.
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
        setup_products, sky_xds : optional
            As for :meth:`residual_update`.

        Returns
        -------
        deconvolve_dict : dict
            The statistics of the model update.
        return_df : pandas.DataFrame
            Timing frame of the model update.
        sky_xds : xarray.Dataset or None
            The sky model with the new components with ``uses_beam_models``, else
            ``None``: the model is ``SKY_MODEL`` of ``img_xds``.
        """
        from astroviper.processing_functions.imaging.model_update.model_update import (
            model_update_continuum_single_field,
        )

        refuse_beam_model_products(
            ImagerContinuum, setup_products=setup_products, sky_xds=sky_xds
        )
        deconvolve_dict, return_df = model_update_continuum_single_field(
            img_xds,
            deconvolver,
            deconvolve_params,
            processing_function_threads=processing_function_threads,
            image_data_group_in_name=image_data_group_in_name,
            image_data_group_out_name=image_data_group_out_name,
            n_planes_at_once=n_planes_at_once,
            kernels=kernels,
            input_checked=input_checked,
            product_config=product_config,
            hessian_cache=hessian_cache,
        )
        return deconvolve_dict, return_df, None

    @staticmethod
    def accumulate_model(
        model_increment_xds,
        previous_model_xds,
        model_state_variables,
        input_checked=False,
    ):
        """Make the accumulated model for the next residual update.

        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field._prepare_post_update_continuum_model_state`
        calls it after the model update, with the imager's
        :attr:`model_state_variables`.

        Parameters
        ----------
        model_increment_xds, previous_model_xds, model_state_variables, input_checked
            As for
            :func:`~astroviper.processing_functions.imaging.model_update.continuum_model.accumulate_continuum_model`.

        Returns
        -------
        xarray.Dataset
            The accumulated model state.
        """
        return accumulate_continuum_model(
            model_increment_xds,
            previous_model_xds=previous_model_xds,
            model_state_variables=model_state_variables,
            input_checked=input_checked,
        )

    @staticmethod
    @abstractmethod
    def prepare_model_uv(model_xds, input_params, *, input_checked=False):
        """Prepare the model for the visibility prediction of the next residual update.

        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field._prepare_post_update_continuum_model_state`
        calls it after accumulating the model. An imager with :attr:`uses_beam_models` does
        not need this step: the ``sky_xds`` that its model update returns goes into the
        residual update as it is.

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
            image-domain model or from ``sky_xds``.
        """

    @staticmethod
    def install_model(img_xds, model_xds):
        """Install the accumulated model in the final image.

        :func:`~astroviper.node_tasks.imaging.image_continuum_single_field.continuum_finalize_node`
        and
        :func:`~astroviper.distributed_applications.imaging.image_continuum_single_field._finalize_continuum_image`
        call it.

        Parameters
        ----------
        img_xds, model_xds
            As for
            :func:`~astroviper.processing_functions.imaging.model_update.continuum_model.install_continuum_model`.
            ``img_xds`` is changed in place: the model is installed. For an imager with
            :attr:`uses_beam_models` ``model_xds`` is the ``sky_xds`` of its last model
            update.

        Returns
        -------
        None
        """
        install_continuum_model(img_xds, model_xds)

    @staticmethod
    @abstractmethod
    def imaging_conclude(
        img_xds,
        image_data_group_in_residual_name="residual",
        image_data_group_in_model_name="model",
        image_data_group_out_restore_name="restored",
        processing_function_threads=1,
        primary_beam_limit=0.2,
        primary_beam_key="primary_beam",
        deconvolver="hogbom",
        restoration_output="apparent",
        restoring_beam=None,
        input_checked=False,
        fft_backend="scipy",
        *,
        setup_products=None,
    ):
        """Restore the continuum image of this imager.

        Checks the configuration (unless ``input_checked``) and calls
        :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.restore_continuum_single_field`
        with the imager's ``continuum_mode`` and its correction for the primary
        beam.
        :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.restore_continuum_image`,
        the entry for a stored image, resolves the imager from the image's
        metadata and calls it.

        Parameters
        ----------
        img_xds, image_data_group_in_residual_name, image_data_group_in_model_name, image_data_group_out_restore_name, processing_function_threads, primary_beam_limit, primary_beam_key, deconvolver, restoration_output, restoring_beam, input_checked, fft_backend
            As for
            :func:`~astroviper.processing_functions.imaging.imaging_conclude.restore.restore_continuum_image`.
            ``img_xds`` is changed in place: its restored products are added.
        setup_products : dict, optional
            As for :meth:`residual_update`.

        Returns
        -------
        timing_df : pandas.DataFrame
            ``T_restore`` and, with a primary-beam corrected product,
            ``T_correct_sky_by_primary_beam``. An imager with :attr:`uses_beam_models` also
            has ``T_spectral_index`` with two Taylor terms or more.
        """


def refuse_beam_model_products(imager, **products):
    """Refuse the arguments that only an imager with ``uses_beam_models`` takes.

    Parameters
    ----------
    imager : type
        An imager without beam models.
    **products
        The arguments that it got.

    Raises
    ------
    ValueError
        If one of them is not ``None``.
    """
    given = [name for name, product in products.items() if product is not None]
    if given:
        name = "" if imager.name is None else f" {imager.name!r}"
        raise ValueError(
            f"The imager{name} has no beam models: {', '.join(given)} must be None."
        )
