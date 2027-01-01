"""The interfaces of the deconvolvers.

A deconvolver runs the model update, which cleans the residual into the model
in place, and gives the residual that the restore adds to the restored model.
"""

from abc import abstractmethod

from astroviper.utils.interface import Interface


class Deconvolver(metaclass=Interface):
    """Base class of the two families of deconvolvers.

    An interface class (:class:`~astroviper.utils.interface.Interface`): the
    constants declare a deconvolver, and its static methods are called through
    the class. Here and in the family bases the methods raise
    ``NotImplementedError``.

    Attributes
    ----------
    name : str or None
        Registry key of the deconvolver.
    model_basis : str or None
        What the model holds: ``"pixels"`` (an image per plane) or
        ``"taylor_terms"`` (the Taylor terms of a continuum image).
    imaging_kinds : tuple of str
        The imaging kinds that use the deconvolver: ``"cube"``,
        ``"continuum"`` or both.
    label : str or None
        Name of the deconvolver in log messages and descriptions.
    n_taylor_terms_range : tuple of int
        The smallest and the largest number of Taylor terms of a continuum
        image that the deconvolver updates.
    own_controls : tuple of str
        The keys of ``cycle_control_params`` that this deconvolver reads and
        that are not common to all deconvolvers.
    records_iteration_history : bool
        Whether it supports ``record_iteration_history``.
    subtracts_double_size_psf : bool
        Whether it supports ``exact_psf_subtraction``.
    peak_residual_can_rise : bool
        Whether a healthy model update can raise the peak residual, so that a
        higher peak after a residual update is no sign of divergence.
    changes_one_pixel_per_iteration : bool
        Whether an iteration changes one pixel of the model, so that a model has
        at most as many pixels that are not zero as it had iterations.

    Notes
    -----
    The deconvolvers form two families, by :attr:`model_basis`. The base class
    of each declares the family's ``deconvolve``, its signature and its return
    structure: :class:`DeconvolverPixels` for ``"pixels"`` (``hogbom``,
    ``hogbom_many_threads`` and ``asp``) and :class:`DeconvolverTaylorTerms`
    for ``"taylor_terms"`` (``mtmfs``). :meth:`prepare_restoration` has one
    contract in both.
    """

    name = None
    model_basis = None
    imaging_kinds = ()
    label = None
    n_taylor_terms_range = (1, 1)
    own_controls = ()
    records_iteration_history = False
    subtracts_double_size_psf = False
    peak_residual_can_rise = False
    changes_one_pixel_per_iteration = False

    @staticmethod
    @abstractmethod
    def prepare_restoration(residual_da, psf_da):
        """Give the residual that the restore adds to the restored model.

        Parameters
        ----------
        residual_da : xarray.DataArray
            The residual of the model updates; not changed.
        psf_da : xarray.DataArray
            Its point spread function.

        Returns
        -------
        xarray.DataArray
            The residual to restore: ``residual_da`` itself for ``"pixels"``,
            a new array for ``"taylor_terms"``.
        """


class DeconvolverPixels(Deconvolver):
    """Base class of the deconvolvers whose model is an image per plane.

    :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.deconvolve`
    calls them on the planes of an image cube, in continuum imaging on Taylor
    term zero as one frequency plane.
    """

    model_basis = "pixels"

    @staticmethod
    def prepare_restoration(residual_da, psf_da):
        """:meth:`Deconvolver.prepare_restoration`: the residual itself."""
        return residual_da

    @staticmethod
    @abstractmethod
    def deconvolve(
        residual_cube,
        psf_cube,
        model_cube,
        deconvolve_params=None,
        processing_function_threads=1,
        mask_cube=None,
        *,
        n_planes_at_once: int | None = None,
        kernels: str | dict | None = None,
        input_checked=False,
    ):
        """Run one model update: clean the residual into the model, in place.

        Parameters
        ----------
        residual_cube : numpy.ndarray
            Residual ``(time, frequency, polarization, l, m)``, updated in
            place.
        psf_cube : numpy.ndarray
            Point spread function of the residual's ``(time, frequency)``
            planes, with the residual's polarizations or one.
        model_cube : numpy.ndarray
            Model, shaped like the residual; the components are added to it
            in place.
        deconvolve_params : dict or None, optional
            Iteration controls.
        processing_function_threads : int, optional
            Threads of the C++ kernel.
        mask_cube : numpy.ndarray or None, optional
            Clean mask, shaped like the residual; ``None`` for none.
        n_planes_at_once : int or None, optional
            The most planes cleaned at the same time, at least 1; ``None`` for
            as many as threads. The result does not depend on it. A
            deconvolver that cleans all planes together does not use it.
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
        input_checked : bool, optional
            Skip the configuration check, which the caller has made.

        Returns
        -------
        dict
            The results of the kernel, arrays over
            ``(time, frequency, polarization)``; ``iterations_performed`` and
            ``stop_code`` are among them.
        """


class DeconvolverTaylorTerms(Deconvolver):
    """Base class of the deconvolvers whose model is the Taylor terms of a continuum image.

    :func:`~astroviper.processing_functions.imaging.model_update.model_update.model_update_continuum_single_field`
    calls :meth:`deconvolve` on the continuum image dataset, the imagers with beam models
    :meth:`clean_plane` on one Stokes plane.
    """

    model_basis = "taylor_terms"

    @staticmethod
    @abstractmethod
    def deconvolve(
        img_xds,
        deconvolve_params,
        residual_name,
        psf_name,
        max_sidelobe_name,
        image_data_group_in_name,
        image_data_group_out_name,
        processing_function_threads=1,
        *,
        n_planes_at_once: int | None = None,
        kernels: str | dict | None = None,
        input_checked=False,
    ):
        """Run one model update: clean the residual Taylor terms into the model.

        Parameters
        ----------
        img_xds : xarray.Dataset
            Continuum image dataset; its residual Taylor terms are cleaned in
            place and the components are added to ``SKY_MODEL`` (zeros
            without one). Its caller has recorded the checked model products
            in ``attrs["input_validation"]["model_products"]``, which the
            deconvolver reads.
        deconvolve_params : dict
            Iteration controls; per-plane arrays have the shape
            ``(time, 1, polarization)``.
        residual_name, psf_name, max_sidelobe_name : str
            The variables of the residual, of the point spread function and
            of its largest sidelobe.
        image_data_group_in_name : str
            Input data group.
        image_data_group_out_name : str
            Data group of the model.
        processing_function_threads : int, optional
            Threads of the C++ kernel.
        n_planes_at_once : int or None, optional
            The most planes (time, polarization) cleaned at the same time, at
            least 1; ``None`` for as many as threads. The result does not
            depend on it. A deconvolver that cleans one after the other does
            not use it.
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
        input_checked : bool, optional
            Skip the configuration check, which the caller has made.

        Returns
        -------
        imaging_dict : dict
            The record of the model update, keyed by ``Key(time, pol, chan)``.
        timing : pandas.DataFrame
            One row of times in seconds, ``T_model_update_cycle`` of the whole
            model update among them.
        """

    @staticmethod
    @abstractmethod
    def clean_plane(
        residual,
        psf,
        model,
        mask,
        max_iter,
        threshold,
        deconvolve_params,
        processing_function_threads=1,
        *,
        all_terms=False,
        update_residual=True,
        kernels: str | dict | None = None,
    ):
        """Clean the Taylor terms of one Stokes plane, or of a window of it, in place.

        Parameters
        ----------
        residual : numpy.ndarray
            Residual ``[taylor_term, l, m]``, changed in place.
        psf : numpy.ndarray
            Point spread function ``[psf_taylor_order, l, m]`` of the shape and the type
            of the residual, its centre at the pixel ``(n_l // 2, n_m // 2)``. With
            ``update_residual=False`` also what :meth:`prepare_psf` has made of it.
        model : numpy.ndarray
            Model, like the residual. The components are added in place.
        mask : numpy.ndarray
            The pixels ``[l, m]`` where a component may be placed.
        max_iter : int
            The largest number of components.
        threshold : float
            The clean ends when the residual inside of the mask is below it, in the unit
            of the residual.
        deconvolve_params : dict
            The other iteration controls and the controls of the deconvolver.
        processing_function_threads : int, optional
            Threads of the C++ kernel.
        all_terms : bool, optional
            Compare the size of the residual of all Taylor terms with ``threshold``,
            ``sqrt(R^T H^-1 R)`` with the point spread functions at their centre in
            ``H[t, q] = psf[t + q]``. ``False`` takes Taylor term 0 alone, which does not
            show an emission whose spectrum goes through zero.
        update_residual : bool, optional
            Subtract the convolution of the components with the point spread function
            from the residual at the end. ``False`` leaves the residual, and the
            ``peak_residual`` of the results, as they were at the start. This saves time
            for a caller that subtracts the components itself.
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

        Returns
        -------
        dict
            The results of the kernel; ``iterations_performed``, ``stop_code`` and
            ``peak_residual`` are among them.
        """

    @staticmethod
    def prepare_psf(
        psf, deconvolve_params, processing_function_threads=1, *, earlier=None
    ):
        """What :meth:`clean_plane` can take in the place of a point spread function.

        A deconvolver that needs time for a point spread function does this work here once,
        for all planes that are cleaned with it. The results are those with the array.
        Without an own version of this method it is the array.

        Parameters
        ----------
        psf : numpy.ndarray
            As for :meth:`clean_plane`.
        deconvolve_params : dict
            As for :meth:`clean_plane`.
        processing_function_threads : int, optional
            Threads of the C++ kernel.
        earlier : object or None, optional
            The result of an earlier call that is not needed any more. The new one takes its
            memory if it has the same size.

        Returns
        -------
        object
            For one call of :meth:`clean_plane` at a time.
        """
        return psf

    @staticmethod
    @abstractmethod
    def window_size(n_pixel, deconvolve_params):
        """The pixels that :meth:`clean_plane` needs to clean a part of an image by itself.

        The components of the part are then those of the whole image, as far as they depend
        on the residual in it.

        Parameters
        ----------
        n_pixel : numpy.ndarray of int, [2]
            Pixels of the part along ``l`` and ``m``: a box around all pixels of the mask.
        deconvolve_params : dict
            As for :meth:`clean_plane`.

        Returns
        -------
        numpy.ndarray of int, [2]
            Pixels of a window with the part in its middle.
        """
