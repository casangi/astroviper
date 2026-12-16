"""The interface of the deconvolvers.

A deconvolver runs the model update, which cleans the residual into the model
in place, and gives the residual that the restore adds to the restored model.
"""

from astroviper.utils.interface import Interface


class Deconvolver(metaclass=Interface):
    """Base class of the deconvolvers.

    An interface class (:class:`~astroviper.utils.interface.Interface`): the
    constants declare a deconvolver, and its static methods are called through
    the class. Here the methods raise ``NotImplementedError``.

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

    Notes
    -----
    The deconvolvers form two families, by :attr:`model_basis`; within a
    family each method has one signature and one return structure.
    :meth:`prepare_restoration` has one signature in both and returns a
    ``xarray.DataArray``.

    ``"pixels"`` (``hogbom``, ``hogbom_many_threads`` and ``asp``)
        :meth:`deconvolve` takes the NumPy cubes listed there, updates the
        residual and the model in place and returns a dict of arrays over
        ``(time, frequency, polarization)``, ``iterations_performed`` and
        ``stop_code`` among them;
        :func:`~astroviper.processing_functions.imaging.model_update.deconvolve.deconvolve`
        calls it, in continuum imaging on Taylor term zero as one frequency
        plane. :meth:`prepare_restoration` returns the residual itself.
    ``"taylor_terms"`` (``mtmfs``)
        :meth:`deconvolve` takes the continuum image dataset and the names
        of its variables and data groups, updates the residual Taylor terms
        and ``SKY_MODEL`` in place and returns ``(imaging_dict,
        timing_df)``;
        :func:`~astroviper.processing_functions.imaging.model_update.model_update.model_update_mtmfs_single_field`
        calls it after recording the checked model products in
        ``img_xds.attrs["input_validation"]["model_products"]``, which it
        reads. :meth:`prepare_restoration` returns a new residual.
    """

    name = None
    model_basis = None
    imaging_kinds = ()

    @staticmethod
    def deconvolve(
        residual_cube,
        psf_cube,
        model_cube,
        deconvolve_params=None,
        processing_function_threads=1,
        mask_cube=None,
        *,
        kernels: str | dict | None = None,
        input_checked=False,
    ):
        """Run one model update: clean the residual into the model, in place.

        The arguments and the return value follow :attr:`model_basis`: those
        listed here are for ``"pixels"``. A deconvolver of ``"taylor_terms"``
        takes the image dataset instead and returns its record and timing
        frame (see
        :meth:`~astroviper.processing_functions.imaging.model_update.deconvolvers.mtmfs.deconvolver_mtmfs.DeconvolverMtmfs.deconvolve`).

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
        kernels : str, dict or None, optional
            Implementations of the compute kernels, as the distributed applications
            take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
        input_checked : bool, optional
            Skip the configuration check, which the caller has made.

        Returns
        -------
        dict
            The results of the kernel, arrays over
            ``(time, frequency, polarization)``.
        """
        raise NotImplementedError

    @staticmethod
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
            The residual to restore.
        """
        raise NotImplementedError
