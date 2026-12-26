"""Point-source visibilities with direction-dependent antenna beams (DFT).

For every time ``t``, baseline ``b = (a1, a2)``, channel ``nu`` and point source
``s``::

    V[t, b, nu] += M(K_a1, K_a2) @ S_s(t, nu) * exp(i 2 pi k_s(t) . uvw[t, b] nu / c)
    K_a = P_a^-1 J_a F_a

``S`` is the flux of the source in the four instrumental correlations of
receptors at the position angle zero **at the source**: Q and U refer to north
and east there, as the IAU defines them. The Jones matrices of an antenna are

* ``F_a``, which turns this polarization into the basis of the receptors
  (:func:`~astroviper.processing_functions.antenna_beams.jones_beams.receptor_rotation`).
  Its angle is the parallactic angle of the antenna in the direction in which it
  points, plus the angle of the receptors on the antenna, plus the turn of north
  on the way to the source
  (:func:`~astroviper.processing_functions.coordinates.coordinate_transforms.meridian_convergence`);
* ``J_a``, the antenna beam in the basis of the receptors
  (:func:`~astroviper.processing_functions.antenna_beams.jones_beams.sample_jones`),
  at the direction of the source in the frame of the antenna, which turns on the
  sky with the parallactic angle
  (:func:`~astroviper.processing_functions.coordinates.coordinate_transforms.antenna_frame_coordinates`).
  It is zero more than 90 degrees from the direction in which the antenna points;
* ``P_a``, the correction for the parallactic angle at the phase centre that the
  data have received: ``F_a`` of a source and a pointing there. A source at the
  phase centre seen with perfect pointing has the visibility ``S``. Pointing
  offsets do not change ``P_a``.

``M`` is the Mueller matrix of the two antennas restricted to
``mueller_selection``
(:func:`~astroviper.processing_functions.antenna_beams.jones_beams.apply_mueller`);
with all its elements ``M @ S`` is ``K_a1 S K_a2^H``. ``k_s`` is
``(l, m, n - 1)`` of the source from the phase centre
(:func:`~astroviper.processing_functions.coordinates.coordinate_transforms.direction_offset`).
``S`` is a flux density, the integral of the brightness over the solid angle, so
its visibility has no factor ``1 / n``: that factor belongs to a brightness per
``dl dm``. All directions are directions at rest. An antenna moves with the Earth
and sees the offsets from the phase centre up to 1e-4 longer or shorter. In the
fringe this scale can be a part of the baselines
(:func:`~astroviper.processing_functions.coordinates.observation_geometry.scale_uvw_by_aberration`);
the beams do not have it.

The multithreaded C++ kernel
(:mod:`~astroviper.processing_functions.visibility_prediction.calculate_visibilities_cpp`)
and the vectorised NumPy implementation here, the reference of the tests, evaluate it.
``kernels`` can select a faster kernel: ``vis=fast`` for the CPU
(:mod:`astroviper._kernels.fast.vis`) or ``vis=gpu``
(:mod:`astroviper._kernels.gpu.vis`).
"""

from __future__ import annotations

import numpy as np
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.antenna_beams.jones_beams import (
    apply_mueller,
    receptor_rotation,
    sample_jones,
)
from astroviper.processing_functions.coordinates.coordinate_transforms import (
    antenna_frame_coordinates,
    direction_offset,
    directional_cosines,
    meridian_convergence,
    sin_project,
)
from astroviper.utils.value_checks import require_shape


def add_point_source_visibilities(
    visibility: np.ndarray,
    uvw: np.ndarray,
    antenna1: np.ndarray,
    antenna2: np.ndarray,
    frequency: np.ndarray,
    point_source_flux: np.ndarray,
    point_source_ra_dec: np.ndarray,
    antenna_response: dict,
    processing_function_threads: int = 1,
    implementation: str = "cpp",
    *,
    kernels: str | dict | None = None,
) -> None:
    """Add the visibilities of point sources, by the equation of the module docstring.

    The visibilities of several calls add up, so the sources can come in blocks.

    Parameters
    ----------
    visibility : np.ndarray, [n_time, n_baseline, n_frequency, n_correlation], Jy
        Changed in place: the visibilities of the sources are added. ``complex64``
        or ``complex128``. The sum over the sources has double precision, except for
        ``complex64`` with ``vis=fast`` or ``vis=gpu``: there a source of 1 Jy has an
        error below 1e-6 Jy out to 10 degrees from the phase centre.
    uvw : np.ndarray, [n_time, n_baseline, 3], m
        About the phase centre of each time.
    antenna1, antenna2 : np.ndarray, [n_baseline] int
    frequency : np.ndarray, [n_frequency], Hz
    point_source_flux : np.ndarray, [n_source, n_time | 1, n_frequency | 1, 4], Jy
        Flux of each source in the four instrumental correlations, with Q and U
        relative to north at the source.
    point_source_ra_dec : np.ndarray, [n_time | 1, n_source, 2], rad
    antenna_response : dict
        From :func:`~astroviper.processing_functions.visibility_prediction.antenna_response.make_antenna_response`,
        for the same times, antennas, channels and correlations.
    processing_function_threads : int
        Threads of the C++ kernel. The NumPy implementation has one.
    implementation : {"cpp", "numpy"}
        ``kernels`` applies to ``"cpp"`` only.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Raises
    ------
    ValueError
        For another implementation, a wrong dtype or shape, an antenna that
        ``antenna_response`` does not have, a beam model that was packed for other
        channels, or a kernel that does not exist. ``visibility`` is then unchanged.
    TypeError, ImportError
        For ``kernels`` of a wrong type, or if the selected kernel is not built.
        ``visibility`` is then unchanged.
    """
    if implementation not in ("numpy", "cpp"):
        raise ValueError(
            f"implementation must be 'numpy' or 'cpp', got {implementation!r}."
        )
    if (
        not isinstance(visibility, np.ndarray)
        or visibility.dtype not in (np.complex64, np.complex128)
        or not visibility.flags.writeable
    ):
        raise ValueError(
            "visibility must be a writeable array of complex64 or complex128, got "
            f"{type(visibility).__name__} of {getattr(visibility, 'dtype', None)}."
        )
    uvw, frequency, ra_dec = (
        np.asarray(values, dtype=np.float64)
        for values in (uvw, frequency, point_source_ra_dec)
    )
    n_time, n_antenna = antenna_response["parallactic_angle"].shape
    sizes = {
        "n_time": n_time,
        "n_baseline": np.size(antenna1),
        "n_frequency": frequency.size,
        "n_correlation": antenna_response["correlation_index"].size,
        "n_source": len(point_source_flux),
    }
    for name, values, axes in (
        ("uvw", uvw, "n_time, n_baseline, 3"),
        ("antenna1", antenna1, "n_baseline"),
        ("antenna2", antenna2, "n_baseline"),
        ("frequency", frequency, "n_frequency"),
        (
            "point_source_flux",
            point_source_flux,
            "n_source, n_time | 1, n_frequency | 1, 4",
        ),
        ("point_source_ra_dec", ra_dec, "n_time | 1, n_source, 2"),
        # Last, because callers make it with the shapes of the others.
        ("visibility", visibility, "n_time, n_baseline, n_frequency, n_correlation"),
    ):
        require_shape(name, values, axes, **sizes)
    if not np.isin([antenna1, antenna2], np.arange(n_antenna)).all():
        raise ValueError(
            f"antenna1 and antenna2 must be numbers 0 .. {n_antenna - 1} of the "
            f"{n_antenna} antennas of antenna_response."
        )
    for model in antenna_response["beam_models"]:
        # An analytic model holds for every frequency.
        packed_for = model.get("frequency", frequency)
        if not np.array_equal(packed_for, frequency):
            raise ValueError(
                "antenna_response has a beam model for the frequencies "
                f"{np.array2string(packed_for, threshold=6)} Hz, but frequency is "
                f"{np.array2string(frequency, threshold=6)} Hz."
            )
    kernel = "ref"
    if kernels is not None:
        from astroviper._kernels import parse_kernels

        kernel = parse_kernels(kernels).selection["vis"]
    if sizes["n_source"] == 0:
        return
    of_antennas = dict(antenna_response)
    offset = of_antennas.pop("phase_center_ra_dec")
    if implementation == "numpy" or not kernel_makes_direction_offsets(
        visibility.dtype, kernels
    ):
        offset = direction_offset(offset[:, None], ra_dec)
    arguments = {
        "uvw": uvw,
        "antenna1": antenna1,
        "antenna2": antenna2,
        "frequency": frequency,
        "point_source_flux": point_source_flux,
        "direction_offset": offset,
        "point_source_ra_dec": ra_dec,
        **of_antennas,
    }
    # NumPy and the reference kernel have double precision only, and no kernel adds to
    # an array that is not contiguous: then the sum is made apart.
    double_only = implementation == "numpy" or kernel == "ref"
    dtype = np.complex128 if double_only else visibility.dtype
    in_place = visibility.dtype == dtype and visibility.flags.c_contiguous
    total = visibility if in_place else np.zeros(visibility.shape, dtype)
    if implementation == "numpy":
        calculate_visibilities_numpy(total, **arguments)
    else:
        from astroviper.processing_functions.visibility_prediction.calculate_visibilities_cpp import (
            calculate_visibilities_cpp,
        )

        calculate_visibilities_cpp(
            total,
            **arguments,
            processing_function_threads=processing_function_threads,
            kernels=kernels,
        )
    if not in_place:
        visibility += total


def kernel_makes_direction_offsets(dtype, kernels: str | dict | None) -> bool:
    """Whether the kernel calculates the offsets of the sources from the phase centres.

    ``vis=fast`` and ``vis=gpu`` do this for ``complex64`` visibilities, for one time after
    the other. In the other cases :func:`add_point_source_visibilities` makes an array of
    phase centres x sources. In double precision both ways would differ by the rounding of
    the offsets, 1e-10 rad in the phase of a long baseline, but there ``vis=fast`` agrees with
    the reference to 1e-12.

    Parameters
    ----------
    dtype : numpy.dtype or type
        Of the visibilities.
    kernels : str, dict or None
        As :func:`add_point_source_visibilities` takes them.

    Returns
    -------
    bool
    """
    kernel = "ref"
    if kernels is not None:
        from astroviper._kernels import parse_kernels

        kernel = parse_kernels(kernels).selection["vis"]
    return kernel != "ref" and np.dtype(dtype) == np.complex64


def _broadcast_index(n: int, size: int) -> int:
    """Divisor mapping an index ``0..n-1`` onto a singleton (size 1) or full axis."""
    return n if size == 1 else 1


def calculate_visibilities_numpy(
    visibility,
    uvw,
    antenna1,
    antenna2,
    frequency,
    correlation_index,
    point_source_flux,
    direction_offset,
    point_source_ra_dec,
    pointing_ra_dec,
    beam_model_map,
    beam_models,
    parallactic_angle,
    elevation,
    receptor_position_angle,
    corrected_angle,
    circular_receptors,
    mueller_selection,
) -> None:
    """Add the visibilities of point sources with NumPy.

    The arguments are those of the C++ kernel, in its order: those of
    :func:`add_point_source_visibilities`, the ``(l, m, n - 1)`` of the sources
    from the phase centre, ``[n_time | 1, n_source, 3]``, and the contents of
    ``antenna_response``. ``visibility`` (``complex128``) is changed in place.
    """
    antenna1 = np.asarray(antenna1, dtype=np.int64)
    antenna2 = np.asarray(antenna2, dtype=np.int64)
    flux = np.asarray(point_source_flux, dtype=np.complex128)
    source_ra_dec = np.asarray(point_source_ra_dec, dtype=np.float64)
    mueller_selection = np.asarray(mueller_selection, dtype=np.int64)

    n_time = uvw.shape[0]
    n_chan = frequency.shape[0]
    n_antenna = beam_model_map.shape[0]
    n_source = source_ra_dec.shape[1]
    basis = ("R", "L") if circular_receptors else ("X", "Y")

    f_src_time = _broadcast_index(n_time, source_ra_dec.shape[0])
    f_flux_time = _broadcast_index(n_time, flux.shape[1])
    f_flux_chan = _broadcast_index(n_chan, flux.shape[2])
    f_pt_time = _broadcast_index(n_time, pointing_ra_dec.shape[0])

    chan_index = np.arange(n_chan) // f_flux_chan
    jones = np.empty((n_antenna, n_chan, 4), dtype=np.complex128)
    k = np.broadcast_to(direction_offset, (n_time, n_source, 3))
    antennas_of_model = [
        (beam_models[i_model], np.flatnonzero(beam_model_map == i_model))
        for i_model in np.unique(beam_model_map)
    ]

    for i_time in range(n_time):
        pointing_t = np.broadcast_to(
            pointing_ra_dec[i_time // f_pt_time], (n_antenna, 2)
        )
        correction = receptor_rotation(-corrected_angle[i_time], basis)
        for i_source in range(n_source):
            ra_dec = source_ra_dec[i_time // f_src_time, i_source]
            phase = 2 * np.pi * (uvw[i_time] @ k[i_time, i_source])  # [n_baseline]
            fringe = np.exp(1j * phase[:, None] * frequency[None, :] / SPEED_OF_LIGHT)

            lm = np.stack(
                antenna_frame_coordinates(
                    *sin_project(pointing_t, ra_dec).T, parallactic_angle[i_time]
                ),
                axis=-1,
            )  # [n_antenna, 2]
            for model, antennas in antennas_of_model:
                jones[antennas] = sample_jones(
                    model, lm[antennas], frequency, elevation[i_time, antennas]
                )
            behind = directional_cosines(pointing_t) @ directional_cosines(ra_dec) <= 0
            jones[behind] = 0.0
            rotation = receptor_rotation(
                receptor_position_angle[i_time]
                + meridian_convergence(pointing_t, ra_dec),
                basis,
            )
            jones_sky = (
                correction[:, None]
                @ jones.reshape(n_antenna, n_chan, 2, 2)
                @ rotation[:, None]
            ).reshape(n_antenna, n_chan, 4)

            source_flux = flux[i_source, i_time // f_flux_time][
                chan_index
            ]  # [n_chan, 4]
            flux_scaled = apply_mueller(
                jones_sky[antenna1],
                jones_sky[antenna2],
                source_flux[None, :, :],
                mueller_selection,
            )  # [n_baseline, n_chan, 4]
            visibility[i_time] += (
                flux_scaled[:, :, correlation_index] * fringe[:, :, None]
            )
