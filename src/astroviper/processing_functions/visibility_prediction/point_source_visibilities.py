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
``dl dm``.

This is the visibility at one frequency and one moment, for an array at rest. The
antenna response can have more of a real measurement
(:mod:`~astroviper.processing_functions.visibility_prediction.data_effects`):

* ``array_velocity``: all directions, of the sources, the pointings, the phase centre and
  the zenith, are those that the moving array sees
  (:func:`~astroviper.processing_functions.coordinates.coordinate_transforms.sky_frames`).
  The baselines are given with the scale of
  :func:`~astroviper.processing_functions.coordinates.observation_geometry.scale_uvw_by_aberration`,
  which is taken out again, because these directions have it. ``frequency_factor`` times
  the frequency of a channel is the one that the antennas receive. It sets the size of the
  beams. The coefficients of a beam model stay those at the frequency of the channel,
  which is up to 2e-4 away.
* ``channel_width`` ``B`` and ``uvw_rotation`` ``r``: a visibility is the mean over the channel
  and over the integration, with the fringes stopped at the phase centre. This makes that of a
  source weaker by ``sinc(B p / c) sinc(nu q / c)``, with
  ``sinc(x) = sin(pi x) / (pi x)``, the path ``p = k_s . uvw`` (m) and its change in the
  integration ``q = k_s . (r x uvw)``. Left out are the curvature of the phase within the
  integration, ``pi W^2 T^2 p nu / (12 c)`` rad with the turn ``W T`` of the Earth, and the
  product of the two means, whose first order is zero.
* ``hanning_smoothing``: a visibility has 1/4, 1/2 and 1/4 of those of three neighbouring
  channels of a correlator, which are ``B`` apart and have one frequency each. In the place of
  ``sinc(B p / c)`` stands ``cos^2(pi B p / c)`` for a path below ``c / (2 B)``, and 0 for a
  longer one: the correlator does not measure such delays. For a short path the loss is six
  times that of the mean. The first and the last channel of a window have one neighbour only;
  they are treated as the others. Channels that nobody smoothed or averaged have lost the
  sources with a longer path, too. Their prediction, without an effect of the channel, has
  them.
* The beams change within the channel, and with ``pointing_motion`` within the integration.
  The mean is that over three points of each interval (Gauss-Legendre): the middle, where an
  antenna has the matrix ``K_a``, and two places ``i``, where it has ``K_a + D_i``. In a smoothed
  channel these places are the middles of its neighbours. The change ``D_i`` is that of a mean
  antenna, which stands for all antennas with one beam model
  (:func:`~astroviper.processing_functions.visibility_prediction.antenna_response.with_mean_antennas`).
  With the weight ``w_i`` of a place, ``5 / 18`` or in a smoothed channel ``1 / 4``, and
  ``M = sum_i w_i D_i``, over the two places in the channel and the two in the integration, the
  mean of ``K_a1 S K_a2^H`` is::

      (K_a1 + M_1) S (K_a2 + M_2)^H + sum_i w_i D_1i S D_2i^H - M_1 S M_2^H

  The last two terms are the same for all baselines between two beam models. A source has its
  phase at the mean place in the interval, with the power of the mean antennas as the weight.
  Left out are the differences between the changes of the antennas of a mean one, for example
  because of their pointing errors; the differences between the places of the baselines and
  correlations; the orders of this phase above the first one in the path, which in a smoothed
  channel are at most 0.18 of the change of the power from one channel to the next (2 MHz at
  3 GHz and 11 km: up to 4e-5 of a source in a visibility and 2e-6 in the image of one field);
  the turn of the antennas about their axes within the integration (8e-6 of a
  source for 1.5 arcmin in an integration 5 to 20 degrees from the zenith and 4e-5 at 1 degree,
  for a beam with asymmetric terms of 5 %, and nothing for a round one); and the change of the
  coefficients of a beam model within the channel.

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
    sky_frames,
)
from astroviper.processing_functions.coordinates.observation_geometry import (
    apparent_uvw_scale,
)
from astroviper.processing_functions.visibility_prediction.antenna_response import (
    with_mean_antennas,
)
from astroviper.utils.value_checks import require_shape

# The mean of a function over an interval of the width 1, up to the fifth order: the values at two
# points this far from the middle have this weight each, and that at the middle the rest.
_MEAN_POINT = 0.5 * np.sqrt(0.6)
_MEAN_WEIGHT = 5.0 / 18.0
# In a smoothed channel they are the middles of its two neighbours.
_SMOOTHED_POINT = 1.0
_SMOOTHED_WEIGHT = 0.25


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
        error below 1e-6 Jy out to 10 degrees from the phase centre, on the GPU as long as
        its phase turns by at most 4 over a channel and over an integration.
    uvw : np.ndarray, [n_time, n_baseline, 3], m
        About the phase centre of each time. If ``antenna_response`` has the velocity of the
        array: with the scale of the apparent sky, as
        :func:`~astroviper.processing_functions.coordinates.observation_geometry.scale_uvw_by_aberration`
        makes them, and not as the data have them.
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
    if of_antennas.keys() & {"channel_width", "pointing_motion"}:
        of_antennas = with_mean_antennas(
            of_antennas, np.unique([antenna1, antenna2]), frequency
        )
    offset = of_antennas.pop("phase_center_ra_dec")
    if "array_velocity" in of_antennas:
        # The scaled baselines are for the offsets at rest. Those of the apparent directions,
        # which the kernel makes, have the scale already.
        uvw = uvw / apparent_uvw_scale(of_antennas["array_velocity"], offset)[:, None]
    elif implementation == "numpy" or not kernel_makes_direction_offsets(
        visibility.dtype, kernels, of_antennas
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


def kernel_makes_direction_offsets(
    dtype, kernels: str | dict | None, antenna_response: dict
) -> bool:
    """Whether the kernel calculates the offsets of the sources from the phase centres.

    ``vis=fast`` and ``vis=gpu`` do this for ``complex64`` visibilities, for one time after
    the other. In the other cases :func:`add_point_source_visibilities` makes an array of
    phase centres x sources. In double precision both ways would differ by the rounding of
    the offsets, 1e-10 rad in the phase of a long baseline, but there ``vis=fast`` agrees with
    the reference to 1e-12. With the velocity of the array every kernel does it, because it
    needs the apparent directions anyway.

    Parameters
    ----------
    dtype : numpy.dtype or type
        Of the visibilities.
    kernels : str, dict or None
        As :func:`add_point_source_visibilities` takes them.
    antenna_response : dict
        With ``array_velocity`` or not.

    Returns
    -------
    bool
    """
    kernel = "ref"
    if kernels is not None:
        from astroviper._kernels import parse_kernels

        kernel = parse_kernels(kernels).selection["vis"]
    return "array_velocity" in antenna_response or (
        kernel != "ref" and np.dtype(dtype) == np.complex64
    )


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
    *,
    array_velocity=None,
    frequency_factor=None,
    channel_width=0.0,
    hanning_smoothing=False,
    uvw_rotation=None,
    pointing_motion=None,
    mean_antenna_weight=(),
    mean_antenna_map=None,
) -> None:
    """Add the visibilities of point sources with NumPy.

    The arguments are those of the C++ kernel, in its order: those of
    :func:`add_point_source_visibilities`, the ``(l, m, n - 1)`` of the sources
    from the phase centre, ``[n_time | 1, n_source, 3]``, and the contents of
    ``antenna_response``. With an ``array_velocity``, ``direction_offset`` is the phase
    centres, ``[n_time | 1, 2]`` in rad, and ``uvw`` is for the directions that the array sees.
    The last ``len(mean_antenna_weight)`` antennas are the mean ones, without baselines, and
    ``mean_antenna_map`` has the number of one of them for each of the other antennas
    (:func:`~astroviper.processing_functions.visibility_prediction.antenna_response.with_mean_antennas`).
    ``visibility`` (``complex128``) is changed in place.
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
    offsets = np.asarray(direction_offset, dtype=np.float64)
    f_offset_time = _broadcast_index(n_time, len(offsets))
    antennas_of_model = [
        (beam_models[i_model], np.flatnonzero(beam_model_map == i_model))
        for i_model in np.unique(beam_model_map)
    ]
    motion = np.zeros((n_time, 2)) if pointing_motion is None else pointing_motion
    n_observing = n_antenna - len(mean_antenna_weight)

    for i_time in range(n_time):
        velocity = None if array_velocity is None else array_velocity[i_time]
        received = frequency
        if frequency_factor is not None:
            received = frequency * frequency_factor[i_time]
        pointing_t = np.broadcast_to(
            pointing_ra_dec[i_time // f_pt_time], (n_antenna, 2)
        )
        correction = receptor_rotation(-corrected_angle[i_time], basis)
        for i_source in range(n_source):
            ra_dec = source_ra_dec[i_time // f_src_time, i_source]
            offset = offsets[i_time // f_offset_time]
            if velocity is None:
                offset = offset[i_source]
            else:
                offset = _seen_offset(offset, ra_dec, velocity)
            path = uvw[i_time] @ offset  # [n_baseline], m
            phase = 2 * np.pi * path
            fringe = np.exp(1j * phase[:, None] * frequency[None, :] / SPEED_OF_LIGHT)

            l_m, in_front, turn_of_north = _seen_from_pointings(
                pointing_t, ra_dec, velocity
            )
            views = (l_m, in_front, parallactic_angle[i_time], elevation[i_time])
            for model, antennas in antennas_of_model:
                jones[antennas] = _sample_beam(
                    model, *(view[antennas] for view in views), received
                )
            rotation = receptor_rotation(
                receptor_position_angle[i_time] + turn_of_north, basis
            )
            source_flux = flux[i_source, i_time // f_flux_time][
                chan_index
            ]  # [n_chan, 4]
            place_in_channel = place_in_time = 0.0
            if len(mean_antenna_weight):
                mean_antennas = [
                    (
                        weight,
                        beam_models[beam_model_map[a]],
                        correction[a],
                        rotation[a],
                        [view[[a]] for view in views],
                    )
                    for a, weight in enumerate(mean_antenna_weight, n_observing)
                ]
                place_in_channel, place_in_time, mean_change, of_all_baselines = (
                    _change_of_beams(
                        mean_antennas,
                        source_flux,
                        received,
                        channel_width / frequency,
                        hanning_smoothing,
                        motion[i_time],
                        mueller_selection,
                    )
                )
                jones[:n_observing] += mean_change[mean_antenna_map]
                jones[~in_front] = 0.0
            jones_sky = (
                correction[:, None]
                @ jones.reshape(n_antenna, n_chan, 2, 2)
                @ rotation[:, None]
            ).reshape(n_antenna, n_chan, 4)
            if channel_width or uvw_rotation is not None:
                # The turns of the fringe over the channel and over the integration.
                over_channel = channel_width / SPEED_OF_LIGHT * path[:, None]
                over_time = np.zeros((1, n_chan))
                if uvw_rotation is not None:
                    change = np.cross(uvw_rotation[i_time], uvw[i_time]) @ offset
                    over_time = change[:, None] * frequency / SPEED_OF_LIGHT
                turns = over_channel * place_in_channel + over_time * place_in_time
                of_channel = _smoothed if hanning_smoothing else np.sinc
                fringe *= of_channel(over_channel) * np.sinc(over_time)
                fringe *= np.exp(2j * np.pi * turns)

            flux_scaled = apply_mueller(
                jones_sky[antenna1],
                jones_sky[antenna2],
                source_flux[None, :, :],
                mueller_selection,
            )  # [n_baseline, n_chan, 4]
            if len(mean_antenna_weight):
                flux_scaled += of_all_baselines[
                    mean_antenna_map[antenna1], mean_antenna_map[antenna2]
                ]
            visibility[i_time] += (
                flux_scaled[:, :, correlation_index] * fringe[:, :, None]
            )


def _seen_offset(phase_center_ra_dec, ra_dec, velocity):
    """``(l, m, n - 1)`` of a source from the phase centre, as an observer with ``velocity``
    sees both, along the axes that are carried to the apparent phase centre."""
    center, source = sky_frames(np.stack([phase_center_ra_dec, ra_dec]), velocity)
    n, l, m = center @ source[0]  # noqa: E741
    # Near the phase centre the difference of n and 1 would be rounded.
    return np.array([l, m, -(l**2 + m**2) / (1.0 + n) if n > 0.0 else n - 1.0])


def _seen_from_pointings(pointing_ra_dec, ra_dec, velocity):
    """Of a source and each antenna: ``(l, m)`` from the direction in which it points
    (``[n_antenna, 2]``), whether it is less than 90 degrees from there, and the turn of north
    on the way to it (rad). For an observer with ``velocity``, or at rest for ``None``."""
    if velocity is None:
        cosine = directional_cosines(pointing_ra_dec) @ directional_cosines(ra_dec)
        return (
            sin_project(pointing_ra_dec, ra_dec),
            ~(cosine <= 0),
            meridian_convergence(pointing_ra_dec, ra_dec),
        )
    toward, east, north = sky_frames(ra_dec, velocity)
    pointing = sky_frames(pointing_ra_dec, velocity)
    # The axes at the pointing, carried on the great circle to the source, along those there.
    turn_of_north = np.arctan2(
        pointing[:, 2] @ east - pointing[:, 1] @ north,
        pointing[:, 1] @ east + pointing[:, 2] @ north,
    )
    return pointing[:, 1:] @ toward, ~(pointing[:, 0] @ toward <= 0), turn_of_north


def _sample_beam(model, l_m, in_front, parallactic_angle, elevation, frequency):
    """``[n_antenna, n_frequency, 4]`` the Jones matrices of antennas with one beam model for a
    source at ``l_m`` (``[n_antenna, 2]``, to the east and north) from their pointings."""
    in_antenna_frame = antenna_frame_coordinates(*l_m.T, parallactic_angle)
    jones = sample_jones(
        model, np.stack(in_antenna_frame, axis=-1), frequency, elevation
    )
    jones[~in_front] = 0.0
    return jones


def _smoothed(turns):
    """What is left of a fringe in a smoothed channel, if it turns by ``turns`` from one channel
    to the next: nothing from half a turn on, which the correlator does not measure."""
    return np.where(np.abs(turns) >= 0.5, 0.0, np.cos(np.pi * turns) ** 2)


def _change_of_beams(
    mean_antennas,
    flux,
    frequency,
    relative_width,
    hanning_smoothing,
    motion,
    mueller_selection,
):
    """The means over a channel and an integration that the change of the beams makes, for one
    source at one time (the equation of the module docstring).

    Parameters
    ----------
    mean_antennas : list of tuple
        Of each one its weight, the beam model, the correction ``[2, 2]`` for the parallactic
        angle, the matrix ``[2, 2]`` that turns the polarization at the source into the basis of
        its receptors, and the four arguments ``l_m`` to ``elevation`` of :func:`_sample_beam`.
    flux : np.ndarray, [n_frequency, 4], Jy
    frequency : np.ndarray, [n_frequency], Hz
    relative_width : np.ndarray, [n_frequency]
        Width of the channels over their frequency.
    hanning_smoothing : bool
        Whether they were smoothed.
    motion : np.ndarray, [2], rad
        Way of the antennas in the integration.
    mueller_selection : np.ndarray of int

    Returns
    -------
    in_channel, in_time : np.ndarray, [n_frequency]
        The mean place in the channel and in the integration with the power of the beams as
        the weight, from the middle and in units of the width. 0 without power.
    mean_change : np.ndarray, [n_mean, n_frequency, 4]
        ``M`` in the basis of the receptors: the mean Jones matrix of an antenna less that at
        the middle.
    of_all_baselines : np.ndarray, [n_mean, n_mean, n_frequency, 4], Jy
        The terms without the ``K`` of an antenna: those of all baselines from the antennas of
        one mean antenna to those of another one.
    """
    of_integration = of_channel = (_MEAN_POINT, _MEAN_WEIGHT)
    if hanning_smoothing:
        of_channel = (_SMOOTHED_POINT, _SMOOTHED_WEIGHT)
    point, place_weight = np.transpose([of_channel, of_integration])
    # The middle, and two places in the channel and in the integration.
    places = point * np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    shape = (len(mean_antennas), len(places) - 1, frequency.size, 4)
    # The changes from the middle to the other places, in the basis of the receptors and on the sky.
    of_beam, on_sky = np.zeros((2, *shape), complex)
    # Of the channel and of the integration: the sums of the power, and of the place times it.
    power, moment = np.zeros((2, 2, frequency.size))
    for i, (weight, model, *matrices, (l_m, *others)) in enumerate(mean_antennas):
        correction, rotation = matrices
        jones = np.concatenate(
            [
                _sample_beam(
                    model,
                    l_m - in_time * motion,
                    *others,
                    frequency * (1.0 + in_channel * relative_width),
                )
                for in_channel, in_time in places
            ]
        )
        of_sky = correction @ jones.reshape(len(places), -1, 2, 2) @ rotation
        of_sky = of_sky.reshape(jones.shape)
        # Without the direction of a mean antenna (NaN) nothing is known about its change.
        is_known = np.isfinite(of_sky).all(axis=(0, 2))
        jones[:, ~is_known] = of_sky[:, ~is_known] = 0.0
        of_beam[i], on_sky[i] = jones[1:] - jones[0], of_sky[1:] - of_sky[0]
        of_middle, *of_places = weight * np.sum(np.abs(jones) ** 2, axis=-1)
        for effect in range(2):
            before, after = of_places[2 * effect : 2 * effect + 2]
            power[effect] += place_weight[effect] * (before + after)
            power[effect] += (1.0 - 2.0 * place_weight[effect]) * of_middle
            moment[effect] += place_weight[effect] * point[effect] * (after - before)
    in_channel, in_time = np.divide(
        moment, power, out=np.zeros_like(moment), where=power > 0
    )

    # Of the places without the middle, over the weight of the last ones.
    relative_weight = np.repeat(place_weight / place_weight[1], 2)[:, None, None]

    def mean(changes):  # over the places, the third axis from the end
        return place_weight[1] * np.sum(relative_weight * changes, axis=-3)

    def between(changes):  # the antennas of each mean one and those of each other one
        return apply_mueller(changes[:, None], changes, flux, mueller_selection)

    of_all_baselines = mean(between(on_sky)) - between(mean(on_sky))
    return in_channel, in_time, mean(of_beam), of_all_baselines
