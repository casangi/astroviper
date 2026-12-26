"""Visibilities of a sky image.

A pixel holds a flux density and is a point source at its centre. Two functions
predict it, and :func:`resolve_sky_image_prediction` chooses between them:

* :func:`sky_image_point_sources` gives the pixels as point sources for the
  kernel of the components
  (:func:`~astroviper.processing_functions.simulation.calculate_visibilities.calculate_visibilities`),
  for any beams and directions of the antennas;
* :func:`sky_image_visibilities` calls the imager's own prediction functions. It
  holds when every antenna has the same symmetric beam and points at the centre
  of the image, which is also the phase centre, no element of the Mueller matrix
  is left out, and the visibilities have no effects of measured data: the image
  times the power beam is then the apparent sky of every baseline. It predicts ``"dft"`` with
  :func:`~astroviper.processing_functions.imaging.residual_update.make_visibility_grid.get_visibility_grid_single_field`
  and the gridder ``"direct_fourier_transform"`` (exact, the w term included when
  the ``uvw`` hold it), and ``"gridded"`` with the anti-aliasing kernel of
  ``gridding_kernel_params``
  (:func:`~astroviper.processing_functions.imaging.normalization.normalize_image.fft_norm_img_xds`
  and the gridder ``"anti_alias"``), which is two dimensional: it has no w term.

The image of a simulated sky has a list of its point sources beside its pixels
(:mod:`~astroviper.processing_functions.visibility_prediction.point_source_list`).
:func:`part_point_sources` takes them out of the pixels: the kernel of the components
predicts them at their exact places.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import xarray as xr
from scipy.constants import speed_of_light as SPEED_OF_LIGHT

from astroviper.processing_functions.visibility_prediction.image_point_sources import (
    PIXEL_BLOCK_BYTES,
    STOKES,
    image_point_sources,
    image_reference_direction,
    stokes_labels,
    turn_of_north,
)
from astroviper.utils.polarization_labels import polarization_basis, polarization_index

SKY_IMAGE_PREDICTIONS = ("dft", "gridded")

# Memory for one block of channels in the imager's prediction functions.
CHANNEL_BLOCK_BYTES = 256 << 20
# The centre of an image is at the phase centre within the rounding of the angles in
# an image header, 12 decimals of a degree (rad).
_CENTER_ROUNDING = 1e-12


def resolve_sky_image_prediction(
    sky_image: xr.Dataset,
    sky_image_predict: dict | None,
    frequency: np.ndarray,
    polarization: list,
    phase_center_ra_dec: np.ndarray,
    pointing_ra_dec: np.ndarray | None,
    packed_beam_models: list[dict],
    beam_model_map: np.ndarray,
    mueller_selection: np.ndarray,
    direction_frame: str,
    w_term: bool,
    data_effects: list[str] | None = None,
) -> dict:
    """Check a sky image and choose the function that predicts its visibilities.

    Parameters
    ----------
    sky_image : xarray.Dataset
        XRADIO image with ``SKY`` (``time, frequency, polarization, l, m``) in
        Jy/pixel, one time plane and Stokes planes.
    sky_image_predict : dict or None
        ``predict`` (``"dft"``, the default, or ``"gridded"``) and, for
        ``"gridded"``, ``gridding_kernel_params`` and ``fft_padding``.
    frequency : numpy.ndarray
        ``[n_frequency]`` channel frequencies in Hz.
    polarization : list of str
        Simulated correlations.
    phase_center_ra_dec : numpy.ndarray
        ``[n_time | 1, 2]`` phase centres in radians.
    pointing_ra_dec : numpy.ndarray or None
        ``[n_time | 1, n_antenna | 1, 2]`` directions of the antennas in radians.
    packed_beam_models : list of dict
        From :func:`~astroviper.processing_functions.antenna_beams.jones_beams.pack_beam_models`.
    beam_model_map : numpy.ndarray
        ``[n_antenna]`` index into ``packed_beam_models``.
    mueller_selection : numpy.ndarray
        Mueller elements that the simulation applies.
    direction_frame : {"icrs", "fk5"}
        Frame of the directions of the simulation.
    w_term : bool
        Whether the visibilities have the w term.
    data_effects : list of str or None, optional
        The effects of measured data that they have.

    Returns
    -------
    dict
        ``function`` (``"point_sources"``, ``"dft"`` or ``"gridded"``),
        ``reasons`` (a list of str: why :func:`sky_image_visibilities` does not
        hold and the pixels are point sources), ``reference_direction`` (``[2]``,
        radians) and ``frame`` of the image, the options
        ``gridding_kernel_params`` and ``fft_padding``, ``channels_at_once`` for
        :func:`sky_image_visibilities`, and ``memory`` (bytes that the prediction
        needs beside the image).

    Raises
    ------
    KeyError
        If the image has no ``SKY``.
    ValueError
        For an image or a prediction that is not supported.
    NotImplementedError
        For ``"gridded"`` with other beams or directions than
        :func:`sky_image_visibilities` holds for.
    """
    if "SKY" not in sky_image:
        raise KeyError(f"The sky image has no SKY, only {list(sky_image.data_vars)}.")
    options = {
        "predict": "dft",
        "gridding_kernel_params": None,
        "fft_padding": 1.2,
        **(sky_image_predict or {}),
    }
    predict = options.pop("predict")
    if predict not in SKY_IMAGE_PREDICTIONS:
        raise ValueError(
            f"sky_model_image_predict['predict'] must be one of {SKY_IMAGE_PREDICTIONS}; "
            f"got {predict!r}."
        )
    unknown = sorted(set(options) - {"gridding_kernel_params", "fft_padding"})
    if unknown:
        raise ValueError(f"sky_model_image_predict: unknown keys {unknown}.")
    if predict == "gridded" and w_term:
        raise ValueError(
            'sky_model_image_predict "gridded" has no w term: simulate with '
            'uvw_params={"w_term": False} or use "dft".'
        )
    units = str(sky_image.SKY.attrs.get("units", "Jy/pixel"))
    if units.replace(" ", "").lower() not in ("jy/pixel", "jy/pix"):
        raise ValueError(f"The sky image must be in Jy/pixel, got {units!r}.")
    if sky_image.sizes.get("time") != 1:
        raise ValueError(
            f"The sky image must have one time plane, got {sky_image.sizes.get('time')}."
        )
    stokes_labels(sky_image.polarization.values)
    _image_channel(sky_image, frequency)
    if predict == "gridded":
        for axis in ("l", "m"):
            if not _is_fft_axis(sky_image[axis].values):
                raise ValueError(
                    'sky_model_image_predict "gridded" needs an image with equal '
                    f"steps and {axis} = 0 at pixel {sky_image.sizes[axis] // 2} of its "
                    f"{sky_image.sizes[axis]} pixels along {axis}."
                )

    phase_center = np.asarray(phase_center_ra_dec, dtype=np.float64).reshape(-1, 2)
    reference = image_reference_direction(sky_image)
    if reference is None:
        if _largest_difference(phase_center, phase_center[0]) > _CENTER_ROUNDING:
            raise ValueError(
                "A sky image without coordinate_system_info is at the phase centre, "
                "and the simulation has more than one."
            )
        reference = phase_center[0], direction_frame
    direction, frame = reference

    directions = [phase_center]
    if pointing_ra_dec is not None:
        directions.append(np.asarray(pointing_ra_dec, dtype=np.float64))
    difference = max(_largest_difference(d, direction) for d in directions)
    models = np.unique(beam_model_map)
    rows = polarization_index(polarization)
    if polarization_basis(polarization) == ("R", "L"):
        elements = 5 * rows
    else:
        # Receptors that are turned against north at the source mix Q and U.
        elements = np.add.outer(4 * rows, np.arange(4))
    obstacles = {
        f"the image is in the frame {frame} and the simulation in {direction_frame}": (
            frame != direction_frame
        ),
        f"a phase centre or a pointing is {difference:.1e} rad from the centre of the "
        "image": difference > _CENTER_ROUNDING,
        "the antennas have several beam models": models.size > 1,
        "an aperture model is not symmetric": any(
            packed_beam_models[model]["kind"] == "aperture" for model in models
        ),
        "mueller_selection leaves out an element that is not zero": not np.all(
            np.isin(elements, mueller_selection)
        ),
        f"data_effects has {data_effects}": bool(data_effects),
    }
    reasons = [reason for reason, applies in obstacles.items() if applies]
    if predict == "gridded" and reasons:
        raise NotImplementedError(
            'sky_model_image_predict "gridded" needs one symmetric beam model for all '
            "antennas, which point at the centre of the image, the phase centre, and no "
            "effects of measured data, but "
            f"{' and '.join(reasons)}."
        )
    n_pixel = sky_image.sizes["l"] * sky_image.sizes["m"]
    # A channel takes 16 bytes for each pixel and correlation, and for "dft" the list of
    # the pixels with flux that the kernel makes, or for "gridded" the padded grid and
    # its transform. The turn of north, and later the Stokes planes and the beam of one
    # channel, take 130 bytes for each pixel, and the transform of the gridding kernel
    # up to 100 MiB.
    if predict == "gridded":
        pixel_bytes = rows.size * (32 + 16 * options["fft_padding"] ** 2)
    else:
        pixel_bytes = 24 + rows.size * 32
    channel_bytes = n_pixel * pixel_bytes
    channels_at_once = max(1, int(CHANNEL_BLOCK_BYTES / channel_bytes))
    if reasons:
        memory = 32 * n_pixel + PIXEL_BLOCK_BYTES
    else:
        memory = 130 * n_pixel + min(channels_at_once, len(frequency)) * channel_bytes
        memory += (100 << 20) if predict == "gridded" else 0
    # The check of the pixels takes one byte for each value of the image, and 16 for
    # each pixel.
    memory = max(memory, sky_image.SKY.size + 16 * n_pixel)
    return {
        "function": "point_sources" if reasons else predict,
        "reasons": reasons,
        "reference_direction": direction,
        "frame": frame,
        "channels_at_once": channels_at_once,
        "memory": int(memory),
        **options,
    }


def _largest_difference(ra_dec, direction):
    """Of the coordinates of directions ``[..., 2]`` from those of a direction ``[2]``,
    without whole turns. The right ascension counts at a pole, too: it gives the
    directions of ``l`` and ``m`` there."""
    difference = np.asarray(ra_dec, dtype=np.float64) - direction
    difference[..., 0] -= 2.0 * np.pi * np.round(difference[..., 0] / (2.0 * np.pi))
    return float(np.max(np.abs(difference)))


def _is_fft_axis(coordinate):
    """Whether pixel ``i`` of ``n`` is at ``(i - n // 2)`` steps."""
    n = coordinate.size
    if n < 2:
        return False
    step = (coordinate[-1] - coordinate[0]) / (n - 1)
    error = coordinate - (np.arange(n) - n // 2) * step
    return bool(np.all(np.abs(error) <= 1e-6 * abs(step)))


def _image_channel(sky_image, frequency):
    """``[n_frequency]`` image channel in which every simulated channel lies."""
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        map_visibility_frequencies_to_image,
    )

    if sky_image.sizes["frequency"] == 1:
        return np.zeros(np.size(frequency), dtype=np.int64)
    return map_visibility_frequencies_to_image(frequency, sky_image.frequency.values)


def check_sky_pixels(sky_image: xr.Dataset) -> None:
    """Refuse a sky image with pixels that no visibilities can be made from.

    Parameters
    ----------
    sky_image : xarray.Dataset
        As for :func:`resolve_sky_image_prediction`; it need not be in memory.

    Raises
    ------
    ValueError
        For a pixel that is not finite, or with flux outside the sky.
    """
    if not np.isfinite(sky_image.SKY).all():
        raise ValueError("The sky image has pixels that are not finite.")
    outside = 1.0 - sky_image.l**2 - sky_image.m**2 <= 0.0
    if outside.any() and (outside & (sky_image.SKY != 0.0)).any():
        raise ValueError("The sky image has flux outside the sky (l**2 + m**2 >= 1).")


def check_uv_grid(
    sky_image: xr.Dataset,
    uvw: np.ndarray,
    frequency: np.ndarray,
    gridding_kernel_params: dict | None = None,
    fft_padding: float = 1.2,
) -> None:
    """Refuse options and samples that the prediction ``"gridded"`` has no value for.

    Parameters
    ----------
    sky_image, uvw, frequency, gridding_kernel_params, fft_padding
        As for :func:`sky_image_visibilities`; the image need not be in memory.

    Raises
    ------
    ValueError
        For a kernel or a padding that
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.make_gridding_kernel`
        refuses, an image with fewer pixels than the kernel needs, or samples beyond
        the uv grid
        (:func:`~astroviper.processing_functions.imaging.utils.uv_grid_coverage.uv_grid_limit`).
    """
    from astroviper.processing_functions.imaging.config_check.gridding import (
        check_kernel_padding,
    )
    from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
        make_gridding_kernel,
        resolve_gridding_kernel_params,
    )
    from astroviper.processing_functions.imaging.utils.fft_sizing import (
        padded_grid_size,
    )
    from astroviper.processing_functions.imaging.utils.uv_grid_coverage import (
        uv_extremes,
        uv_grid_coverage,
        uv_grid_limit,
    )

    check_kernel_padding(fft_padding)
    image_size = [sky_image.sizes["l"], sky_image.sizes["m"]]
    support = int(resolve_gridding_kernel_params(gridding_kernel_params)["support"])
    uv_grid = (
        [float(sky_image[axis][1] - sky_image[axis][0]) for axis in ("l", "m")],
        padded_grid_size(image_size, fft_padding),
        support,
    )
    limit = uv_grid_limit(*uv_grid)
    if min(limit) <= 0:
        raise ValueError(
            f'The prediction "gridded" needs more than {image_size} pixels, with '
            f"fft_padding {fft_padding}, for a gridding kernel of {support} cells."
        )
    make_gridding_kernel(gridding_kernel_params, fft_padding)
    # The largest and the smallest u and v lie on the grid at the lowest and at the
    # highest frequency: then every sample does.
    u_min, u_max, v_min, v_max = uv_extremes(uvw)
    extremes = np.array([[[u_min, v_min, 0.0], [u_max, v_max, 0.0]]])
    channels = np.array([np.min(frequency), np.max(frequency)])
    weight = np.ones((1, 2, 2, 1))
    if uv_grid_coverage(extremes, channels, weight, *uv_grid)["n_outside"]:
        longest = np.abs(extremes[0, :, :2]).max(axis=0) * channels[1] / SPEED_OF_LIGHT
        raise ValueError(
            'The prediction "gridded" has samples beyond the uv grid: |u|, |v| reach '
            f"{longest.tolist()} wavelengths, and the grid ends at {limit}. The sky "
            "image needs smaller cells."
        )


def part_point_sources(
    sky_image: xr.Dataset,
    frequency: np.ndarray,
    polarization: list,
    direction_frame: str,
) -> tuple[xr.Dataset, dict]:
    """Part a sky image into its pixels and its listed point sources.

    Parameters
    ----------
    sky_image : xarray.Dataset
        As for :func:`resolve_sky_image_prediction`; not modified.
    frequency : numpy.ndarray
        ``[n_frequency]`` channel frequencies in Hz.
    polarization : list of str
        Simulated correlations, which tell the kind of the receptors.
    direction_frame : {"icrs", "fk5"}
        Frame of the directions of the simulation.

    Returns
    -------
    sky_image : xarray.Dataset
        The image without the sources in its pixels: a new dataset, or the given one if
        its pixels do not hold them.
    point_sources : dict
        ``point_source_flux``, ``[n_source, 1, n_frequency, 4]`` in Jy in the four
        correlations, and ``point_source_ra_dec``, ``[1, n_source, 2]`` in radians, for
        :func:`~astroviper.processing_functions.simulation.calculate_visibilities.calculate_visibilities`.
        Empty for an image without a list.
    """
    from astropy.coordinates import SkyCoord

    from astroviper.processing_functions.coordinates.coordinate_transforms import (
        sin_project,
    )
    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        select_transform_matrix,
    )
    from astroviper.processing_functions.visibility_prediction.point_source_list import (
        data_group_of_point_sources,
        nearest_pixels,
        pixels_hold_point_sources,
        point_sources_of_channel,
    )

    data_group = data_group_of_point_sources(sky_image)
    if data_group is None:
        return sky_image, {}
    used, channel = np.unique(_image_channel(sky_image, frequency), return_inverse=True)
    of_channels = [
        point_sources_of_channel(sky_image, (0, i), data_group) for i in used
    ]
    direction, frame = image_reference_direction(sky_image)
    if pixels_hold_point_sources(sky_image, data_group):
        sky = sky_image.SKY.transpose("time", "frequency", "polarization", "l", "m")
        sky = sky.copy(deep=True)
        stokes = [STOKES.index(x) for x in stokes_labels(sky.polarization.values)]
        for i, sources in zip(used, of_channels, strict=True):
            pixels, _ = nearest_pixels(
                sky.l.values, sky.m.values, sin_project(direction, sources.ra_dec)
            )
            np.subtract.at(
                sky.values[0, i], (slice(None), *pixels.T), sources.flux[:, stokes].T
            )
        sky_image = sky_image.assign(SKY=sky)

    # Each source once, also if the channels have other sources.
    ra_dec, source = np.unique(
        np.concatenate([sources.ra_dec for sources in of_channels]),
        axis=0,
        return_inverse=True,
    )
    in_stokes = np.zeros((len(ra_dec), len(used), len(STOKES)))
    np.add.at(
        in_stokes,
        (
            source.ravel(),
            np.repeat(np.arange(len(used)), [len(s.flux) for s in of_channels]),
        ),
        np.concatenate([sources.flux for sources in of_channels]),
    )
    basis = "circular" if polarization_basis(polarization) == ("R", "L") else "linear"
    matrix, _, _ = select_transform_matrix(frozenset(STOKES), basis)
    if frame != direction_frame:
        converted = SkyCoord(*ra_dec.T, unit="rad", frame=frame)
        converted = converted.transform_to(direction_frame)
        ra_dec = np.stack([converted.ra.rad, converted.dec.rad], axis=-1)
    return sky_image, {
        "point_source_flux": (in_stokes[:, channel] @ matrix.T)[:, None],
        "point_source_ra_dec": ra_dec[None],
    }


def _sky_planes(sky_image):
    """``[n_channel, n_stokes, n_l, n_m]`` of a sky image, and ``n[n_l, n_m]``."""
    check_sky_pixels(sky_image)
    planes = (
        sky_image["SKY"]
        .isel(time=0)
        .transpose("frequency", "polarization", "l", "m")
        .values
    )
    l, m = sky_image.l.values, sky_image.m.values  # noqa: E741
    n_squared = 1.0 - l[:, None] ** 2 - m[None, :] ** 2
    return planes, np.sqrt(np.maximum(n_squared, 0.0))


def sky_image_point_sources(
    sky_image: xr.Dataset,
    reference_direction: np.ndarray,
    frame: str,
    direction_frame: str,
    frequency: np.ndarray,
    polarization: list,
    n_phase_center: int = 1,
    block_bytes: int = PIXEL_BLOCK_BYTES,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """The pixels of a sky image as point sources, block by block.

    Gives the arrays of the image to
    :func:`~astroviper.processing_functions.visibility_prediction.image_point_sources.image_point_sources`.

    Parameters
    ----------
    sky_image : xarray.Dataset
        As for :func:`resolve_sky_image_prediction`. Every channel takes the image
        channel in which it lies, and an image of one channel holds for all.
    frequency : numpy.ndarray
        ``[n_frequency]`` channel frequencies in Hz.
    reference_direction, frame, direction_frame, polarization, n_phase_center, block_bytes
        As for that function.

    Returns
    -------
    iterator
        Blocks of point sources, ``(flux, ra_dec)`` of that function.

    Raises
    ------
    ValueError
        For an image that :func:`check_sky_pixels` refuses.
    """
    planes, _ = _sky_planes(sky_image)
    return image_point_sources(
        planes,
        sky_image.polarization.values,
        sky_image.l.values,
        sky_image.m.values,
        reference_direction,
        polarization,
        _image_channel(sky_image, frequency),
        frame=frame,
        direction_frame=direction_frame,
        n_phase_center=n_phase_center,
        block_bytes=block_bytes,
    )


def sky_image_visibilities(
    sky_image: xr.Dataset,
    uvw: np.ndarray,
    frequency: np.ndarray,
    polarization: list,
    reference_direction: np.ndarray,
    primary_beam: Callable[[np.ndarray], np.ndarray] | None = None,
    predict: str = "dft",
    gridding_kernel_params: dict | None = None,
    fft_padding: float = 1.2,
    channels_at_once: int | None = None,
    processing_function_threads: int = 1,
    fft_backend: str = "scipy",
    *,
    kernels: str | dict | None = None,
) -> np.ndarray:
    """Visibilities of a sky image centred at the phase centre, through one power beam.

    Parameters
    ----------
    sky_image : xarray.Dataset
        As for :func:`resolve_sky_image_prediction`. Every channel takes the image
        channel in which it lies, and an image of one channel holds for all. A
        Stokes plane that the image does not have is zero. Q and U refer to north
        at each pixel.
    uvw : numpy.ndarray
        ``[n_time, n_baseline, 3]`` baseline coordinates in metres (w already
        zero when the simulation has no w term).
    frequency : numpy.ndarray
        ``[n_frequency]`` channel frequencies in Hz.
    polarization : list of str
        Simulated correlations, in the order of the output axis.
    reference_direction : numpy.ndarray
        ``[2]`` right ascension and declination of ``l = m = 0``, the phase
        centre, in radians.
    primary_beam : callable, optional
        Gives the power primary beam ``[n_channel, n_l, n_m]`` on the image grid at
        the frequencies ``[n_channel]`` (Hz) of some of the channels. ``None``: the
        image is already the apparent sky.
    predict : {"dft", "gridded"}, optional
        Exact direct Fourier transform over the non-zero pixels, or FFT and
        degridding with ``gridding_kernel_params`` (no w term), where
        :func:`check_uv_grid` allows it.
    gridding_kernel_params : dict, optional
        Kernel of ``predict="gridded"`` (see
        :func:`~astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term.resolve_gridding_kernel_params`).
    fft_padding : float, optional
        FFT padding of ``predict="gridded"``.
    channels_at_once : int, optional
        Channels that are predicted together, which limits the memory. ``None``: all.
    processing_function_threads : int, optional
        Threads of the prediction kernels.
    fft_backend : {"numpy", "scipy", "pyfftw"}, default "scipy"
        FFT library of ``predict="gridded"``.
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.

    Returns
    -------
    numpy.ndarray
        ``complex128`` ``[n_time, n_baseline, n_frequency, n_polarization]``.

    Raises
    ------
    ValueError
        For an unknown ``predict``, a primary beam of the wrong shape, or an image
        that :func:`check_sky_pixels` or :func:`check_uv_grid` refuses.
    """
    from astroviper.processing_functions.image_analysis.transform_polarization_basis import (
        select_transform_matrix,
    )

    if predict not in SKY_IMAGE_PREDICTIONS:
        raise ValueError(
            f"predict must be one of {SKY_IMAGE_PREDICTIONS}; got {predict!r}."
        )
    frequency = np.asarray(frequency, dtype=np.float64)
    polarization = [str(p) for p in polarization]
    basis = "circular" if polarization_basis(polarization) == ("R", "L") else "linear"
    if predict == "gridded":
        check_uv_grid(sky_image, uvw, frequency, gridding_kernel_params, fft_padding)

    image_planes, n = _sky_planes(sky_image)
    channel = _image_channel(sky_image, frequency)
    available = stokes_labels(sky_image.polarization.values)
    if set(polarization_index(polarization).tolist()) <= {0, 3}:
        stokes = ["I", "V"] if basis == "circular" else ["I", "Q"]
    else:
        stokes = list(STOKES)
    matrix, _, correlations = select_transform_matrix(frozenset(stokes), basis)
    matrix = matrix[[correlations.index(p) for p in polarization]]
    has_linear = "Q" in stokes and bool({"Q", "U"} & set(available))
    if has_linear:
        turn = 2.0 * turn_of_north(
            sky_image.l.values, sky_image.m.values, reference_direction
        )
        cos_turn, sin_turn = np.cos(turn), np.sin(turn)
        del turn

    def apparent_planes(i_channel):
        """``[n_stokes, n_l, n_m]`` Stokes planes of a channel through the power beam,
        as the imager takes them."""
        given = dict(zip(available, image_planes[channel[i_channel]], strict=True))
        if has_linear:
            q, u = given.get("Q", 0.0), given.get("U", 0.0)
            given["Q"] = q * cos_turn + u * sin_turn
            given["U"] = u * cos_turn - q * sin_turn
        planes = np.empty((len(stokes), *n.shape))
        for plane, label in zip(planes, stokes, strict=True):
            plane[...] = given.get(label, 0.0)
        if primary_beam is not None:
            beam = np.asarray(primary_beam(frequency[[i_channel]]), dtype=np.float64)
            if beam.shape != (1, *n.shape):
                raise ValueError(
                    "primary_beam must give the shape (n_channel, n_l, n_m) = "
                    f"{(1, *n.shape)}; got {beam.shape}."
                )
            planes *= beam
        if predict == "dft":
            # The gridder "direct_fourier_transform" divides a model by n.
            planes *= n
        return planes

    def correlation_image(channels):
        """Image of the correlations in some of the channels, for the imager."""
        shape = 1, len(channels), len(polarization), *n.shape
        sky = np.empty(shape, dtype=matrix.dtype)
        for i, i_channel in enumerate(channels):
            np.einsum("ps,slm->plm", matrix, apparent_planes(i_channel), out=sky[0, i])
        return xr.Dataset(
            {"SKY": (("time", "frequency", "polarization", "l", "m"), sky)},
            coords={
                "time": [0],
                "frequency": frequency[channels],
                "polarization": polarization,
                "l": sky_image.l.values,
                "m": sky_image.m.values,
            },
            attrs={"type": "image_dataset", "data_groups": {"model": {"sky": "SKY"}}},
        )

    visibility = np.zeros(
        (*uvw.shape[:2], frequency.size, len(polarization)), dtype=np.complex128
    )
    step = channels_at_once or frequency.size
    for start in range(0, frequency.size, step):
        channels = np.arange(start, min(start + step, frequency.size))
        visibility[:, :, channels] = _predict(
            correlation_image(channels),
            uvw,
            predict,
            gridding_kernel_params,
            fft_padding,
            processing_function_threads,
            fft_backend,
            kernels=kernels,
        )
    return visibility


def _predict(
    img_xds,
    uvw,
    predict,
    gridding_kernel_params,
    fft_padding,
    processing_function_threads,
    fft_backend,
    *,
    kernels: str | dict | None = None,
):
    """Visibilities of an image of the correlations, with the imager's functions.

    Parameters
    ----------
    kernels : str, dict or None, optional
        Implementations of the compute kernels, as the distributed applications
        take them (see :mod:`astroviper._kernels`); ``None`` calls the reference.
    """
    from astroviper.processing_functions.imaging.residual_update.make_visibility_grid import (
        get_visibility_grid_single_field,
    )
    from astroviper.processing_functions.imaging.utils.frequency_mapping import (
        get_frequency_map,
    )
    from astroviper.utils.data_group_tools import modify_data_groups_xds

    n_time, n_baseline = uvw.shape[:2]
    frequency, polarization = img_xds.frequency.values, img_xds.polarization.values
    ms_xds = xr.Dataset(
        {
            "VISIBILITY": (
                ("time", "baseline_id", "frequency", "polarization"),
                np.zeros(
                    (n_time, n_baseline, frequency.size, polarization.size),
                    np.complex128,
                ),
            ),
            "UVW": (
                ("time", "baseline_id", "uvw_label"),
                np.ascontiguousarray(uvw, dtype=np.float64),
            ),
        },
        coords={
            "time": np.arange(n_time),
            "baseline_id": np.arange(n_baseline),
            "frequency": frequency,
            "polarization": polarization,
            "uvw_label": ["u", "v", "w"],
        },
    )
    ms_xds.attrs["data_groups"] = {}
    modify_data_groups_xds(
        ms_xds,
        data_group_out_name="base",
        data_group_out={"correlated_data": "VISIBILITY", "uvw": "UVW"},
        description="Sky image prediction samples.",
    )

    if predict == "dft":
        get_visibility_grid_single_field(
            ms_xds,
            None,
            img_xds,
            ms_data_group_in_name="base",
            ms_data_group_out_name="model",
            image_data_group_in_name="model",
            processing_function_threads=processing_function_threads,
            gridder="direct_fourier_transform",
            frequency_map=get_frequency_map(img_xds, ms_xds),
            kernels=kernels,
        )
    else:
        from astroviper.processing_functions.imaging.gridding_convolution_functions.anti_alias_term import (
            make_gridding_kernel,
        )
        from astroviper.processing_functions.imaging.normalization.normalize_image import (
            fft_norm_img_xds,
        )

        kernel = make_gridding_kernel(gridding_kernel_params, fft_padding)
        l, m = img_xds.l.values, img_xds.m.values  # noqa: E741
        image_params = {
            "image_size": [l.size, m.size],
            "cell_size": np.array([l[1] - l[0], m[1] - m[0]]),
            "fft_padding": fft_padding,
        }
        fft_norm_img_xds(
            img_xds,
            image_params=image_params,
            image_data_group_in_name="model",
            image_data_group_out_name="model",
            image_data_group_out_modified={"visibility": "VISIBILITY_MODEL"},
            image_data_variables_keep=["sky"],
            processing_function_threads=processing_function_threads,
            complex_dtype=np.complex128,
            gcf_xds=kernel,
            fft_backend=fft_backend,
            kernels=kernels,
        )
        get_visibility_grid_single_field(
            ms_xds,
            kernel,
            img_xds,
            ms_data_group_in_name="base",
            ms_data_group_out_name="model",
            ms_data_group_out_modified={"correlated_data": "VISIBILITY_MODEL"},
            image_data_group_in_name="model",
            fft_padding=fft_padding,
            processing_function_threads=processing_function_threads,
            gridder="anti_alias",
            frequency_map=get_frequency_map(img_xds, ms_xds),
            kernels=kernels,
        )
    return ms_xds["VISIBILITY_MODEL"].values
