"""A gridder for the tests: the image of each pointing, times the round beam, by a sum.

It is the reference for the gridders that apply the beam in the uv plane. A test puts it
into the registry with ``monkeypatch.setitem(GRIDDERS, name, GridderPointingImages)``.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from astroviper.processing_functions.antenna_beams.jones_beams import receptor_rotation
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.gridder_direct_fourier_transform import (
    GridderDirectFourierTransform,
)
from astroviper.utils.polarization_labels import polarization_index


def _directions(lm):
    """The unit vectors ``[..., 3]`` of direction cosines ``[..., 2]``."""
    n = np.sqrt(1.0 - np.sum(np.square(lm), axis=-1, keepdims=True))
    return np.concatenate([lm, n], axis=-1)


class GridderPointingImages(GridderDirectFourierTransform):
    """Direct Fourier transform with a round beam for each visibility.

    It reads ``ROUND_BEAM`` ``(frequency, radius)`` of ``gcf_xds`` and the child
    ``tangent_plane_geometry_xds`` of the Measurement Set. The image has no factor ``n``.
    ``grid_uv_sampling`` makes the PSF of the weights, without a beam.
    """

    name = "pointing_images"
    gcf_terms = ("round_beam",)
    applies_beam = True
    n_power = 0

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
        kernels=None,
        fft_backend="scipy",
    ):
        group = ms_xds.attrs["data_groups"][ms_data_group_in_name]
        visibility = ms_xds[group["correlated_data"]].values
        uvw = ms_xds[group["uvw"]].values
        geometry = ms_xds["tangent_plane_geometry_xds"]
        pointing_lm = geometry.POINTING_LM.values
        phase_center_lm = geometry.PHASE_CENTER_LM.values
        frequency = ms_xds.frequency.values
        image_frequency = img_xds.frequency.values
        radius, round_beam = gcf_xds.radius.values, gcf_xds.ROUND_BEAM.values
        antennas = np.stack(baseline_antennas(ms_xds), axis=-1)
        order = polarization_index(ms_xds.polarization.values)
        circular = geometry.attrs["circular_receptors"]
        # From the data to the axes of the tangent plane. XX and YY alone cannot turn.
        turn = np.broadcast_to(np.eye(2), (*geometry.RECEPTOR_ANGLE.shape, 2, 2))
        if circular or len(order) == 4:
            basis = ("R", "L") if circular else ("X", "Y")
            to_axes = receptor_rotation(geometry.RECEPTOR_ANGLE.values, basis)
            to_data = receptor_rotation(geometry.CORRECTED_ANGLE.values, basis)
            turn = to_axes.conj().swapaxes(-1, -2) @ to_data
        shape = img_xds.l.size, img_xds.m.size
        lmn = _directions(
            np.stack(np.meshgrid(img_xds.l, img_xds.m, indexing="ij"), axis=-1)
        ).reshape(-1, 3)

        def sums_over_baselines(index):
            """The image and the sum of the weights of one time and channel of the data."""
            time, i = index
            channel = frequency_map[i]
            center = _directions(phase_center_lm[time])
            is_used = np.all(weights[time, :, i] > 0, axis=-1)
            is_used &= np.all(np.isfinite(uvw[time]), axis=-1)
            baselines = np.flatnonzero(is_used)
            image_sum, weight_sum = 0.0, 0.0
            # Arrays of baselines times pixels: at most 2**20 elements.
            n_block = 1 + baselines.size * len(lmn) // 2**20
            for block in np.array_split(baselines, n_block):
                antenna1, antenna2 = antennas[block].T
                pointing = _directions(
                    0.5 * (pointing_lm[time, antenna1] + pointing_lm[time, antenna2])
                )
                # The sine of the angle, from the chord between two unit vectors.
                chord = sum(
                    (axis - component[:, None]) ** 2
                    for axis, component in zip(lmn.T, pointing.T, strict=True)
                )
                distance = np.sqrt(chord * (1.0 - 0.25 * chord))
                beam = np.interp(
                    distance * frequency[i] / image_frequency[channel],
                    radius,
                    round_beam[channel],
                    right=0.0,
                )
                path = uvw[time, block, :2] @ (lmn - center)[:, :2].T
                path += uvw[time, block, 2:] * (lmn @ center - 1.0)
                fringe = np.exp(-2j * np.pi * path * frequency[i] / 299792458.0)
                data = np.zeros((block.size, 4), complex)
                data[:, order] = visibility[time, block, i]
                data = turn[time, antenna1] @ data.reshape(-1, 2, 2)
                data = data @ turn[time, antenna2].conj().swapaxes(-1, -2)
                weight = weights[time, block, i]
                image = data.reshape(-1, 4)[:, order].T @ (
                    weight[:, :1] * beam * fringe
                )
                image_sum = image_sum + image.reshape(-1, *shape)
                weight_sum = weight_sum + weight.sum(axis=0)
            return image_sum, weight_sum

        integrations = list(np.ndindex(visibility.shape[0], frequency.size))
        with ThreadPoolExecutor(max(1, processing_function_threads)) as pool:
            sums = pool.map(sums_over_baselines, integrations)
            for (time, i), (image, weight) in zip(integrations, sums, strict=True):
                plane = (time_map[time], frequency_map[i], polarization_map)
                grid[plane] += image if np.iscomplexobj(grid) else image.real
                normalization[plane] += weight

    @staticmethod
    def degrid(*args, **kwargs):
        raise NotImplementedError("GridderPointingImages has no degridder.")
