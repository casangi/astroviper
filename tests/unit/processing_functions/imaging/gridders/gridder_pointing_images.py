"""A gridder for the tests: the image of each pointing, times the round beam, by a sum.

It is the reference for the gridders that apply the beam in the uv plane. A test puts it
into the registry with ``monkeypatch.setitem(GRIDDERS, name, GridderPointingImages)``.
"""

import numpy as np

from astroviper.processing_functions.antenna_beams.jones_beams import receptor_rotation
from astroviper.processing_functions.coordinates.observation_geometry import (
    baseline_antennas,
)
from astroviper.processing_functions.imaging.gridders.direct_fourier_transform.gridder_direct_fourier_transform import (
    GridderDirectFourierTransform,
)
from astroviper.utils.polarization_labels import polarization_index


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
        frequency = ms_xds.frequency.values
        image_frequency = img_xds.frequency.values
        radius = gcf_xds.radius.values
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
        lm = np.stack(np.meshgrid(img_xds.l, img_xds.m, indexing="ij"), axis=-1)
        lmn = np.concatenate([lm, np.sqrt(1.0 - np.sum(lm**2, -1, keepdims=True))], -1)

        for time, baseline, i in np.ndindex(visibility.shape[:3]):
            weight = weights[time, baseline, i]
            if not np.all(weight > 0) or not np.all(np.isfinite(uvw[time, baseline])):
                continue
            pair, channel = antennas[baseline], frequency_map[i]
            pointing = geometry.POINTING_LM.values[time, pair].mean(axis=0)
            pointing = np.append(pointing, np.sqrt(1.0 - pointing @ pointing))
            distance = np.linalg.norm(np.cross(lmn, pointing), axis=-1)
            beam = np.interp(
                distance * frequency[i] / image_frequency[channel],
                radius,
                gcf_xds.ROUND_BEAM.values[channel],
                right=0.0,
            )
            center = geometry.PHASE_CENTER_LM.values[time]
            center = np.append(center, np.sqrt(1.0 - center @ center))
            path = (lm - center[:2]) @ uvw[time, baseline, :2]
            path += uvw[time, baseline, 2] * (lmn @ center - 1.0)
            fringe = np.exp(-2j * np.pi * path * frequency[i] / 299792458.0)
            data = np.zeros(4, complex)
            data[order] = visibility[time, baseline, i]
            data = (
                turn[time, pair[0]] @ data.reshape(2, 2) @ turn[time, pair[1]].conj().T
            )
            image = (weight[0] * beam * fringe)[None] * data.ravel()[order][
                :, None, None
            ]
            plane = (time_map[time], channel, polarization_map)
            grid[plane] += image if np.iscomplexobj(grid) else image.real
            normalization[plane] += weight

    @staticmethod
    def degrid(*args, **kwargs):
        raise NotImplementedError("GridderPointingImages has no degridder.")
