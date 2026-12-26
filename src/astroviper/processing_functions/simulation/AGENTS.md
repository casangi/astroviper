# Simulation

`simulate_processing_set` calculates visibilities from a sky model. It has no
input data. The application creates an empty Measurement Set v4, and each task
fills its part of `time` and `frequency`.

- **Sequence of a task:** uvw, beams, visibilities, noise
  (`simulate_processing_set.py`).
- **Sky:** a list of components (`sky_components.py`) or an image
  (`sky_image_visibilities.py`). A component kind has a visibility function and
  a brightness function in one module, and a flux profile in
  `component_pixel_flux.py`; add a new kind to the table in `sky_components.py`.
- **Image of the components** (`sky_model_image`): a pixel is the integral of the
  brightness over it, in the projection of the visibilities. A test compares the
  Fourier transform of the image of each kind with its visibility. The images
  come from the flux profiles; the brightness functions (`*_image`) are for
  comparisons and plots. A pixel holds the flux of a point source up to half a cell
  beside its place. The image that the application writes therefore also lists the
  exact places (`drawn_point_sources`, `visibility_prediction/point_source_list.py`);
  a simulation from this image and the reports of the imagers use them. The attribute
  `pixels_hold_integrals` of its `SKY` tells the reports that a pixel smooths extended
  components. A simulation from this image does not take this smoothing out.
- **Visibilities:** the direct sum is `add_point_source_visibilities` in
  `processing_functions/visibility_prediction/`. Its C++ kernel
  `visibility_kernel_cpp` and its NumPy version in `point_source_visibilities.py`
  give the same result. The NumPy version is the reference of the tests.
  `_kernels/fast/vis` and `_kernels/gpu/vis.py` (`kernels="vis=fast"` and
  `"vis=gpu"`) have the same equation. Change all of them together. The extended
  components are here: `calculate_visibilities.py` multiplies the visibility of a
  point source by that of the profile. It sums each group of points and each
  component in an array of its own: the order of the additions gives the last bits.
- **Measured data** (`data_effects`, `measured_visibilities.py`): an array that moves
  with the Earth, the mean over a channel or the smoothing of channels, and the mean over
  an integration, in which the baselines and the antennas turn and the antennas can move.
  A visibility is then a weighted sum of exact ones, at places in the channel, or in it and
  its neighbours, and at moments of the integration. Do not use the faster means of the
  imagers here (`visibility_prediction/data_effects.py`): they are approximations that this
  data must be able to test. The driver resolves the parameter once for the whole
  observation, so that the chunks do not change the result.
- **Known sources:** the imager takes strong sources outside of the image out of
  the data before it starts (`subtract_sky_components.py`). Their visibilities are
  those of `calculate_visibilities`; the geometry, the beams and their defaults
  are those of the imager. The listed point sources of an image
  (`visibility_prediction/point_source_list.py`) can be known sources of the next
  run: `sky_components_from_point_source_list`.
- **Beams** come from `processing_functions/antenna_beams/`. The kernel compiles
  `beam_model_cpp`, the C++ version of `sample_jones`, which the images of
  `make_jones_beam` use too; tests compare it with the Python function.
- **Orientation:** a beam is fixed to its antenna. Each antenna has its own
  parallactic angle, elevation and receptor angle, and a source goes to the
  axes of the antenna (l to increasing azimuth, m to increasing elevation)
  before the beam is evaluated. The azimuth axis is the vertical at the antenna,
  or at the array for telescopes that are built so (`parallactic_angle_site`). An
  equatorial mount turns about the axis of the Earth.
  The data are corrected for the angle of the receptors at the phase centre. Q
  and U of the sky refer to north at the source.
- **Known truth:** `exact_interferometer.py` in the tests makes the
  visibilities from vectors and integrals, without a function or a formula of
  this package. A change of the geometry, the polarization or the effects of measured
  data must agree with it.
- **uvw** is `position of antenna 1 - position of antenna 2`, as in Measurement
  Set v4.
- **Noise** depends on the absolute time and channel, not on the task, so the
  division into tasks does not change the output.
- **Telescopes** are in `telescope_layout.py`: antenna positions and dish
  diameters. The position of the array is in `coordinates/observatories.py`.
