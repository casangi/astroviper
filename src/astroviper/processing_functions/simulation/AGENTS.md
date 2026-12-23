# Simulation

`simulate_processing_set` calculates visibilities from a sky model. It has no
input data. The application creates an empty Measurement Set v4, and each task
fills its part of `time` and `frequency`.

- **Sequence of a task:** uvw, beams, visibilities, noise
  (`simulate_processing_set.py`).
- **Sky:** a list of components (`sky_components.py`) or an image
  (`sky_image_visibilities.py`). A component kind has a visibility function and
  an image function in one module; add a new kind to the table in
  `sky_components.py`.
- **Visibilities:** the C++ kernel `visibility_kernel_cpp` and the NumPy version
  in `calculate_visibilities.py` give the same result. The NumPy version is the
  reference of the tests. Change both together.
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
  this package. A change of the geometry or the polarization must agree with it.
- **uvw** is `position of antenna 1 - position of antenna 2`, as in Measurement
  Set v4.
- **Noise** depends on the absolute time and channel, not on the task, so the
  division into tasks does not change the output.
- **Telescopes** are in `telescope_layout.py`: antenna positions, dish
  diameters and the position of the array.
