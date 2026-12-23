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
- **Beams** come from `processing_functions/antenna_beams/`. The kernel
  evaluates `symmetric_beam_response` in C++; a test compares the two.
- **uvw** is `position of antenna 1 - position of antenna 2`, as in Measurement
  Set v4.
- **Noise** depends on the absolute time and channel, not on the task, so the
  division into tasks does not change the output.
- **Telescopes** are in `telescope_layout.py`: antenna positions, dish
  diameters and the position of the array.
