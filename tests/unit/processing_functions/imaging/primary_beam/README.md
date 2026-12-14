# Primary-beam regression tests

Continuum imaging uses the same primary-beam evaluator as cube imaging. The
ALMA/ACA and VLA/EVLA tests compare the per-channel MVC beam and the MFS
reference-frequency beam with the cube at matching coordinates, in single and
double precision. The VLA test also checks separated frequency bands, the
radial cutoff and reordered channel chunks.

These comparisons test that all three paths use the shared prescription, not
that AstroVIPER reproduces CASA's beam samples. The component test
[`test_single_channel_imaging_consistency.py`](../../../../component/test_single_channel_imaging_consistency.py)
also checks the obscured Airy response at the simulated source positions and
compares the beams published by cube and MFS.
