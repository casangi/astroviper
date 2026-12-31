# Deconvolvers

| Name | Base class | Model | Image |
| --- | --- | --- | --- |
| `hogbom` | `DeconvolverPixels` | Pixels; one thread per plane | Cube, continuum with one Taylor term |
| `hogbom_many_threads` | `DeconvolverPixels` | Pixels; all threads in one plane | Cube |
| `asp` | `DeconvolverPixels` | Gaussian components of adaptive scale | Cube, continuum with one Taylor term |
| `mtmfs` | `DeconvolverTaylorTerms` | Taylor terms on fixed scales | Continuum with two to four Taylor terms |

There are two families because the algorithms work on different data.
`DeconvolverPixels.deconvolve` gets cubes of independent planes.
`DeconvolverTaylorTerms.deconvolve` gets the image dataset, because the Taylor
terms of one image are solved together. All results have the same form.

## Add a deconvolver

1. Derive from the family that has the correct input. Set the constants:
   `imaging_kinds`, `n_taylor_terms_range`, `own_controls` and those for the
   options (`records_iteration_history`, `subtracts_double_size_psf`,
   `peak_residual_can_rise`). The configuration checks read them.
2. Add the class to `deconvolver_registry.py`.
3. Change the residual and the model in place. Do not copy a cube.
4. Read `threshold_per_cycle` and `max_iter_per_cycle_updated` for each plane,
   and return a stop code for each plane.

## Shared parts

- `include/plane_stop_test.hpp` has the divergence test of all kernels. Its limits
  depend on the loop gain. The components of Asp can increase the peak of a
  healthy residual, so Asp has no limit on the peak.
- `processing_functions/include/fft.hpp` has the FFTs.

## Asp

- Cube model updates receive a task-local `static_xds`, separate from imaging
  controls and from the image that is written. `ASP_PSF_WIDTH`, `ASP_SCALE_COUNT`
  and `ASP_SCALE_SIZE` describe the basis per PSF plane. `ASP_SCALE_SPECTRUM_X`
  and `ASP_SCALE_SPECTRUM_Y` hold its separable spectra for nonzero scales.
  Polarizations with the same PSF share the basis. The delta needs no FFT.
- MFS and MVC append nodes carry the same basis in the continuum `static_xds`.
  Its singleton `asp_frequency` represents the effective Taylor-zero PSF, not
  the individual visibility channels. Later appends return only a rebuilt
  basis to the driver; cache hits borrow the spectra read-only. The next
  append can therefore run on a different worker.
- Pass `None` to recompute without retaining anything, or an empty dataset to
  build and reuse the basis. If flagging changes the PSF, invalidate before
  the next update (e.g. `del static_xds["ASP_PSF_WIDTH"]`); deleting any
  basis variable rebuilds the group without dropping unrelated variables.
  A changed layout, backend or scale control also invalidates the group.
  Masks, padded PSF spectra and residual-dependent products stay per-update.
- Each component is a Gaussian. Its amplitude, scale and position are fitted
  with L-BFGS (`include/asp_lbfgs.hpp`, exposed as `aspclean.lbfgs_minimize`).
- Convolutions are linear. A component near an edge has no response at the
  opposite edge.
- `asp_min_mask_coverage` is the smallest part of the flux of a component that
  must be inside the mask.
- `asp_residual_components` starts a model update with components that have the
  shape of the residual (Ma, Zhang and Zhang 2026). `asp_scale_significance`
  also cleans smooth emission below the threshold that is significant at its
  scale. The imager sets the two on; `AspOptions` in `include/asp_clean.hpp`
  has them off.
- `src/asp_clean.cpp` lists where the algorithm is different from CASA's
  `AspMatrixCleaner` and why.

## MT-MFS

- MFS and MVC keep the per-scale Taylor Hessians, inverses and condition
  numbers per time/polarization in the append's `static_xds`. The cropped
  PSF responses have one patch per Taylor order `t+q` and unordered spatial
  scale pair: different Taylor pairs of the same order share an inverse FFT. They
  are kept only up to 4 MiB across all planes; above that, reuse only the
  matrices. Full-image spectra, masks, residuals and search state stay local
  to a single update.
- Pass an empty dataset to build, or `None` to recompute without persistence.
  Removing any retained variable or changing the validated PSF/scale key
  invalidates the group. Only rebuilt variables travel back to the driver.
  MT-MFS is a continuum deconvolver; the cube does not use this setup.

- The spatial planes of the residual must be contiguous. The stride between
  Taylor terms can be larger than one plane, so that one polarization can be a
  view of the image.
- `prepare_restoration` gives the residual that the restore adds to the model.
