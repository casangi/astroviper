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

- The cube imaging loop owns one small setup entry per distinct PSF plane.
  It fits the PSF width (unless supplied) and transforms the fixed scale
  profiles once. A heuristic that updates the PSF in place must clear
  `setup_deconvolve_params["_asp_scale_setup"]` (the dictionary's `clear()`)
  before the next model update. That update repopulates it from the current
  PSF. Set the entry to `None` instead to recompute without retaining anything;
  assign a fresh `{}` to enable reuse again. This is internal loop state,
  not an imaging parameter. Cache entries assume an unchanged PSF until cleared;
  they do not retain masks, the padded PSF spectrum or residual-derived data.
  Without the loop-owned cache, the native cleaner computes its setup afresh.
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

- The spatial planes of the residual must be contiguous. The stride between
  Taylor terms can be larger than one plane, so that one polarization can be a
  view of the image.
- `prepare_restoration` gives the residual that the restore adds to the model.
