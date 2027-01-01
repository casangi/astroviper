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
   `peak_residual_can_rise`). The configuration checks read them. The memory
   estimate of a task and the check of an image with beam models read
   `changes_one_pixel_per_iteration`.
2. Add the class to `deconvolver_registry.py`.
3. Change the residual and the model in place. Do not copy a cube.
4. Read `threshold_per_cycle` and `max_iter_per_cycle_updated` for each plane,
   and return a stop code for each plane.
5. Add the memory that it needs beside the images to `deconvolver_bytes.py`.

## Shared parts

- `include/plane_stop_test.hpp` has the divergence test of all kernels. Its limits
  depend on the loop gain. The components of Asp can increase the peak of a
  healthy residual, so Asp has no limit on the peak.
- `include/clean_mask.hpp` has the mask that a caller gives: one byte for each
  pixel (bool), or numbers of the type of the image. No kernel copies it, except
  where it shares memory with the residual or the model.
- `processing_functions/include/fft.hpp` and `fft_passes.hpp` have the FFTs.

## Memory

The deconvolvers have the largest arrays of an imaging run. Keep them small:

- The masks of the scales are bits, one byte for each pixel for all scales.
- A search needs only the box around the mask. Its arrays have the size of this
  box, and those of MT-MFS have only the pixels at which a component of their scale
  may be found.
- Planes with one PSF share the spectra of this PSF (`PsfSpectra` in
  `aspclean/include/asp_storage.hpp`).
- Each plane that `asp` cleans has work arrays of its own. `n_planes_at_once`
  limits the number of these planes (`include/planes_at_once.hpp`), and the threads
  that are left go to their FFTs. The result must not depend on it. `hogbom` has
  no such arrays: fewer planes at once only take longer.
- A sum over an image is in the order of its rows. An array is not necessary for
  that: `irfft_rows_in_order` gives the rows in their order.
- malloc can keep arrays that are freed, those of the steps before the kernel too.
  A kernel gives this memory back before it takes large arrays
  (`give_back_free_memory` in `processing_functions/include/work_buffer.hpp`).
- `deconvolver_bytes` tells a caller the largest memory of a model update, and
  `auto_mask_bytes` (`image_analysis/make_auto_mask.py`) that of the automatic mask
  before it. When an array changes, change the formula too. The tests compare both
  with measured peaks.

## Asp

- Each component is a Gaussian. Its amplitude, scale and position are fitted
  with L-BFGS (`include/asp_lbfgs.hpp`, exposed as `aspclean.lbfgs_minimize`).
- Convolutions are linear. A component near an edge has no response at the
  opposite edge.
- A search keeps the spectrum of the residual beside its products with the scales
  (`work_`, 16 bytes for each pixel), so one transform of the residual is enough
  for all scales. The fits and the updates use the same array.
- `asp_min_mask_coverage` is the smallest part of the flux of a component that
  must be inside the mask. With beam models it is 0.7, because the automatic mask
  follows the emission closely (`WIDE_FIELD_CYCLE_CONTROL`).
- `asp_residual_components` starts a model update with components that have the
  shape of the residual (Ma, Zhang and Zhang 2026). `asp_scale_significance`
  also cleans smooth emission below the threshold that is significant at its
  scale. The imager sets the two on; `AspOptions` in `include/asp_clean.hpp`
  has them off.
- Every component must lower the chi squared of the visibilities. The fit to the
  residual image gives more weight to the baselines that have much of it already.
  So its component can raise the chi squared, or have an amplitude of nearly 0 at a
  place with a significant smoothed residual. The search then finds the same place,
  or two in turn, again and again, and the model update never ends. The yardstick
  is the amplitude `D / K` at the scale of the search, with the smoothed residual
  `D` at its place and the smoothed response `K` of the PSF to the scale
  (`responseOfWidth`): it lowers the chi squared most. A component of the fit that
  does less than a tenth of this is replaced by it, also if it is a point.
- Do not take `D / K` for all components below the threshold instead. On most skies
  the images are as good, and nothing needs to be fitted. But these components are
  as wide as the scale of the search, and a fit makes them narrower. The model of
  the source in `test_extended_source_simulated.py` then has four times as much flux
  outside the mask.
- The PSF is cut to the size of the image, so the chi squared that Asp sees has no
  lower limit. After some 2000 components in one model update it can fall although
  the true one rises. The exact residual after the model update repairs this. A
  test that calls the kernel several times must calculate it, too.
- In a model update that goes down to the final threshold (`threshold_reached`),
  the noise of a scale is the smaller one of two values: the noise measured outside
  the mask, and `sigma sqrt(K)` with the noise `sigma` of the residual, which holds
  for natural weights. Emission that is not cleaned yet has a negative bowl around
  it. There the first value was up to seven times too large, and the clean stopped
  while the broad emission was still significant. In the earlier model updates the
  second value alone lets wide components take the flux of compact emission: the
  largest error in the image of a radio galaxy became 1.8 times as large.
- A small `K` makes a large component from a small error of the residual. A scale
  that the PSF hardly sees, less than a tenth of a narrower one, is not used.
- In Stokes I the components that have the shape of the residual are only for
  positive residual. Q, U and V can be negative. If these wide components had one
  sign there, they would add false flux on the scales that no baseline measures.
  So with beam models `asp_residual_component_positive_only` is `None`: only
  Stokes I has one sign.
- `src/asp_clean.cpp` lists where the algorithm is different from CASA's
  `AspMatrixCleaner` and why.

## MT-MFS

- The spatial planes of the residual, the PSF and the model must be contiguous.
  The stride between Taylor terms can be larger than one plane, so that one
  polarization can be a view of the image.
- `clean_plane` cleans the Taylor terms of one Stokes plane, as `deconvolve` does for
  each plane of the image. The imagers with beam models call it, for one region of the image
  after the other. `window_size` gives the pixels that a region needs around its mask. The
  components are then subtracted from the whole image, so the clean of a window leaves its
  residual as it was (`update_residual=False`).
- Most of the work of a clean with few components is what it makes of the PSF and of the
  scales: their spectra, and the PSF convolved with each pair of scales. `prepare_psf` makes
  this once for the planes that share a region. A turn of one plane among several regions
  passes the PSF array to the kernel so it can limit the responses to that plane's mask.
  The kernel cleans one plane at a time with all threads. Its transforms are independent
  of the thread count (`mtmfs/include/mt_spectra.hpp`). The FFTs that subtract the
  response from the whole image may round differently with different thread counts.
- The convolutions with the components are linear, as those of Asp. The convolutions with
  the scales are periodic: `window_size` leaves room for them.
- `clean_plane` with `all_terms` stops at the size of the residual of all terms,
  `sqrt(R^T H^-1 R)`. This is the root of the score that also selects a component.
  Without it, Taylor term 0 decides: an emission with a spectrum through zero then
  stays in the residual.
- `prepare_restoration` gives the residual that the restore adds to the model.
