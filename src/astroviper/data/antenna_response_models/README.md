# Antenna response models

Aperture models (Zernike polynomials) of the Jones matrices of antennas, one zip file for each
antenna type and band. Each zip file holds one store in the antenna response model schema of
XRADIO (`<name>.arm.zarr`) with one or more models.

AstroVIPER does not read the zip files directly. Unpack the ones that you need:

```bash
unzip evla_S.arm.zip -d /path/to/my_models
```

Then give the path of a model to an imager or to the simulator, for example in `beam_models`:
`/path/to/my_models/evla_S.arm.zarr/evla_s_published_table`. The path of the store alone selects
its default model.

| Zip files | Models | Source |
|---|---|---|
| `alma_band{3,4,6,7,9}.arm.zip` | `alma_{da,dv}_band<N>_physical_optics_{66term,sparse}` | Physical optics simulations by TICRA, from `alma/responses` of casa-data |
| `evla_{L,S,C,X,Ku,K,Ka,Q}.arm.zip` | `evla_<band>_ray_traced_{66term,sparse}` | Ray tracing with `astrohack.core.beamcalc` |
| `evla_{L,S}.arm.zip` | `evla_<band>_published_table` | Sekhar et al. 2022, AJ 163, 87 (`ARDG-NRAO/plumber-data`) |
| `evla_S.arm.zip` | `evla_s_holography_{2014,2015,2021,2025}_mean` | Holography of 3C 147 (May 2014, 15 antennas; September 2015, 18), of 3C 147 and 3C 138 (May 2021, 22) and of 3C 286 (May 2025, 14), means of the antennas, fitted with `astrohack.beam_model` in rows of 16 MHz |
| `evla_S.arm.zip` | `evla_s_holography_2021_elevation_mean` | The model of 2021 at elevations of 20, 35, 50, 65 and 80 degrees |
| `meerkat_L.arm.zip` | `meerkat_l_published_table` | Sekhar et al. 2022, AJ 163, 87 (`ARDG-NRAO/plumber-data`) |

The attribute `provenance` of each model has the exact versions of its source, how it was
converted and which frequencies were left out.

What to know before using them:

- All models are normalized at the centre of the beam: they have no leakage there.
- There is one model for each antenna type: no differences between single antennas, and no
  dependence on elevation, except in `evla_s_holography_2021_elevation_mean`.
- The ray-traced models of the VLA and `evla_l_published_table` have no leakage: they cannot correct
  the false linear polarization away from the beam centre. `evla_s_published_table` has leakage terms,
  but they did not match those measured in VLASS data at 3.06 GHz.
- The `evla_s_holography_*` models have leakage terms. Those of 2014 agree with the ones measured in
  VLASS data at 3.06 GHz, the only frequency where this was compared, and the four years agree with
  each other. A leakage that all antennas share cannot be measured with this holography, so it is not
  in the models.
- The phase between R and L of the `evla_s_holography_*` models was set with 3C 138 (2014 and 2021) and
  3C 286 (2015 and 2025), with the polarization angles of Perley et al. 2026 (arXiv:2603.09001) and the
  Faraday rotation of the ionosphere in the scan of the calibrator. The remaining error of this phase
  is about 1 to 3 degrees, which is at most 0.05 % of I in the leakage inside half power. The same
  angle of 3C 286 should be used to calibrate the data: the VLASS pipeline uses 33 degrees, which is
  1.2 to 3.1 degrees more.
- The width of the holography beams along one axis is uncertain by about 0.3 to 0.5 %.
- Interference left gaps in the holography models, where AstroVIPER interpolates in frequency:

  | Model | Range (MHz) | Gaps (MHz) |
  |---|---|---|
  | 2014 | 1988 to 4012 | 2174 to 2207, 2303 to 2349 |
  | 2015 | 2011 to 3999 | 2171 to 2219, 2219 to 2255, 2299 to 2383 |
  | 2021 | 2011 to 4000 | 2104 to 2383, 2395 to 2511 |
  | 2025 | 2011 to 3744 | 2104 to 2511 |

- `evla_s_holography_2021_elevation_mean` adds the coma that gravity causes, measured with six
  holographies at 24 to 74 degrees elevation. It changes mainly the first sidelobe, by about 1 % of
  the peak of the voltage beam, and Stokes I inside half power by at most 0.3 %. The gridders that
  use the full Jones matrices accept only models with one elevation, so use
  `evla_s_holography_2021_mean` there.
- The files follow the schema in XRADIO 1.4.1 and later.
