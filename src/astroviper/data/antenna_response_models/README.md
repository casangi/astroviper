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
| `evla_S.arm.zip` | `evla_s_holography_2014_mean` | Holography of 3C 147 on 20 May 2014, mean of 15 antennas, fitted with `astrohack.beam_model` in rows of 16 MHz |
| `meerkat_L.arm.zip` | `meerkat_l_published_table` | Sekhar et al. 2022, AJ 163, 87 (`ARDG-NRAO/plumber-data`) |

The attribute `provenance` of each model has the exact versions of its source, how it was
converted and which frequencies were left out.

What to know before using them:

- All models are normalized at the centre of the beam: they have no leakage there.
- There is one model for each antenna type: no differences between single antennas, and no
  dependence on elevation.
- The ray-traced models of the VLA and `evla_l_published_table` have no leakage: they cannot correct
  the false linear polarization away from the beam centre. `evla_s_published_table` has leakage terms,
  but they did not match those measured in VLASS data at 3.06 GHz.
- `evla_s_holography_2014_mean` has leakage terms that agree with those measured in VLASS data at
  3.06 GHz, the only frequency where this was compared. A leakage that all antennas share cannot be
  measured with this holography, so it is not in the model. Between 2.25 and 2.36 GHz it is less
  accurate, because satellite radio left only 8 to 12 of the 15 antennas.
- The schema is under review in XRADIO. If it changes, these files are made again.
