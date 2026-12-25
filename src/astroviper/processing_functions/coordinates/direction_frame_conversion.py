import astropy.units as u
import numpy as np
from astropy.coordinates import AltAz, EarthLocation, SkyCoord
from astropy.coordinates.erfa_astrom import (
    ErfaAstrom,
    ErfaAstromInterpolator,
    erfa_astrom,
)
from astropy.time import Time
from scipy.interpolate import CubicSpline

_SUPPORTED = ("ICRS", "ALTAZ")


def convert_direction_frame(
    v0: np.ndarray,
    v1: np.ndarray,
    in_frame: str,
    out_frame: str,
    times: Time,
    location: EarthLocation,
    interpolate: bool = False,
    time_resolution: float = 300.0,
) -> tuple:
    """
    Convert between ALTAZ and ICRS.

      ALTAZ → ICRS : v0, v1 = az, el   →  returns ra, dec
      ICRS → ALTAZ : v0, v1 = ra, dec  →  returns az, el

    For each sample astropy applies the full ERFA chain (Earth rotation,
    polar motion, precession, nutation, aberration) at times[i] for location.

    Parameters
    ----------
    v0, v1          : np.ndarray (N,)  input coordinates in radians
                      ALTAZ  → az  (-pi, pi],   el  [-pi/2, pi/2]
                      ICRS   → ra  [0, 2 pi),   dec [-pi/2, pi/2]
    in_frame        : "ALTAZ" or "ICRS"
    out_frame       : "ALTAZ" or "ICRS"
    times           : astropy Time (N,)  one timestamp per sample
    location        : astropy EarthLocation
    interpolate     : if True, use ErfaAstromInterpolator for a large speedup
                      by interpolating Earth orientation parameters
                      on a coarser time grid instead of every sample.
                      Precision remains at micro-arcsecond level for typical
                      time_resolution values.
    time_resolution : interpolation grid spacing in seconds (default 300 s).
                      Smaller = more precise but slower;
                      300 s gives ~0.05 µas error.

    Returns
    -------
    out0, out1 : np.ndarray (N,) in radians
                  ICRS output → ra [0, 2 pi), dec [-pi/2, pi/2]
                  ALTAZ output → az [-pi, pi), el  [-pi/2, pi/2]
    out_frame  : the frame of the output, in upper case
    """
    fin, fout = in_frame.upper(), out_frame.upper()
    if fin not in _SUPPORTED or fout not in _SUPPORTED:
        raise ValueError(f"Only {_SUPPORTED} are supported for now.")
    if fin == fout:
        raise ValueError("in_frame and out_frame must differ.")

    # Build one AltAz frame with the full time array — astropy broadcasts
    # each (v0[i], v1[i]) against times[i] internally via ERFA
    altaz_frame = AltAz(location=location, obstime=times)

    # ErfaAstromInterpolator computes Earth orientation parameters (precession,
    # nutation, polar motion) on a coarser time grid of
    # `time_resolution` seconds and interpolates between those points,
    # instead of calling ERFA at every sample.
    # This gives up to ~100x speedup with micro-arcsecond precision loss.
    ctx = (
        erfa_astrom.set(ErfaAstromInterpolator(time_resolution * u.s))
        if interpolate
        else None
    )
    try:
        if fin == "ALTAZ":
            coord = SkyCoord(az=v0 * u.rad, alt=v1 * u.rad, frame=altaz_frame)
            c = coord.icrs
            return c.ra.rad, c.dec.rad, fout
        else:
            coord = SkyCoord(ra=v0 * u.rad, dec=v1 * u.rad, frame="icrs")
            c = coord.transform_to(altaz_frame)
            # Normalise for consistency;
            # remove once MSv2 compatibility is no longer needed.
            az = (c.az.rad + np.pi) % (2 * np.pi) - np.pi
            return az, c.alt.rad, fout
    finally:
        if ctx is not None:
            erfa_astrom.set(ErfaAstrom())  # reset to default


def interpolate_pointing_to_spectral_times(
    ra: np.ndarray,
    dec: np.ndarray,
    pointing_times: Time,
    ms: object,
) -> tuple:
    """
    Interpolate (ra, dec) from pointing timestamps to the spectral timestamps.

    Pointing and spectral data are sampled independently at different rates:
      pointing_times : [t0, t1, ...]   from pointing_xds  (e.g. 5050 samples)
      spectral_times : [T0, T1, ...]   from main.xds time (e.g. 15120 samples)

    For each spectral timestamp Ti we interpolate ra and dec from the pointing
    grid to get ra(Ti) and dec(Ti).

    Parameters
    ----------
    ra, dec         : np.ndarray ICRS coordinates at pointing_times [rad]
    pointing_times  : astropy Time timestamps of the pointing samples
    ms              : msv4 used to extract spectral timestamps from main.xds

    Returns
    -------
    ra_interp, dec_interp : np.ndarray interpolated at spectral times [rad]
    spectral_times        : astropy Time the spectral timestamps used

    See Also
    --------
    astroviper.processing_functions.coordinates.observation_geometry.calculate_observation_geometry :
        The pointing of all antennas of an MSv4, also with missing samples,
        interpolated linearly.
    """

    # -- extract spectral timestamps from main.xds ----------------------------
    # spectral times live on the 'time' axis of the main dataset
    main_xds = ms["main.xds"] if "main.xds" in ms.children else ms
    t_raw = main_xds["time"].data * u.Unit(main_xds["time"].attrs["units"])
    spec_times = Time(
        t_raw,
        format=main_xds["time"].attrs.get("format", "unix"),
        scale=main_xds["time"].attrs.get("scale", "utc"),
    )

    # -- convert both time axes to unix seconds for interpolation -------------
    # scipy needs plain floats; unix seconds is a natural common reference
    t_point = pointing_times.unix
    t_spec = spec_times.unix

    # -- interpolate ----------------------------------------------------------
    # ra wraps at 2 pi: interpolate the unwrapped values, then wrap to [0, 2 pi)
    ra_interp = CubicSpline(t_point, np.unwrap(ra))(t_spec) % (2 * np.pi)
    dec_interp = CubicSpline(t_point, dec)(t_spec)

    return ra_interp, dec_interp, spec_times
