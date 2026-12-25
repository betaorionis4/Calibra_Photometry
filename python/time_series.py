"""
Light curves (time-series differential photometry) of one or several targets.

run_multi_target_photometry() measures every frame once for all targets: aperture photometry
(measure_star: windowed centroid, sigma-clipped sky annulus, CCD noise equation - Merline &
Howell 1995, Exp. Astron. 6, 163) of each target, its comparison stars (ensemble zero point:
weighted mean with a 0.01 mag floor and 3-sigma clipping, noise.ensemble_zero_point, after
Honeycutt 1992, PASP 104, 435) and the check star; the airmass term and the colour term
(Tv_bv) put the target on the standard system. Times are mid-exposure HJD (get_hjd: light-travel
time to the Sun, astropy). Results go to CSV, plots (plot_light_curve) and the AAVSO Extended
Format (save_aavso_report, https://www.aavso.org/aavso-extended-file-format).
Measurements, FWHM and header values are cached for the session (keys include the file's
modification time and the calibration state), so reruns with other settings only measure what
changed. (v5.29: module docstring added.)
"""
import os
from python import paths
from python.version import __version__
import numpy as np
from astropy.io import fits
from astropy.coordinates import SkyCoord, EarthLocation
from astropy.time import Time
import astropy.units as u
from photutils.aperture import CircularAperture, CircularAnnulus

# Session-based caches to avoid re-calculating photometry/PSF when roles change (in memory only)
_SESSION_PHOT_CACHE = {} # (fpath, ra, dec, ap, ann_in, ann_out) -> measure_star dict
_SESSION_FWHM_CACHE = {} # (fpath, aperture_radius) -> median_fwhm
_SESSION_HEADER_CACHE = {} # fpath -> {jd, airmass, lat, lon}

# The measurements are kept in memory while Calibra runs (re-runs of the same frames are not
# measured again). v5.25: the file time_series_cache_v2.json is no longer written - it was saved
# after every run (about 1 MB) but never read back; clear_session_cache still removes an old one.

def clear_session_cache():
    """Clears the in-memory photometry caches (and removes the old on-disk cache file of versions before 5.25, if present)."""
    global _SESSION_PHOT_CACHE, _SESSION_FWHM_CACHE, _SESSION_HEADER_CACHE
    _SESSION_PHOT_CACHE = {}
    _SESSION_FWHM_CACHE = {}
    _SESSION_HEADER_CACHE = {}
    if os.path.exists(paths.TIME_SERIES_CACHE_FILE):
        try:
            os.remove(paths.TIME_SERIES_CACHE_FILE)
        except Exception:
            pass
    print("Photometry cache cleared.")

def ut_hms(jd):
    """v4.42: UT of a (mid-exposure, UTC) Julian date as 'HH:MM:SS' ('' if unknown)."""
    try:
        jd = float(jd)
        if not np.isfinite(jd) or jd <= 0:
            return ''
        frac = (jd + 0.5) % 1.0
        s = int(round(frac * 86400.0)) % 86400
        return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"
    except (TypeError, ValueError):
        return ''


def ut_date(jd):
    """v4.43: UT date of a (mid-exposure, UTC) Julian date as 'YYYY-MM-DD' ('' if unknown)."""
    try:
        jd = float(jd)
        if not np.isfinite(jd) or jd <= 0:
            return ''
        frac = (jd + 0.5) % 1.0
        if int(round(frac * 86400.0)) >= 86400:      # rounds up to 00:00:00 of the next day (consistent with ut_hms)
            jd += 0.5 / 86400.0
        from astropy.time import Time
        return Time(jd, format='jd', scale='utc').strftime('%Y-%m-%d')
    except (TypeError, ValueError):
        return ''


# columns of the light-curve CSV files that are kept internally only (v4.42: 'jd' replaced by 'ut_mid')
CSV_HIDDEN = ('jd',)


def csv_fields(results):
    """Field names of a light-curve CSV: union of all keys in first-seen order, without CSV_HIDDEN."""
    keys = []
    for r in results:
        keys += [k for k in r if k not in keys and k not in CSV_HIDDEN]
    return keys


def _site_deg(header, keys, default=0.0, plain=False):
    """Site coordinate from the first present header keyword: number, or sexagesimal text
    ('38 27 33', '-01:04:57', '38d27m33s'); default if missing or unreadable."""
    for k in keys:
        v = header.get(k)
        if v is None or str(v).strip() == '':
            continue
        try:
            return float(v)
        except (TypeError, ValueError):
            pass
        if plain:
            continue
        try:
            from astropy.coordinates import Angle
            return float(Angle(str(v).strip(), unit=u.deg).deg)
        except Exception:
            continue
    try:
        return float(default or 0.0)
    except (TypeError, ValueError):
        try:
            from astropy.coordinates import Angle
            return float(Angle(str(default).strip(), unit=u.deg).deg)
        except Exception:
            return 0.0


def frame_start_time(header):
    """v5.23: start of the exposure as astropy Time (UTC), or None. Order: JD, MJD-OBS, MJD,
    DATE-OBS (ISO with 'T' or a space; a date-only DATE-OBS is combined with TIME-OBS / UT / UTSTART).
    A date without a time of day gives None (it used to give midnight for every frame)."""
    for k, off in (('JD', 0.0), ('MJD-OBS', 2400000.5), ('MJD', 2400000.5)):
        v = header.get(k)
        try:
            if v is not None and float(v) > 0:
                return Time(float(v) + off, format='jd', scale='utc')
        except (TypeError, ValueError):
            pass
    d = str(header.get('DATE-OBS') or header.get('DATE_OBS') or '').strip()
    if not d:
        return None
    if len(d) <= 10:                                   # date only: time of day elsewhere
        tod = next((str(header.get(k)).strip() for k in ('TIME-OBS', 'UT', 'UTSTART') if header.get(k)), '')
        if not tod:
            return None
        d = f"{d}T{tod}"
    try:
        return Time(d.replace(' ', 'T', 1).rstrip('Z'), scale='utc')
    except ValueError:
        return None


def saturation_rule(header, stack_mode='average'):
    """v5.34: (level, text, measured) - pixel level from which a comparison star counts as saturated, and how
    it was obtained:
    1. the measured linearity limit of the instrument setup that fits the frame
       (instruments.comparison_limit; e.g. ED102 / ASI2600MM gain 0: 63000, measured 2026-12-23 from
       AE UMa star fluxes, linear up to 65000 ADU) - used as it is, at most SATURATE / DATAMAX;
    2. otherwise (setup not measured) as since 5.23: 95 % of SATURATE / DATAMAX of the header, else
       of the saturation limit of the Pre-processing settings (default 63000 ADU).
    Data that never reach it (e.g. normalised stacks) are never flagged.
    v5.28: a SUMMED stack of N frames (stack_mode 'sum', N from the stack keywords) without
    SATURATE / DATAMAX gets N x the single-frame limit."""
    hdr = None
    for k in ('SATURATE', 'DATAMAX'):
        try:
            v = float((header or {}).get(k))
            if v > 0:
                hdr = (v, k)
                break
        except (TypeError, ValueError):
            pass
    n = 1
    if str(stack_mode).lower() == 'sum':
        from python.noise import stack_count
        n = stack_count(header)
    try:
        from python.instruments import comparison_limit
        lim, setup, src = comparison_limit(header)
    except Exception:
        lim, setup, src = None, None, ''
    if lim:
        v = lim * (n if hdr is None else 1)
        txt = f"{v:.0f} ADU - measured linearity limit of instrument setup '{setup}'" + (f" ({src})" if src else '')
        if hdr is not None and hdr[0] < v:
            v = hdr[0]
            txt = f"{v:.0f} ADU - header {hdr[1]} (below the measured limit {lim:.0f} of setup '{setup}')"
        return v, txt, True
    if hdr is not None:
        return 0.95 * hdr[0], (f"{0.95 * hdr[0]:.0f} ADU = 0.95 x header {hdr[1]} (no measured linearity limit in "
                               f"the instrument setup{' ' + repr(setup) if setup else ''})"), False
    try:
        from python.master_frames import get_config
        base = float(get_config().get('sat_limit') or 63000.0)
    except Exception:
        base = 63000.0
    v = 0.95 * n * base
    return v, (f"{v:.0f} ADU = 0.95 x {n} x saturation limit {base:.0f} of the Pre-processing settings (no measured "
               f"linearity limit in the instrument setup{' ' + repr(setup) if setup else ''})"), False


def saturation_adu(header, stack_mode='average'):
    """Pixel level from which a comparison star counts as saturated (see saturation_rule)."""
    return saturation_rule(header, stack_mode)[0]


def unique_star_names(stars):
    """v5.29: copies of the star dicts with unique 'name's. Results per comparison star are kept in
    dicts keyed by name (saturation / clipping counts, ref_fluxes, ref_mags; in Faint target the
    measurements themselves); two stars with the same label (e.g. two AAVSO comparison stars "120")
    overwrote each other there. The second one becomes "120 (2)", the third "120 (3)"."""
    out, seen = [], {}
    for s in stars or []:
        s = dict(s)
        nm = str(s.get('name') if s.get('name') is not None else 'star')
        k = seen.get(nm, 0) + 1
        seen[nm] = k
        if k > 1:
            new = f"{nm} ({k})"
            while new in seen:
                k += 1
                new = f"{nm} ({k})"
            seen[new] = 1
            s['name'] = new
        out.append(s)
    return out


def _header_airmass(header):
    """v5.23: AIRMASS of the header as float, NaN if missing or not a number."""
    try:
        v = float(header.get('AIRMASS'))
        return v if np.isfinite(v) and v >= 1.0 else np.nan     # (v5.32: computed_airmass if missing)
    except (TypeError, ValueError):
        return np.nan


def computed_airmass(ra, dec, jd, header, site_lat=0.0, site_long=0.0):
    """v5.32: airmass of (ra, dec) [deg] at the mid-exposure JD from the site (header keywords, else
    the setup's site) for frames without an AIRMASS keyword (e.g. Vespera II). Hardie (1962) polynomial
    in sec z (Hardie 1962, in Astronomical Techniques, ed. Hiltner, ch. 8, p. 178). NaN if the site is
    unknown (0, 0) or the star is below 3 degrees altitude."""
    try:
        from astropy.coordinates import AltAz
        lon = _site_deg(header, ('SITELONG', 'LONG-OBS', 'OBSLONG'), site_long)
        lat = _site_deg(header, ('SITELAT', 'LAT-OBS', 'OBSLAT'), site_lat)
        if not (np.isfinite(lat) and np.isfinite(lon)) or (lat == 0.0 and lon == 0.0):
            return np.nan
        height = _site_deg(header, ('SITEELEV', 'ALT-OBS', 'OBSALT'), 0.0, plain=True)
        loc = EarthLocation(lon=lon * u.deg, lat=lat * u.deg, height=height * u.m)
        alt = SkyCoord(ra=float(ra) * u.deg, dec=float(dec) * u.deg, frame='icrs').transform_to(
            AltAz(obstime=Time(float(jd), format='jd', scale='utc'), location=loc)).alt.deg
        if alt < 3.0:
            return np.nan
        x = 1.0 / np.sin(np.radians(alt)) - 1.0
        return float(1.0 + x - 0.0018167 * x - 0.002875 * x ** 2 - 0.0008083 * x ** 3)
    except Exception:
        return np.nan


def _am(airmass):
    """Airmass for the extinction term: 1.0 if unknown. In differential photometry the term is the
    same for target and comparison stars, so it cancels; only the reported AMASS becomes 'na'."""
    try:
        return airmass if np.isfinite(airmass) else 1.0
    except TypeError:
        return 1.0


def _key_prefix(fpath, g_eff, sky_noise_factor, caltag, mtime, c_init, c_track):
    """Measurement cache key prefix of a frame. v5.23: with the file's modification time and the
    centroid settings (max. shift for new / locked stars), which change the measured position."""
    return (f"{fpath}#g={g_eff:.5g};k={float(sky_noise_factor):.3g};c={float(c_init):g},{float(c_track):g};t={mtime:.0f}"
            + (f";{caltag}" if caltag else ""))


def get_hjd(ra, dec, header, site_lat=0.0, site_long=0.0):
    """ Calculates Heliocentric Julian Date (HJD) from DATE-OBS and coordinates.
    Mid-exposure time (DATE-OBS + EXPTIME/2) plus the light-travel time to the Sun from astropy
    (Time.light_travel_time, kind='heliocentric'). AAVSO accepts HJD; for timing work BJD_TDB is the
    modern standard (Eastman, Siverd & Gaudi 2010, PASP 122, 935).
    v5.26: ra / dec may be arrays (all targets of a frame in one call, about 4 ms instead of 4 ms
    per target) - then an array of HJDs is returned. """
    try:
        # 1. Parse Time & Offset to Mid-Exposure
        exptime = header.get('EXPTIME', 0.0)
        t_offset_days = (float(exptime) / 2.0) / 86400.0
        
        t_val = header.get('JD_SOBJ')
        if t_val:
            t = Time(float(t_val) + t_offset_days, format='jd', scale='utc')
        else:
            # v5.23: the same start time as the JD column (frame_start_time); before, DATE-OBS was
            # parsed with format='isot' only, so '2024-03-01 22:00:00' failed and JD was written as HJD
            t0 = frame_start_time(header)
            if t0 is None:
                return None
            t = t0 + t_offset_days * u.day
        
        # 2. Get Observer Location
        # Note: the session header cache stores missing keywords as None, so a
        # plain .get(key, default) is not enough (would give None -> HJD failed
        # and silently fell back to JD on cached re-runs).
        # v4.41: sexagesimal values (MaxIm/ACP: SITELAT = '38 27 33', SITELONG = '-01 04 57') are
        # understood; before, they raised an error and the plain JD (no heliocentric correction)
        # was used as "HJD". The site changes the HJD by < 0.03 s - an unreadable site is
        # replaced by the geocentre instead of dropping the correction.
        lon = _site_deg(header, ('SITELONG', 'LONG-OBS', 'OBSLONG'), site_long)
        lat = _site_deg(header, ('SITELAT', 'LAT-OBS', 'OBSLAT'), site_lat)
        height = _site_deg(header, ('SITEELEV', 'ALT-OBS', 'OBSALT'), 0.0, plain=True)
        loc = EarthLocation(lon=lon*u.deg, lat=lat*u.deg, height=height*u.m)
        
        # 3. Target Coordinates
        target = SkyCoord(ra=np.asarray(ra, float)*u.deg, dec=np.asarray(dec, float)*u.deg, frame='icrs')
        
        # 4. Calculate Light Travel Time to Sun
        ltt_helio = t.light_travel_time(target, 'heliocentric', location=loc)
        t_helio = t + ltt_helio
        
        return t_helio.jd
    except Exception as e:
        print(f"Warning: Could not calculate HJD: {e}")
        return None

def measure_star(image_data, wcs, ra, dec, aperture_radius, annulus_inner, annulus_outer, gain=1.0, max_shift=4.0,
                 sky_noise_factor=1.0, sigma_w=1.5):
    """ Performs targeted aperture photometry on a specific RA/Dec.

    v4.16: `gain` is the EFFECTIVE gain (see python/noise.py); the error uses
    the net flux, the clipped sky scatter and the number of sky pixels used.
    Stars whose aperture is not fully on the image return None.
    """
    from python.noise import flux_variance, sky_stats
    try:
        # 1. Convert RA/Dec to pixel coordinates using WCS
        x_init, y_init = wcs.world_to_pixel(SkyCoord(ra=ra*u.deg, dec=dec*u.deg, frame='icrs'))
        
        # 2. Refine Centroid
        # v4.17: coarse peak search within max_shift + fast windowed centroid
        # (python/fastphot.py; same accuracy as the former 2-D Gaussian fit
        # centroid_2dg, ~100x faster). Falls back to the WCS position if the star
        # is not found within max_shift (protection against snapping to a neighbour).
        from python.fastphot import track_centroid
        size = 15
        x_int, y_int = int(np.round(x_init)), int(np.round(y_init))
        if x_int < size or y_int < size or x_int > image_data.shape[1]-size or y_int > image_data.shape[0]-size:
            return None
        half_box = max(5, int(np.ceil(3 * sigma_w)) + 1)
        x_refined, y_refined, _ = track_centroid(image_data, float(x_init), float(y_init), max_shift,
                                                 sigma_w=sigma_w, half_box=half_box)
        
        # 3. Aperture Photometry
        ny_img, nx_img = image_data.shape
        if (x_refined - aperture_radius < -0.5 or y_refined - aperture_radius < -0.5 or
                x_refined + aperture_radius > nx_img - 0.5 or y_refined + aperture_radius > ny_img - 0.5):
            return None
        pos = (x_refined, y_refined)
        aperture = CircularAperture(pos, r=aperture_radius)
        annulus = CircularAnnulus(pos, r_in=annulus_inner, r_out=annulus_outer)
        
        # v5.29: do_photometry gives the same sum as aperture_photometry without building a table (50x faster)
        raw_flux = float(aperture.do_photometry(image_data, method='exact')[0][0])
        
        # Background subtraction
        annulus_mask = annulus.to_mask(method='center')
        bkg_pixels = annulus_mask.get_values(image_data)
        bkg_median, bkg_std, n_sky = sky_stats(bkg_pixels, sigma=3.0)
        if n_sky == 0:
            return None
        
        net_flux = raw_flux - (bkg_median * aperture.area)
        
        # Error calculation (v4.16 noise model)
        variance = flux_variance(net_flux, aperture.area, bkg_std, n_sky, gain, sky_noise_factor)
        flux_err = np.sqrt(variance)
        snr = net_flux / flux_err if flux_err > 0 and net_flux > 0 else 0
        mag_err = 1.0857 / snr if snr > 0 else np.nan
        
        # v5.23: highest pixel in the aperture (saturation test of comparison stars)
        try:
            peak = float(np.nanmax(aperture.to_mask(method='center').get_values(image_data)))
        except Exception:
            peak = np.nan
        return {
            'x': x_refined, 'y': y_refined, 'peak': peak,
            'net_flux': net_flux,
            'flux_err': flux_err,
            'mag_inst': -2.5 * np.log10(net_flux) if net_flux > 0 else np.nan,
            'mag_err': mag_err,
            'snr': snr
        }
    except Exception as e:
        print(f"Error measuring star at {ra}, {dec}: {e}")
        return None

def run_time_series_photometry(fits_files, target_ra, target_dec, 
                               ensemble_stars, # List of dicts: {'ra', 'dec', 'mag_std', 'bv_std', 'name'}
                               check_star,     # Dict: {'ra', 'dec', 'bv_std', 'name'} or None
                               target_bv,
                               coeff_term,
                               aperture_radius, annulus_inner, annulus_outer,
                               gain=1.0, k_coeff=0.15,
                               site_lat=0.0, site_long=0.0,
                               cancel_event=None, update_progress=None,
                               use_flexible_aperture=False, 
                               aperture_fwhm_factor=2.0, annulus_inner_gap=2.0, annulus_width=5.0,
                               print_psf_fitting=False,
                               centroid_initial_radius=15.0, centroid_tracking_shift=4.0,
                               lc_mode='calibrated', flux_per_second=False,
                               stack_mode='average', sky_noise_factor=1.0,
                               neighbour_mode='none', field=None, comp_check=True):
    """
    Main loop for time-series photometry of ONE target.

    lc_mode selects how the target brightness is expressed:
      'calibrated' : (default, unchanged behaviour) ensemble differential photometry
                     using the catalogue magnitudes of the reference stars ->
                     standard magnitudes, AAVSO-ready.
      'relative'   : ensemble relative flux. Only the measured ADU of the
                     reference stars are used (catalogue magnitudes ignored):
                     rel_flux = F_target / sum(F_ref). Requires >= 1 ref star.
      'raw'        : raw net target flux in ADU (background subtracted) with
                     CCD-equation uncertainties. No reference or check star
                     needed. If reference/check stars are supplied they are
                     measured for display only and NOT used for the target.
    flux_per_second : in 'raw' mode, divide all fluxes by EXPTIME (ADU/s).

    v4.19: implemented as a one-target call of run_multi_target_photometry().
    """
    target = {'name': 'Target', 'ra': target_ra, 'dec': target_dec, 'ensemble': ensemble_stars,
              'check': check_star, 'target_bv': target_bv, 'lc_mode': lc_mode}
    out = run_multi_target_photometry(
        fits_files, [target], coeff_term=coeff_term,
        aperture_radius=aperture_radius, annulus_inner=annulus_inner, annulus_outer=annulus_outer,
        gain=gain, k_coeff=k_coeff,
        site_lat=site_lat, site_long=site_long, cancel_event=cancel_event, update_progress=update_progress,
        use_flexible_aperture=use_flexible_aperture, aperture_fwhm_factor=aperture_fwhm_factor,
        annulus_inner_gap=annulus_inner_gap, annulus_width=annulus_width, print_psf_fitting=print_psf_fitting,
        centroid_initial_radius=centroid_initial_radius, centroid_tracking_shift=centroid_tracking_shift,
        flux_per_second=flux_per_second, stack_mode=stack_mode, sky_noise_factor=sky_noise_factor,
        verbose=True, neighbour_mode=neighbour_mode, field=field, comp_check=comp_check)
    return out[0]


LAST_COMP_CHECK = {}     # v5.34: target name -> report of python/ensemble_check.check_run
LAST_SAT_RULES = {}      # v5.34: target name -> saturation rules used in the last run (text)


def _apply_auto_saturation(st, rows, limit, text):
    """v5.34: leave out comparison stars whose peak reaches the saturation limit of the run (found from
    flat-topped stars, python/saturation_level.auto_limit) in the rows of one target. Marks changed rows
    ('_zv_changed'), counts the frames per star (st['sat_frames']) and reports the limit. True if any
    row changed."""
    changed = False
    for r in rows:
        zv, pk = r.get('_zv') or {}, r.get('_pk') or {}
        out = [n for n in zv if np.isfinite(pk.get(n, np.nan)) and pk[n] >= limit]
        for n in out:
            zv.pop(n)
            st.setdefault('sat_frames', {})
            st['sat_frames'][n] = st['sat_frames'].get(n, 0) + 1
        if out:
            r['_zv_changed'] = changed = True
            for n in out:                       # reported as saturated, not as clipped
                (st.get('zp_clipped') or {}).pop(n, None)
    if text not in st.setdefault('sat_rules', []):
        st['sat_rules'].append(text)
        LAST_SAT_RULES.setdefault(st['name'], []).append(text)
        print(f"  {st['name']}: comparison stars count as saturated from a peak of {text}")
    return changed


def _apply_comp_check(st, rows):
    """v5.34: run-level comparison-star check (python/ensemble_check.py) for one target and new
    zero points in its result rows: mag, check_mag and ref_mags move with the zero point, mag_err =
    sqrt(target error^2 + new zero-point error^2), n_ensemble = stars used in the frame. A frame
    without any kept star gets no calibrated magnitude (flag FAILED). Prints the report."""
    from python.ensemble_check import apply_to_rows, report_lines
    cat_err = {s_['name']: s_.get('mag_std_err') for s_ in st['ens'] if s_.get('mag_std_err')}
    rep = apply_to_rows(rows, cat_err)
    st['comp_check'] = rep
    LAST_COMP_CHECK[st['name']] = rep
    for line in report_lines(rep, st.get('band', '')):
        print(f"  {st['name']}: {line}" if not line.startswith('  ') else f"  {line}")


def run_multi_target_photometry(fits_files, targets,
                                coeff_term=0.0,
                                aperture_radius=5.0, annulus_inner=7.0, annulus_outer=13.0,
                                gain=1.0, k_coeff=0.15,
                                site_lat=0.0, site_long=0.0,
                                cancel_event=None, update_progress=None,
                                use_flexible_aperture=False,
                                aperture_fwhm_factor=2.0, annulus_inner_gap=2.0, annulus_width=5.0,
                                print_psf_fitting=False,
                                centroid_initial_radius=15.0, centroid_tracking_shift=4.0,
                                flux_per_second=False,
                                stack_mode='average', sky_noise_factor=1.0, verbose=None,
                                neighbour_mode='none', field=None, comp_check=True):
    """
    v4.19: light curves of SEVERAL targets from the same image sequence.

    Every FITS file is read and converted only once; all targets (each with its
    own ensemble, check star and light-curve mode) are measured from it.

    targets: list of dicts with keys
        'name', 'ra', 'dec' (deg), 'ensemble' (list of {'ra','dec','mag_std','bv_std','name'}),
        'check' (dict or None), 'target_bv' (float), 'lc_mode' ('calibrated'|'relative'|'raw')
    Returns a list of (results, message) in the order of `targets`
    (results is None if nothing could be measured for that target).
    neighbour_mode (v5.21): 'catalogue' or 'psf' - light of neighbouring stars removed from the fluxes of
    target, comparison and check stars (calibrated mode; python/neighbours.py; field = catalogue stars
    {'ra','dec','mag'} in the band).
    comp_check (v5.34): calibrated mode with >= 3 comparison stars - stars whose catalogue value is
    inconsistent over the whole run are left out in ALL frames, the others in none (apart from
    single-frame outliers); see python/ensemble_check.py. Catalogue errors from the star dicts
    ('mag_std_err'). The report is in LAST_COMP_CHECK[target name]. False: frame-by-frame
    clipping as before (noise.ensemble_zero_point).
    """
    if verbose is None:
        verbose = (len(targets) == 1)
    cache_hits = 0
    
    from astropy.wcs import WCS
    from python.psf_fitting import refine_coordinates_psf
    import astropy.units as u
    import warnings
    from astropy.utils.exceptions import AstropyWarning
    warnings.simplefilter('ignore', category=AstropyWarning)

    # Per-target state
    states = []
    for t in targets:
        mode = (t.get('lc_mode') or 'calibrated').lower()
        if mode not in ('calibrated', 'relative', 'raw'):
            raise ValueError(f"Unknown lc_mode '{mode}'")
        # v5.28: copies - the positions below follow the centroids ('locked'); before, the caller's
        # dicts were changed, so a later fixed-position run (Combine) and the CSV '# star:' lines
        # used the frame-1 centroids instead of the chart positions
        ens = unique_star_names(t.get('ensemble'))       # v5.29: copies, unique names (C-R7)
        chk = dict(t['check']) if t.get('check') else None
        msg = None
        if mode == 'calibrated' and not ens:
            msg = "Calibrated mode requires at least one reference star."
        elif mode == 'relative' and not ens:
            msg = "Relative-flux mode requires at least one reference star."
        if chk: chk['locked'] = False
        for s in ens: s['locked'] = False
        states.append({'name': t.get('name', 'Target'), 'ra': float(t['ra']), 'dec': float(t['dec']),
                       'locked': False, 'ens': ens, 'check': chk, 'bv': t.get('target_bv', 0.0),
                       'mode': mode, 'results': [], 'error': msg,
                       # v5.21: starting coordinates (the locked ones follow the centroids)
                       'ra0': float(t['ra']), 'dec0': float(t['dec']),
                       'orig': {id(s_): (float(s_['ra']), float(s_['dec'])) for s_ in ens + ([chk] if chk else [])}})
    active = [st for st in states if st['error'] is None]
    for st in states:
        LAST_SAT_RULES.pop(st['name'], None)        # v5.34
    _fwhm_stars_key = tuple((round(float(s_['ra']), 5), round(float(s_['dec']), 5))
                            for s_ in [active[0]] + list(active[0]['ens'])) if active else ()

    modes = sorted({st['mode'] for st in active})
    print(f"Starting time-series analysis on {len(fits_files)} files... "
          f"({len(active)} target(s); mode: {', '.join(modes) if modes else '-'})")
    if use_flexible_aperture:
        print(f"  -> Flexible Aperture Enabled (Factor: {aperture_fwhm_factor}x FWHM)")
    nb_mode = neighbour_mode if neighbour_mode in ('catalogue', 'psf') else 'none'
    if nb_mode != 'none':
        print(f"  -> Neighbour light: {'catalogue stars subtracted' if nb_mode == 'catalogue' else 'PSF photometry'}"
              f" ({len(field or [])} catalogue stars in the field)")
    nb_stats = []
    
    # v4.27: measurements with / without on-the-fly calibration are cached separately
    try:
        from python.master_frames import state_tag as _cal_state_tag
        _caltag = _cal_state_tag()
    except Exception:
        _caltag = ''
    if _caltag:
        print("Bias/flat calibration on the fly is ON (Pre-processing).")

    run_flat_tops, run_rule_levels = [], []      # v5.34: flat-topped star peaks / saturation limits of the frames
    for i, fpath in enumerate(fits_files):
        if not active:
            break
        if cancel_event and cancel_event.is_set():
            print("Operation cancelled by user.")
            break

        if update_progress:
            update_progress((i / len(fits_files)) * 100)
            
        try:
            # --- FAST PATH: Check if we can skip FITS open entirely ---
            # v5.23: the file's modification time is part of every cache key, so a frame that was
            # re-solved or overwritten during the session is measured again (before, the old
            # measurements, JD and airmass were reused)
            try:
                _mt = os.path.getmtime(fpath)
            except OSError:
                _mt = 0.0
            header_info = _SESSION_HEADER_CACHE.get(fpath)
            if header_info and header_info.get('_mtime') != _mt:
                header_info = None
            # v5.29: the FWHM depends on the calibration and on the stars it is fitted on (the first target
            # and its comparison stars); before, the key was the file only and the flexible aperture of a
            # run depended on what had been run before
            fwhm_cache_key = (fpath, aperture_radius, _mt, _caltag, _fwhm_stars_key)
            cached_fwhm = _SESSION_FWHM_CACHE.get(fwhm_cache_key)
            
            can_skip = False
            if header_info and cached_fwhm is not None:
                if use_flexible_aperture:
                    f_ap = cached_fwhm * aperture_fwhm_factor
                    f_ann_in = f_ap + annulus_inner_gap
                    f_ann_out = f_ann_in + annulus_width
                else:
                    f_ap, f_ann_in, f_ann_out = aperture_radius, annulus_inner, annulus_outer
                
                from python.noise import effective_gain as _eg, check_header_gain as _chg
                _chg(gain, header_info)                     # v5.7.1
                _g_fast, _ = _eg(gain, {'STACKCNT': header_info.get('STACKCNT', 1) or 1}, stack_mode)
                _pref = _key_prefix(fpath, _g_fast, sky_noise_factor, _caltag, _mt, centroid_initial_radius, centroid_tracking_shift)
                def is_cached(ra, dec):
                    k = (_pref, round(ra, 6), round(dec, 6), round(f_ap, 2), round(f_ann_in, 2), round(f_ann_out, 2))
                    return k in _SESSION_PHOT_CACHE
                
                can_skip = nb_mode == 'none'          # v5.21: the neighbour correction needs the image
                for st in ([] if not can_skip else active):
                    if not (is_cached(st['ra'], st['dec']) and all(is_cached(s['ra'], s['dec']) for s in st['ens'])
                            and (not st['check'] or is_cached(st['check']['ra'], st['check']['dec']))):
                        can_skip = False
                        break

                # v5.34: the saturation rule of the frame (and its flat tops) from the full header / image
                _sr = (header_info.get('_sat_rule') or {}).get(stack_mode)
                if _sr is None or (not _sr[2] and _caltag not in (header_info.get('_flat_tops') or {})):
                    can_skip = False

            if can_skip:
                jd = header_info['jd']
                airmass = header_info['airmass']
                hdr_for_hjd, hjd_lat, hjd_lon = header_info, header_info['lat'], header_info['lon']
                median_fwhm = cached_fwhm
                curr_ap, curr_ann_in, curr_ann_out = f_ap, f_ann_in, f_ann_out
                data, wcs = None, None
                frame_exptime = header_info.get('EXPTIME', 0.0)
                frame_stackcnt = header_info.get('STACKCNT', 1) or 1
                frame_rule = header_info['_sat_rule'][stack_mode]
                frame_flat = None if frame_rule[2] else header_info['_flat_tops'][_caltag]
            else:
                with fits.open(fpath) as hdul:
                    header = hdul[0].header
                    data = hdul[0].data
                    if data is None and len(hdul) > 1:
                        data = hdul[1].data
                        header = hdul[1].header
                    if data is None: continue
                    if data.ndim == 3: data = data[0]
                    # v4.17: convert ONCE per frame (photutils otherwise converts the
                    # whole integer image to float for every star: ~0.1 s per star)
                    from python.fastphot import as_float_image
                    data = as_float_image(data)
                    # v4.27: bias/dark/flat calibration on the fly (Pre-processing option)
                    from python.master_frames import apply_on_the_fly
                    data, _ = apply_on_the_fly(data, header, fpath)

                    wcs = WCS(header).celestial      # v5.29: 2-D part (FITS cubes)
                    lat = header.get('SITELAT', site_lat)
                    lon = header.get('SITELONG', site_long)
                    
                    exptime = header.get('EXPTIME', 0.0)
                    frame_exptime = exptime
                    from python.noise import stack_count, check_header_gain
                    frame_stackcnt = stack_count(header)
                    check_header_gain(gain, header)         # v5.7.1
                    t_offset_days = (float(exptime) / 2.0) / 86400.0
                    
                    # v5.23: one helper for the start time (JD / MJD / MJD-OBS / DATE-OBS with 'T' or
                    # a space / DATE-OBS + TIME-OBS); a frame without a usable time is skipped with a
                    # message (before: JD 0, or midnight for a date-only DATE-OBS)
                    t_start = frame_start_time(header)
                    if t_start is None:
                        print(f"Skipped {os.path.basename(fpath)}: no observation time in the header "
                              f"(JD, MJD-OBS or DATE-OBS with time of day).")
                        continue
                    jd = t_start.jd + t_offset_days
                    
                    # v5.23: no AIRMASS keyword -> NaN ('na' in the AAVSO file), not an invented 1.000
                    airmass = _header_airmass(header)
                    if not np.isfinite(airmass) and active:
                        airmass = computed_airmass(active[0]['ra'], active[0]['dec'], jd, header, site_lat, site_long)
                    hdr_for_hjd, hjd_lat, hjd_lon = header, lat, lon
                    
                    _SESSION_HEADER_CACHE[fpath] = {
                        'jd': jd, 'airmass': airmass, 'lat': lat, 'lon': lon, '_mtime': _mt,
                        'JD': header.get('JD'), 'JD_SOBJ': header.get('JD_SOBJ'), 'DATE-OBS': header.get('DATE-OBS'),
                        'MJD-OBS': header.get('MJD-OBS'), 'DATE_OBS': header.get('DATE_OBS'), 'SATURATE': header.get('SATURATE'), 'DATAMAX': header.get('DATAMAX'), 'MJD': header.get('MJD'), 'TIME-OBS': header.get('TIME-OBS'),
                        'UT': header.get('UT'), 'UTSTART': header.get('UTSTART'),
                        'EXPTIME': header.get('EXPTIME', 0.0),
                        'STACKCNT': frame_stackcnt,
                        'EGAIN': header.get('EGAIN'), 'XBINNING': header.get('XBINNING'),      # v5.7.1 gain check
                        'SITELONG': header.get('SITELONG'), 'SITELAT': header.get('SITELAT'), 'SITEELEV': header.get('SITEELEV'),
                        # v5.29: every key get_hjd / frame_start_time read (DATE_OBS and the alternative site keys
                        # were missing, so a cached rerun could give a different time than the first run)
                        **{k_: header.get(k_) for k_ in ('LONG-OBS', 'OBSLONG', 'LAT-OBS', 'OBSLAT', 'ALT-OBS', 'OBSALT')}
                    }
                    # v5.34: saturation rule from the full header (the instrument setup is recognised from
                    # NAXIS, INSTRUME, ... which the cached header lacks) and, without a measured limit of the
                    # setup, the flat-topped (saturated) star peaks of the frame (python/saturation_level.py)
                    frame_rule = saturation_rule(header, stack_mode)
                    frame_flat = None
                    if not frame_rule[2]:
                        from python.saturation_level import frame_plateaus
                        try:
                            frame_flat = [v_ for v_, _x, _y in frame_plateaus(data)]
                        except Exception:
                            frame_flat = []
                    _SESSION_HEADER_CACHE[fpath]['_sat_rule'] = {stack_mode: frame_rule}
                    _SESSION_HEADER_CACHE[fpath]['_flat_tops'] = {_caltag: frame_flat}
                    
                    median_fwhm = None
                    if fwhm_cache_key in _SESSION_FWHM_CACHE:
                        median_fwhm = _SESSION_FWHM_CACHE[fwhm_cache_key]
                    else:
                        try:
                            # FWHM from the first target and its comparison stars
                            st0 = active[0]
                            stars_to_fit = []
                            tx, ty = wcs.world_to_pixel(SkyCoord(ra=st0['ra']*u.deg, dec=st0['dec']*u.deg, frame='icrs'))
                            stars_to_fit.append({'id': 'Target', 'x': tx + 1.0, 'y': ty + 1.0})
                            for idx, s in enumerate(st0['ens']):
                                sx, sy = wcs.world_to_pixel(SkyCoord(ra=s['ra']*u.deg, dec=s['dec']*u.deg, frame='icrs'))
                                stars_to_fit.append({'id': f"Ref_{idx}", 'x': sx + 1.0, 'y': sy + 1.0})
                            median_fwhm = refine_coordinates_psf(data, stars_to_fit, 15, aperture_radius, 60000, 0, print_psf_fitting=print_psf_fitting)
                            _SESSION_FWHM_CACHE[fwhm_cache_key] = median_fwhm
                        except Exception: median_fwhm = None

                    if use_flexible_aperture and median_fwhm:
                        curr_ap = median_fwhm * aperture_fwhm_factor
                        curr_ann_in = curr_ap + annulus_inner_gap
                        curr_ann_out = curr_ann_in + annulus_width
                    else:
                        curr_ap, curr_ann_in, curr_ann_out = aperture_radius, annulus_inner, annulus_outer

            # v4.16: effective gain of this frame (gain x N for averaged stacks)
            from python.noise import effective_gain
            g_eff, _ = effective_gain(gain, {'STACKCNT': frame_stackcnt}, stack_mode)
            # cache key includes the noise settings so changed gain/stack mode/factor are re-measured
            # v5.23: also the centroid settings and the file's modification time
            key_prefix = _key_prefix(fpath, g_eff, sky_noise_factor, _caltag, _mt, centroid_initial_radius, centroid_tracking_shift)

            def get_cached_measurement(ra, dec, ap, ann_in, ann_out, data, wcs, max_shift=4.0):
                """measure_star() result for one star in this frame, memoised in _SESSION_PHOT_CACHE
                (key: file + noise/centroid settings + mtime, position, aperture radii), so a rerun with
                other comparison stars or modes measures only what is new. None if the frame data
                are not loaded and the value is not cached."""
                nonlocal cache_hits
                key = (key_prefix, round(ra, 6), round(dec, 6), round(ap, 2), round(ann_in, 2), round(ann_out, 2))
                if key in _SESSION_PHOT_CACHE:
                    cache_hits += 1
                    return _SESSION_PHOT_CACHE[key]
                if data is None: return None
                sig_w = max(median_fwhm / 2.355, 1.0) if (median_fwhm and np.isfinite(median_fwhm)) else 1.5
                res = measure_star(data, wcs, ra, dec, ap, ann_in, ann_out, g_eff, max_shift, sky_noise_factor, sig_w)
                _SESSION_PHOT_CACHE[key] = res
                return res

            def _lock_pos(res_, wcs_):
                """v5.29: sky position of a measured centroid (the 'lock' of a star), remembered in the
                cached measurement - a rerun from the session cache (no image loaded) locks the star at the
                same place; before, it stayed unlocked there and the next frames' keys missed the cache, so
                almost every frame was measured again. None if neither is available."""
                if wcs_ is not None:
                    c_ = wcs_.pixel_to_world(res_['x'], res_['y'])
                    res_['_lock'] = (float(c_.ra.deg), float(c_.dec.deg))
                return res_.get('_lock')

            def _neighbour_frame(st, target_res, ensemble_res, check_star, wcs, data):
                """v5.21: neighbour-corrected copies of the target/comparison/check measurements of this frame
                (ensemble_res entries updated in place). Returns (target_res, check_res or None, correction
                of the target in mag)."""
                from python import neighbours as nb
                offs = []
                for r in ensemble_res:
                    ra0, dec0 = st['orig'].get(id(r['_s']), (r['_s']['ra'], r['_s']['dec']))
                    xw, yw = wcs.world_to_pixel_values(ra0, dec0)
                    offs.append((r['_res']['x'] - float(xw), r['_res']['y'] - float(yw)))
                off = tuple(np.median(np.array(offs), axis=0)) if offs else (0.0, 0.0)
                items = [{'x': r['_res']['x'], 'y': r['_res']['y'], 'flux': r['flux'], 'err': r['flux_err'],
                          'mag_std': r['mag_std'], 'fixed': False} for r in ensemble_res]
                psf = nb_mode == 'psf'

                def place(res_, ra0, dec0):
                    # PSF: at the position predicted from the comparison stars (fixed) - a centroid that went
                    # to a neighbour cannot pull the fit away; catalogue: at the aperture position
                    if psf:
                        xw, yw = wcs.world_to_pixel_values(ra0, dec0)
                        return {'x': float(xw) + off[0], 'y': float(yw) + off[1], 'flux': res_['net_flux'],
                                'err': res_['flux_err'], 'fixed': True}
                    return {'x': res_['x'], 'y': res_['y'], 'flux': res_['net_flux'], 'err': res_['flux_err']}
                items.append(place(target_res, st['ra0'], st['dec0']))
                try:                                     # centroid far from the catalogue position: on a neighbour?
                    xw_, yw_ = wcs.world_to_pixel_values(st['ra0'], st['dec0'])
                    if np.hypot(target_res['x'] - float(xw_) - off[0], target_res['y'] - float(yw_) - off[1]) > median_fwhm:
                        st['nb_far'] = st.get('nb_far', 0) + 1
                except Exception:
                    pass
                chk_res = None
                if check_star:
                    c_ms = centroid_tracking_shift if check_star.get('locked') else centroid_initial_radius
                    chk_res = get_cached_measurement(check_star['ra'], check_star['dec'], curr_ap, curr_ann_in,
                                                     curr_ann_out, data, wcs, max_shift=c_ms)
                    if chk_res and np.isfinite(chk_res.get('net_flux', np.nan)):
                        if not check_star.get('locked'):
                            c_ = wcs.pixel_to_world(chk_res['x'], chk_res['y'])
                            check_star['ra'], check_star['dec'] = float(c_.ra.deg), float(c_.dec.deg)
                            check_star['locked'] = True
                        items.append(place(chk_res, *st['orig'].get(id(check_star), (check_star['ra'], check_star['dec']))))
                    else:
                        chk_res = None
                        items.append(None)
                else:
                    items.append(None)
                try:
                    out, _info = nb.adjust(nb_mode, data, wcs, items, list(range(len(ensemble_res))), field or [],
                                           curr_ap, median_fwhm, offset=off, gain=g_eff,
                                           saturation=nb.saturation_level(data, hdr_for_hjd, stack_mode, frame_flat),
                                           key=(fpath, round(float(median_fwhm), 2)), log=print)
                except Exception as e_:
                    print(f"  - {os.path.basename(fpath)}: neighbour correction failed ({e_}) - aperture values used")
                    return target_res, None, None

                def corrected(res_, o_):
                    if res_ is None or o_ is None:
                        return res_
                    r2 = dict(res_)
                    F_, E_ = float(o_['flux']), float(o_['err'])
                    r2['net_flux'], r2['flux_err'] = F_, E_
                    r2['mag_inst'] = -2.5 * np.log10(F_) if F_ > 0 else np.nan
                    r2['snr'] = F_ / E_ if (E_ > 0 and F_ > 0) else 0.0
                    r2['mag_err'] = 1.0857 / r2['snr'] if r2['snr'] > 0 else np.nan
                    return r2
                for r, o_ in zip(ensemble_res, out[:len(ensemble_res)]):
                    if o_ is None:
                        continue
                    r2 = corrected(r['_res'], o_)
                    if not np.isfinite(r2['mag_inst']):
                        continue
                    r['flux'], r['flux_err'], r['snr'], r['mag_err'] = r2['net_flux'], r2['flux_err'], r2['snr'], r2['mag_err']
                    r['zv'] = r['mag_std'] - ((r2['mag_inst'] - k_coeff * _am(airmass)) + coeff_term * r['_bv'])
                t2 = corrected(target_res, out[len(ensemble_res)])
                corr = None
                if t2 is not target_res and target_res['net_flux'] > 0 and t2['net_flux'] > 0:
                    corr = float(-2.5 * np.log10(t2['net_flux'] / target_res['net_flux']))
                    nb_stats.append(corr)
                c2 = corrected(chk_res, out[len(ensemble_res) + 1]) if chk_res is not None else None
                return t2, c2, corr

            def process_target(st):
                """Measure one target (with its ensemble/check star) in the current frame."""
                target_ra, target_dec, target_locked = st['ra'], st['dec'], st['locked']
                ensemble_stars, check_star, target_bv = st['ens'], st['check'], st['bv']
                lc_mode, results = st['mode'], st['results']
                hjd = st.pop('_hjd', None)       # v5.26: computed for all targets of the frame at once
                if hjd is None:                 # v5.23: noted; the AAVSO file then says #DATE=JD
                    print(f"  HJD not computable for {os.path.basename(fpath)} - JD used.")
                    hjd = jd
                try:
                    _process(target_ra, target_dec, target_locked, ensemble_stars, check_star,
                             target_bv, lc_mode, results, hjd, st)
                except Exception as e:
                    print(f"  - {os.path.basename(fpath)} / {st['name']}: {e}")

            def _process(target_ra, target_dec, target_locked, ensemble_stars, check_star,
                         target_bv, lc_mode, results, hjd, st):
                """One frame of one target: measure the target, the comparison ensemble and the check
                star, form the differential magnitude (ensemble: weighted mean of the comparison
                zero points, 3-sigma clipped; optional colour transformation with the setup
                coefficient - AAVSO CCD Photometry Guide; Henden & Kaitchuck, Astronomical
                Photometry) and append the row to `results`. Frames without the target, or where
                the target measurement fails, are counted in `st` and skipped."""
                try:
                    # v4.20: target not on this image (other pointing / other night) -> skip quietly
                    if wcs is not None and data is not None:
                        try:
                            _tx, _ty = wcs.world_to_pixel(SkyCoord(ra=target_ra*u.deg, dec=target_dec*u.deg, frame='icrs'))
                            _ny, _nx = data.shape
                            if not (np.isfinite(_tx) and np.isfinite(_ty)) or _tx < 0 or _ty < 0 or _tx > _nx - 1 or _ty > _ny - 1:
                                st['n_off'] = st.get('n_off', 0) + 1
                                return
                        except Exception:
                            pass
                    # Measure Target
                    t_max_shift = centroid_tracking_shift if target_locked else centroid_initial_radius
                    target_res = get_cached_measurement(target_ra, target_dec, curr_ap, curr_ann_in, curr_ann_out, data, wcs, max_shift=t_max_shift)
                    if target_res and not np.isnan(target_res['mag_inst']) and not target_locked:
                        lp_ = _lock_pos(target_res, wcs if data is not None else None)
                        if lp_ is not None:
                            target_ra, target_dec = lp_
                            target_locked = True
                
                    # Measure Ensemble
                    _sat_lev, _sat_txt, _ = frame_rule
                    if _sat_txt not in st.setdefault('sat_rules', []):     # v5.34: report the rule used
                        st['sat_rules'].append(_sat_txt)
                        LAST_SAT_RULES.setdefault(st['name'], []).append(_sat_txt)
                        print(f"  {st['name']}: comparison stars count as saturated from a peak of {_sat_txt}")
                    ensemble_res = []
                    for s in ensemble_stars:
                        s_max_shift = centroid_tracking_shift if s.get('locked') else centroid_initial_radius
                        res = get_cached_measurement(s['ra'], s['dec'], curr_ap, curr_ann_in, curr_ann_out, data, wcs, max_shift=s_max_shift)
                        # v5.23: a comparison star whose peak reaches the saturation level is left out
                        # of this frame (before it biased the zero point of exactly the good-seeing frames)
                        if res and _sat_lev and res.get('peak', 0.0) >= _sat_lev:
                            st.setdefault('sat_frames', {})
                            st['sat_frames'][s['name']] = st['sat_frames'].get(s['name'], 0) + 1
                            continue
                        if res and not np.isnan(res['mag_inst']):
                            if not s.get('locked'):
                                lp_ = _lock_pos(res, wcs if data is not None else None)
                                if lp_ is not None:
                                    s['ra'], s['dec'] = lp_
                                    s['locked'] = True
                        
                            m_inst_corr = res['mag_inst'] - (k_coeff * _am(airmass))
                            safe_ens_bv = s['bv_std'] if s.get('bv_std') is not None and not np.isnan(s.get('bv_std', 0.0)) else 0.0
                            zv_i = s['mag_std'] - (m_inst_corr + coeff_term * safe_ens_bv)
                            ensemble_res.append({
                                'name': s['name'],
                                'mag_std': s['mag_std'],
                                'zv': zv_i,
                                'snr': res['snr'],
                                'mag_err': res['mag_err'],
                                'flux': res['net_flux'],
                                'flux_err': res['flux_err'],
                                '_res': res, '_s': s, '_bv': safe_ens_bv
                            })

                    # v5.21: light of neighbouring stars (catalogue subtraction or PSF photometry)
                    check_pre, nb_corr = None, None
                    if (nb_mode != 'none' and lc_mode == 'calibrated' and data is not None and wcs is not None
                            and target_res and ensemble_res and median_fwhm and np.isfinite(median_fwhm)):
                        target_res, check_pre, nb_corr = _neighbour_frame(
                            st, target_res, ensemble_res, check_star, wcs, data)

                    if lc_mode != 'calibrated':
                        # ---------------------------------------------------------
                        # UNCALIBRATED MODES: 'raw' (target ADU) / 'relative' (ADU ratio)
                        # Catalogue magnitudes, B-V, colour terms and extinction are
                        # NOT used here.
                        # ---------------------------------------------------------
                        if not target_res or target_res.get('net_flux') is None or not np.isfinite(target_res['net_flux']):
                            print(f"  - {os.path.basename(fpath)}: Target star could not be measured.")
                        elif lc_mode == 'relative' and not ensemble_res:
                            print(f"  - {os.path.basename(fpath)}: No ensemble stars could be measured.")
                        else:
                            # Check star (optional)
                            check_res = None
                            if check_star:
                                c_max_shift = centroid_tracking_shift if check_star.get('locked') else centroid_initial_radius
                                check_res = get_cached_measurement(check_star['ra'], check_star['dec'], curr_ap, curr_ann_in, curr_ann_out, data, wcs, max_shift=c_max_shift)
                                if check_res and not np.isnan(check_res['mag_inst']) and not check_star.get('locked'):
                                    lp_ = _lock_pos(check_res, wcs if data is not None else None)
                                    if lp_ is not None:
                                        check_star['ra'], check_star['dec'] = lp_
                                        check_star['locked'] = True
                                if check_res and not np.isfinite(check_res.get('net_flux', np.nan)):
                                    check_res = None

                            F_t = float(target_res['net_flux'])
                            sF_t = float(target_res['flux_err'])

                            if lc_mode == 'raw':
                                scale = 1.0
                                if flux_per_second:
                                    try:
                                        et = float(frame_exptime)
                                    except (TypeError, ValueError):
                                        et = 0.0
                                    if et > 0:
                                        scale = 1.0 / et
                                    else:
                                        print(f"  - {os.path.basename(fpath)}: EXPTIME missing/zero, flux left in ADU.")
                                y, sy = F_t * scale, sF_t * scale
                                ens_flux, ens_flux_err = np.nan, np.nan
                                check_flux = check_res['net_flux'] * scale if check_res else np.nan
                                check_flux_err = check_res['flux_err'] * scale if check_res else np.nan
                                # Reference stars are measured for display only
                                ref_fluxes = {r['name']: r['flux'] * scale for r in ensemble_res}
                            else:  # relative
                                S = float(np.sum([r['flux'] for r in ensemble_res]))
                                sS = float(np.sqrt(np.sum([r['flux_err']**2 for r in ensemble_res])))
                                if S <= 0:
                                    print(f"  - {os.path.basename(fpath)}: Ensemble flux <= 0, frame skipped.")
                                    return
                                y = F_t / S
                                # Uncorrelated error propagation for a ratio
                                sy = np.sqrt((sF_t / S)**2 + (F_t * sS / S**2)**2)
                                ens_flux, ens_flux_err = S, sS
                                if check_res:
                                    Fc = check_res['net_flux']
                                    check_flux = Fc / S
                                    check_flux_err = np.sqrt((check_res['flux_err'] / S)**2 + (Fc * sS / S**2)**2)
                                else:
                                    check_flux, check_flux_err = np.nan, np.nan
                                # Diagnostics for each reference star: flux relative to the
                                # sum of the OTHER reference stars (leave-one-out).
                                ref_fluxes = {}
                                if len(ensemble_res) >= 2:
                                    for r in ensemble_res:
                                        S_other = S - r['flux']
                                        ref_fluxes[r['name']] = r['flux'] / S_other if S_other > 0 else np.nan

                            def _to_mag(v):
                                return -2.5 * np.log10(v) if (v is not None and np.isfinite(v) and v > 0) else np.nan

                            mag_val = _to_mag(y)
                            mag_err_val = 1.0857 * sy / y if (np.isfinite(mag_val) and y > 0) else np.nan
                            ref_mags = {k: _to_mag(v) for k, v in ref_fluxes.items()}

                            if verbose and i < 3:
                                unit = ('ADU/s' if (lc_mode == 'raw' and flux_per_second) else 'ADU') if lc_mode == 'raw' else 'ratio'
                                print(f"\n--- Diagnostic (Image {i+1}: {os.path.basename(fpath)}) [{lc_mode}] ---")
                                print(f"  Target net flux: {F_t:.1f} +/- {sF_t:.1f} ADU (SNR={target_res['snr']:.1f})")
                                if lc_mode == 'relative':
                                    print(f"  Ensemble ({len(ensemble_res)} stars): sum flux = {ens_flux:.1f} +/- {ens_flux_err:.1f} ADU")
                                print(f"  RESULT: {y:.6g} +/- {sy:.3g} {unit}")
                                print("------------------------------------------------------\n")

                            results.append({
                                'file': os.path.basename(fpath),
                                'date_ut': ut_date(jd), 'ut_mid': ut_hms(jd),
                                'jd': jd,
                                'hjd': hjd,
                                'airmass': airmass,
                                'exptime': frame_exptime,
                                'lc_mode': lc_mode,
                                'flux_unit': ('ADU/s' if flux_per_second else 'ADU') if lc_mode == 'raw' else 'ratio',
                                'flux': y,
                                'flux_err': sy,
                                'target_adu': F_t,
                                'target_adu_err': sF_t,
                                'mag': mag_val,          # instrumental (raw) or differential instrumental (relative)
                                'mag_err': mag_err_val,
                                'check_flux': check_flux,
                                'check_flux_err': check_flux_err,
                                'check_mag': _to_mag(check_flux),
                                'snr': target_res['snr'],
                                'fwhm': median_fwhm if median_fwhm else np.nan,
                                'ens_flux': ens_flux,
                                'ens_flux_err': ens_flux_err,
                                'zp_avg': np.nan,
                                'zp_err': np.nan,
                                'n_ensemble': len(ensemble_res) if lc_mode == 'relative' else 0,
                                '_ens_members': {r['name']: (r['flux'], r['flux_err']) for r in ensemble_res},
                                'ref_fluxes': ref_fluxes,
                                'ref_mags': ref_mags
                            })

                    elif target_res and ensemble_res:
                        if np.isnan(target_res['mag_inst']):
                            print(f"  - {os.path.basename(fpath)}: Target measurement returned NaN")
                            return
                    
                        # 4. Ensemble Calibration Logic
                        # v5.23: weighted mean of the zero points, 3-sigma clipping with >= 3 stars, error
                        # from scatter and photometric errors (python/noise.ensemble_zero_point); before:
                        # plain mean, no clipping, 0.01 for a single star
                        from python.noise import ensemble_zero_point
                        zvs = [r['zv'] for r in ensemble_res]
                        zv_avg, zv_err, _keep = ensemble_zero_point(zvs, [r['mag_err'] for r in ensemble_res])
                        if not _keep.all():
                            _out = [r['name'] for r, k_ in zip(ensemble_res, _keep) if not k_]
                            st.setdefault('zp_clipped', {})
                            for n_ in _out:
                                st['zp_clipped'][n_] = st['zp_clipped'].get(n_, 0) + 1
                        zv_std = np.std(np.asarray(zvs)[_keep], ddof=1) if _keep.sum() > 1 else 0.0
                
                        # Safely handle NaN in B-V values which would propagate even if coeff_term is 0
                        safe_tbv = target_bv if target_bv is not None and not np.isnan(target_bv) else 0.0
                
                        # Target Calibration
                        v_target_corr = target_res['mag_inst'] - (k_coeff * _am(airmass))
                        v_target_std = v_target_corr + coeff_term * safe_tbv + zv_avg
                
                        # Total uncertainty
                        total_mag_err = np.sqrt(target_res['mag_err']**2 + zv_err**2)

                        if verbose and i < 3:
                            print(f"\n--- Diagnostic (Image {i+1}: {os.path.basename(fpath)}) ---")
                            print(f"  Target Inst: {target_res['mag_inst']:.4f} | Corr: {v_target_corr:.4f}")
                            print(f"  Ensemble ({len(ensemble_res)} stars): ZP_avg = {zv_avg:.4f} +/- {zv_err:.4f} (std={zv_std:.4f})")
                            for r in ensemble_res:
                                print(f"    * {r['name']}: ZP={r['zv']:.4f}, SNR={r['snr']:.1f}")
                            print(f"  FINAL MAG:   {v_target_std:.4f} +/- {total_mag_err:.4f}")
                            print("------------------------------------------------------\n")
                
                        # 5. Check Star Calibration
                        check_mag_std = np.nan
                        check_inst = np.nan
                        if check_star:
                            c_max_shift = centroid_tracking_shift if check_star.get('locked') else centroid_initial_radius
                            check_res = check_pre if check_pre is not None else get_cached_measurement(check_star['ra'], check_star['dec'], curr_ap, curr_ann_in, curr_ann_out, data, wcs, max_shift=c_max_shift)
                            if check_res and not np.isnan(check_res['mag_inst']):
                                if not check_star.get('locked'):
                                    lp_ = _lock_pos(check_res, wcs if data is not None else None)
                                    if lp_ is not None:
                                        check_star['ra'], check_star['dec'] = lp_
                                        check_star['locked'] = True
                            
                                check_inst = float(check_res['mag_inst'])
                                c_inst_corr = check_res['mag_inst'] - (k_coeff * _am(airmass))
                                safe_check_bv = check_star['bv_std'] if check_star.get('bv_std') is not None and not np.isnan(check_star.get('bv_std', 0.0)) else 0.0
                                check_mag_std = c_inst_corr + coeff_term * safe_check_bv + zv_avg

                        # 6. Reference Stars Calibration (for stats)
                        ref_mags = {}
                        for r in ensemble_res:
                            ref_mags[r['name']] = r['mag_std'] - r['zv'] + zv_avg

                        results.append({
                            'file': os.path.basename(fpath),
                            'date_ut': ut_date(jd), 'ut_mid': ut_hms(jd),
                            'jd': jd,
                            'hjd': hjd,
                            'airmass': airmass,
                            'exptime': frame_exptime,          # v5.6: for combining (time of a group)
                            'mag': v_target_std,
                            'mag_err': total_mag_err,
                            'check_mag': check_mag_std,
                            'snr': target_res['snr'],
                            'fwhm': median_fwhm if median_fwhm else np.nan,
                            'zp_avg': zv_avg,
                            'zp_err': zv_err,
                            'n_ensemble': len(ensemble_res),
                            'ref_mags': ref_mags,
                            # v5.28: instrumental magnitudes (-2.5 log10 net flux) of the comparison star (only
                            # with exactly ONE comparison star) and of the check star - CMAG / KMAG of the AAVSO
                            # Extended Format for a single comparison star
                            'comp_inst': (float(-2.5 * np.log10(ensemble_res[0]['flux']))
                                          if len(ensemble_stars) == 1 and ensemble_res[0]['flux'] > 0 else np.nan),
                            'check_inst': check_inst,
                            # v5.34: per-star zero points and the target's own error, for the run-level
                            # comparison-star check (python/ensemble_check.py); removed before returning
                            '_zv': {r['name']: (float(r['zv']), float(r['mag_err'])) for r in ensemble_res},
                            '_t_err': float(target_res['mag_err']),
                            '_pk': {r['name']: float(r['_res'].get('peak', np.nan)) for r in ensemble_res},
                            **({'nb_corr_mag': nb_corr} if nb_corr is not None else {})
                        })
                    else:
                        if not target_res: print(f"  - {os.path.basename(fpath)}: Target star could not be centroided.")
                        if not ensemble_res: print(f"  - {os.path.basename(fpath)}: No ensemble stars could be measured.")
                    
                finally:
                    # keep refined (locked) position for the next frame
                    st['ra'], st['dec'], st['locked'] = target_ra, target_dec, target_locked

            run_rule_levels.append(frame_rule[0])
            run_flat_tops.extend(frame_flat or [])
            # v5.26: HJD of all targets of this frame in one call (was one astropy call per target)
            if active:
                _hj = get_hjd([s_['ra'] for s_ in active], [s_['dec'] for s_ in active],
                              hdr_for_hjd, hjd_lat, hjd_lon)
                if _hj is not None:
                    for s_, h_ in zip(active, np.atleast_1d(_hj)):
                        s_['_hjd'] = float(h_) if np.isfinite(h_) else None
            for st in active:
                process_target(st)
                    
            if (i+1) % 10 == 0:
                cache_msg = f" ({cache_hits} star measurements retrieved from session cache)" if cache_hits > 0 else ""
                print(f"Processed {i+1}/{len(fits_files)} images...{cache_msg}")
                
        except Exception as e:
            print(f"Skipping {fpath}: {e}")

    for st in states:
        if st.get('nb_far'):
            print(f"WARNING: in {st['nb_far']} frame(s) the target's centroid is more than 1 FWHM from its catalogue "
                  f"position - probably a neighbour was measured. "
                  + ("PSF photometry used the predicted position." if nb_mode == 'psf' else
                     "Use 'Faint target' (fixed position) or PSF photometry."))
    if nb_stats:
        print(f"Neighbour light ({nb_mode}): target corrected by {np.median(nb_stats):+.3f} mag (median of "
              f"{len(nb_stats)} frames; range {np.min(nb_stats):+.3f} .. {np.max(nb_stats):+.3f})")

    if update_progress:
        update_progress(100)

    # v5.34: saturation level of the run from flat-topped stars (setups without a measured limit, e.g.
    # MWT frames calibrated by MaxIm: 33 000-37 000 ADU on some nights) - python/saturation_level.py
    from python.saturation_level import auto_limit
    _auto, _auto_txt = auto_limit(run_flat_tops, run_rule_levels)
    # v5.34: run-level comparison-star check and new zero points (calibrated mode)
    for st in states:
        LAST_COMP_CHECK.pop(st['name'], None)
        if st['error'] or st['mode'] != 'calibrated' or not st['results']:
            continue
        rows = st['results']
        changed = _apply_auto_saturation(st, rows, _auto, _auto_txt) if _auto else False
        if comp_check and len(st['ens']) >= 3:
            _apply_comp_check(st, rows)
        elif changed:
            from python.ensemble_check import recompute_rows
            recompute_rows([r for r in rows if r.get('_zv_changed')])
        for r in rows:
            for k_ in ('_zv', '_t_err', '_pk', '_zv_changed'):
                r.pop(k_, None)

    def _finalise(results, lc_mode):
        """Sort the rows by time, correct the relative-flux ensemble for frames with missing
        comparison stars, reject single-frame outliers (> 3 sigma AND a minimum jump) and return
        (results, status text) - (None, reason) if nothing was measured."""
        if not results:
            status = "Cancelled." if cancel_event is not None and cancel_event.is_set() else "No data successfully processed."
            return None, status
        
        # Sort by time FIRST so we can do temporal outlier rejection
        results.sort(key=lambda x: x['hjd'])
    
        # v4.20 relative mode: frames in which not all comparison stars could be measured
        # (e.g. a star outside the image on another night) would make the ensemble sum
        # smaller and the ratio jump. Their ensemble sum is scaled up by the share the
        # missing stars have in the complete ensemble (median over complete frames).
        if lc_mode == 'relative':
            names = sorted({n for r in results for n in r.get('_ens_members', {})})
            complete = [r for r in results if len(r.get('_ens_members', {})) == len(names)]
            if names and complete and len(complete) < len(results):
                share = {}
                for n in names:
                    share[n] = float(np.median([r['_ens_members'][n][0] / r['ens_flux'] for r in complete
                                                if r['ens_flux'] > 0]))
                for r in results:
                    mem = r.get('_ens_members', {})
                    if len(mem) == len(names):
                        r['ens_complete'] = True
                        continue
                    frac = sum(share[n] for n in mem)
                    r['ens_complete'] = False
                    if not (frac > 0.05):
                        r['flux'] = r['flux_err'] = np.nan
                        continue
                    S, sS = r['ens_flux'] / frac, r['ens_flux_err'] / frac
                    F_t, sF_t = r['target_adu'], r['target_adu_err']
                    r['flux'] = F_t / S
                    r['flux_err'] = np.sqrt((sF_t / S) ** 2 + (F_t * sS / S ** 2) ** 2)
                    r['ens_flux'], r['ens_flux_err'] = S, sS
                    if np.isfinite(r.get('check_flux', np.nan)):
                        r['check_flux'] *= frac
                        r['check_flux_err'] *= frac
                        r['check_mag'] = -2.5 * np.log10(r['check_flux']) if r['check_flux'] > 0 else np.nan
                    r['mag'] = -2.5 * np.log10(r['flux']) if r['flux'] > 0 else np.nan
                    r['mag_err'] = 1.0857 * r['flux_err'] / r['flux'] if r['flux'] > 0 else np.nan
            for r in results:
                r.pop('_ens_members', None)

        for r in results:          # internal bookkeeping, not for the CSV (all modes)
            r.pop('_ens_members', None)

        # Relative mode: also provide a transparency-corrected target flux in ADU,
        # i.e. the ratio rescaled by the mean ensemble flux of the whole run.
        if lc_mode == 'relative':
            ens_vals = np.array([r['ens_flux'] for r in results], dtype=float)
            mean_S = np.nanmean(ens_vals) if np.any(np.isfinite(ens_vals)) else np.nan
            for r in results:
                r['flux_corr_adu'] = r['flux'] * mean_S
                r['flux_corr_adu_err'] = r['flux_err'] * mean_S

        # Outlier Flagging (Rolling Median of 5 to preserve true stellar variations)
        # Calibrated mode works in magnitudes (threshold >= 0.05 mag).
        # Raw/relative modes work in flux (threshold >= 5 % of the median flux),
        # so that frames with zero/negative net flux are still handled.
        if lc_mode == 'calibrated':
            vals = np.array([r['mag'] for r in results], dtype=float)
            min_jump = 0.05
            min_std = 0.005
        else:
            vals = np.array([r['flux'] for r in results], dtype=float)
            med_abs = abs(np.nanmedian(vals)) if np.any(np.isfinite(vals)) else 0.0
            min_jump = 0.05 * med_abs
            min_std = 0.005 * med_abs

        finite = np.isfinite(vals)
        if len(vals) > 5 and np.sum(finite) > 5:
            # Fill non-finite values with the median so the rolling window works
            work = np.where(finite, vals, np.nanmedian(vals))
            # Pad with edge values for the rolling window
            padded = np.pad(work, (2, 2), mode='edge')
            rolling_median = np.array([np.median(padded[i:i+5]) for i in range(len(work))])
            diffs = work - rolling_median

            # Calculate robust standard deviation using Median Absolute Deviation (MAD)
            mad = np.median(np.abs(diffs - np.median(diffs)))
            robust_std = 1.4826 * mad

            # Fallback to standard deviation if MAD is too small (e.g., perfectly flat light curve)
            if robust_std < min_std:
                robust_std = np.std(diffs, ddof=1)

            # Minimum threshold to avoid over-flagging very clean data
            # We require at least a 3-sigma deviation AND a minimum absolute jump
            threshold = max(3 * robust_std, min_jump)

            for i, r in enumerate(results):
                if not finite[i] or abs(diffs[i]) > threshold:
                    r['flag'] = 'SUSPECT'
                else:
                    r['flag'] = 'OK'
        else:
            for i, r in enumerate(results):
                r['flag'] = 'OK' if finite[i] else 'SUSPECT'

        return results, "Success"

    out = []
    for st in states:
        if st['error']:
            out.append((None, st['error']))
        else:
            res, msg = _finalise(st['results'], st['mode'])
            n_off = st.get('n_off', 0)
            if n_off:
                if res is None:
                    msg = f"target outside the image in all {n_off} measured frame(s)"
                else:
                    print(f"  {st['name']}: outside the image in {n_off} frame(s) - skipped there.")
            # v5.23: comparison stars left out (saturated / clipped from the zero point)
            if st.get('comp_check'):
                st.pop('zp_clipped', None)     # v5.34: replaced by the run-level report
            for key_, what_ in (('sat_frames', 'saturated (peak at or above the saturation limit above) - left out'),
                                ('zp_clipped', 'more than 3 sigma off the ensemble zero point - left out')):
                for n_, c_ in sorted((st.get(key_) or {}).items()):
                    print(f"  {st['name']}: comparison star {n_} {what_} in {c_} frame(s).")
            out.append((res, msg))
    return out

def count_nights(jds, gap_days=0.3):
    """Number of observing nights (groups of observations separated by > gap_days)."""
    t = np.sort(np.asarray([j for j in jds if j and np.isfinite(j)], dtype=float))
    return int(1 + np.sum(np.diff(t) > gap_days)) if t.size else 0


def date_label(jds):
    """UT date of the first observation ('2026-04-13'); for data spanning more than
    one night 'first_to_last' ('2026-04-13_to_2026-05-02'). v4.20"""
    from astropy.time import Time as _T
    t = [j for j in jds if j and np.isfinite(j)]
    if not t:
        return "nodate"
    d0 = _T(min(t), format='jd').datetime.strftime('%Y-%m-%d')
    if count_nights(t) <= 1:
        return d0
    return d0 + "_to_" + _T(max(t), format='jd').datetime.strftime('%Y-%m-%d')


def save_aavso_report(results, output_path, target_name, filter_name, obs_code, 
                      comp_name="ENSEMBLE", comp_mag="na", check_name="na",
                      trans="NO", software_version=None, comments="na", notes="na", chart="na"):
    """ Generates a report in AAVSO Extended Format
    (https://www.aavso.org/aavso-extended-file-format).
    v5.9: a row (dict) may override per observation: 'aavso_filter' (FILT), 'group' (GROUP),
    'cname'/'cmag', 'kname' and 'notes' - used for multi-filter submission files. KMAG is the row's
    measured 'check_mag' (v5.29: the unused check_mag parameter and 'kmag_ref' removed). """
    try:
        def _inst(v):
            try:
                v = float(v)
            except (TypeError, ValueError):
                return "na"
            return v if np.isfinite(v) else "na"

        def fmt_mag(val, precision=3):
            if val is None or val == "" or str(val).lower() in ("none", "nan"):
                return "na"
            if isinstance(val, (int, float)) and not np.isnan(val):
                return f"{val:.{precision}f}"
            return str(val)

        # v5.23: if the HJD could not be computed for a point (it then holds the JD), the whole file
        # is written in JD - one #DATE type per file (https://www.aavso.org/aavso-extended-file-format)
        date_is_jd = any(isinstance(r.get('jd'), (int, float)) and r.get('hjd') == r.get('jd') for r in results)
        with open(output_path, 'w', newline='') as f:
            f.write("#TYPE=Extended\n")
            f.write(f"#OBSCODE={obs_code}\n")
            f.write(f"#SOFTWARE=Calibra {software_version or __version__}\n")
            f.write("#DELIM=,\n")
            f.write("#DATE=JD\n" if date_is_jd else "#DATE=HJD\n")
            f.write("#OBSTYPE=CCD\n")
            f.write(f"#TRANS={trans}\n")
            f.write(f"#COMMENTS={comments}\n")
            f.write("#NAME,DATE,MAG,MERR,FILT,TRANS,MTYPE,CNAME,CMAG,KNAME,KMAG,AMASS,GROUP,CHART,NOTES\n")
            
            # v5.9.3: the delimiter is a comma - no text field may contain one (AAVSO rejects the file:
            # 'Length of names argument (15) does not match number of table columns (16)')
            def txt(v):
                v = str(v if v is not None else "na").replace(",", ";").replace("\n", " ").replace("\r", " ").strip()
                return v or "na"
            target_name = txt(target_name)
            chart_val = txt(chart if chart and str(chart).strip() else "na")

            for r in results:
                # v4.44: upper limit ("fainter than") of a faint-target point -> "<mag", MERR na
                if r.get('upper_limit'):
                    lim = r.get('mag_limit')
                    if not isinstance(lim, (int, float)) or not np.isfinite(lim):
                        continue
                    r = dict(r, mag=lim, mag_err=np.nan)
                elif not isinstance(r.get('mag'), (int, float)) or not np.isfinite(r['mag']):
                    continue
                # Format: Name, Date, Mag, Merr, Filt, Trans, Mtype, Cname, Cmag, Kname, Kmag, Amass, Group, Chart, Notes
                # Date: 5 digits, Mag: 3 digits, Merr: 4 digits
                mag_str = ("<" if r.get('upper_limit') else "") + f"{r['mag']:.3f}"
                err_str = f"{r['mag_err']:.4f}" if np.isfinite(r['mag_err']) else "na"
                date_str = f"{(r['jd'] if date_is_jd else r['hjd']):.5f}"
                c_mag_str = fmt_mag(r.get('cmag', comp_mag), 3)
                
                # Frame-specific measured check magnitude. v5.23: 'na' if the check star was not
                # measured in this frame (before, the catalogue value was written as if measured)
                k_val = r.get('check_mag', np.nan)
                if k_val is None or not isinstance(k_val, (int, float)) or np.isnan(k_val):
                    k_val = "na"
                k_mag_str = fmt_mag(k_val, 3)
                # v5.28: ONE comparison star -> CMAG and KMAG are the INSTRUMENTAL magnitudes of the comparison
                # and check star (AAVSO Extended Format field definitions); before, CMAG was the catalogue and
                # KMAG the calculated magnitude. An ensemble keeps CNAME=ENSEMBLE, CMAG=na and the calculated
                # check magnitude in KMAG (format's ensemble section).
                if str(r.get('cname', comp_name)).strip().upper() not in ('ENSEMBLE', 'NA', ''):
                    c_mag_str = fmt_mag(_inst(r.get('comp_inst')), 3)
                    k_mag_str = fmt_mag(_inst(r.get('check_inst')), 3)
                
                line = f"{target_name},{date_str},{mag_str},{err_str},{txt(r.get('aavso_filter', filter_name))},{trans},STD,"
                am = r.get('airmass', np.nan)
                am_str = f"{am:.3f}" if isinstance(am, (int, float)) and np.isfinite(am) else "na"
                try:
                    nf = int(float(r.get('n_frames', 1) or 1))
                except (TypeError, ValueError):
                    nf = 1
                line_notes = txt(str(r.get('notes', notes)) + (f" | {nf} frames combined" if nf > 1 else ""))
                grp = txt(str(r.get('group', 'na') or 'na')[:5])
                line += (f"{txt(r.get('cname', comp_name))},{txt(c_mag_str)},{txt(r.get('kname', check_name))},{txt(k_mag_str)},"
                         f"{am_str},{grp},{chart_val},{line_notes}\n")
                f.write(line)
        return True
    except Exception as e:
        print(f"Error saving AAVSO report: {e}")
        return False

def plot_light_curve(results, target_name, output_path, ax=None, visibility_state=None, plot_options=None):
    """ Plots the light curve. If ax is provided, plots to that axes.

    Works for all light-curve modes (see run_time_series_photometry):
      - calibrated : magnitudes (default y-axis inverted)
      - raw        : net flux in ADU (or ADU/s), or instrumental magnitude
      - relative   : flux ratio target / ensemble, or differential instr. magnitude
    plot_options['y_quantity'] = 'flux' | 'mag' selects the quantity for the
    raw/relative modes (default 'flux'). Calibrated mode always plots magnitudes.
    """
    if not results: return
    if visibility_state is None: visibility_state = {}
    if plot_options is None: plot_options = {}
    
    lc_mode = results[0].get('lc_mode', 'calibrated')
    if lc_mode == 'calibrated':
        y_quantity = 'mag'
    else:
        y_quantity = plot_options.get('y_quantity', 'flux')
    use_flux = (y_quantity == 'flux')
    
    if ax is None:
        # Use an object-oriented Figure (no pyplot) so this is safe to call
        # from worker threads while the Tk GUI is running.
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig = Figure(figsize=(10, 6))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
    else:
        fig = ax.figure
        fig.clear()
        ax = fig.add_subplot(111)
    
    val_key, err_key = ('flux', 'flux_err') if use_flux else ('mag', 'mag_err')
    chk_key = 'check_flux' if use_flux else 'check_mag'
    chk_err_key = 'check_flux_err' if use_flux else None
    ref_key = 'ref_fluxes' if use_flux else 'ref_mags'
    
    def _arr(key, default=np.nan):
        out = []
        for r in results:
            v = r.get(key, default) if key else default
            try:
                out.append(float(v))
            except (TypeError, ValueError):
                out.append(np.nan)
        return np.array(out, dtype=float)
    
    times = np.array([r['hjd'] for r in results])
    # v4.44: combined frames (faint target) -> horizontal bar = time span of the frames
    spans = np.array([float(r.get('t_span_min', 0.0) or 0.0) / 2880.0 if (r.get('n_frames', 1) or 1) > 1 else 0.0
                      for r in results])
    xerr_all = spans if np.any(spans > 0) else None
    mags = _arr(val_key)
    errs = _arr(err_key)
    flags = np.array([r.get('flag', 'OK') for r in results])
    finite = np.isfinite(mags)
    errs_plot = np.where(np.isfinite(errs), errs, 0.0)
    
    # JD Offset for readability
    t0 = int(min(times))
    times_rel = times - t0
    
    show_target = visibility_state.get("Target", True)
    show_check = visibility_state.get("Check Star", True)
    custom_labels = plot_options.get("custom_labels", {})
    custom_colors = plot_options.get("custom_colors", {})
    custom_symbols = plot_options.get("custom_symbols", {})
    
    if show_target:
        # Plot OK points
        ok_mask = ((flags == 'OK') | (flags == 'LIMIT')) & finite   # v4.44: in flux plots limits are ordinary points
        t_label = custom_labels.get("Target", "Target")
        t_color = custom_colors.get("Target", "darkblue")
        t_sym = custom_symbols.get("Target", "o")
        if np.any(ok_mask):
            ax.errorbar(times_rel[ok_mask], mags[ok_mask], yerr=errs_plot[ok_mask],
                         xerr=xerr_all[ok_mask] if xerr_all is not None else None,
                         fmt=t_sym, color=t_color, ecolor='gray', capsize=2, markersize=4, label=t_label)
        # v4.44: upper limits (fainter than) in magnitude plots
        if not use_flux:
            lim = np.array([float(r['mag_limit']) if r.get('upper_limit') and r.get('mag_limit') is not None else np.nan
                            for r in results], dtype=float)
            lm = np.isfinite(lim)
            if np.any(lm):
                ax.errorbar(times_rel[lm], lim[lm], xerr=xerr_all[lm] if xerr_all is not None else None,
                            fmt='v', color=t_color, mfc='none', ecolor='lightgray', markersize=7,
                            label=f"{t_label} (fainter than)")
        
        # Plot SUSPECT points
        suspect_mask = (flags == 'SUSPECT') & finite
        if np.any(suspect_mask):
            ax.errorbar(times_rel[suspect_mask], mags[suspect_mask], yerr=errs_plot[suspect_mask], 
                         fmt=t_sym, color='none', markeredgecolor='red', ecolor='red', capsize=2, markersize=6, label=f"{t_label} (SUSPECT)")

    if show_check:
        # Plot Check Star
        check_mags = _arr(chk_key)
        valid_check = np.isfinite(check_mags)
        if np.any(valid_check):
            c_label = custom_labels.get("Check Star", "Check Star")
            c_color = custom_colors.get("Check Star", "green")
            c_sym = custom_symbols.get("Check Star", "o")
            c_err = _arr(chk_err_key) if chk_err_key else None
            yerr = None
            if c_err is not None and np.any(np.isfinite(c_err[valid_check])):
                yerr = np.where(np.isfinite(c_err), c_err, 0.0)[valid_check]
            ax.errorbar(times_rel[valid_check], check_mags[valid_check], yerr=yerr,
                         fmt=c_sym, color=c_color, alpha=0.6, markersize=4, label=c_label)
                         
    # Plot Reference Stars
    all_refs = set()
    for r in results:
        if ref_key in r and isinstance(r[ref_key], dict):
            all_refs.update(r[ref_key].keys())

    # v5.1: up to 20 comparison stars - 8 named colours first (as before), then the rest of tab20
    def_colors = ['orange', 'purple', 'cyan', 'magenta', 'brown', 'pink', 'olive', 'gray',
                  '#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5', '#c49c94', '#f7b6d2',
                  '#dbdb8d', '#9edae5', '#1f77b4', '#2ca02c', '#d62728']
    for idx, ref_name in enumerate(sorted(all_refs)):
        key = f"Ref: {ref_name}"
        if visibility_state.get(key, False):
            ref_mags = np.array([r.get(ref_key, {}).get(ref_name, np.nan) for r in results], dtype=float)
            valid_ref = np.isfinite(ref_mags)
            if np.any(valid_ref):
                r_label = custom_labels.get(key, key)
                r_color = custom_colors.get(key, def_colors[idx % len(def_colors)])
                r_sym = custom_symbols.get(key, "x")
                ax.errorbar(times_rel[valid_ref], ref_mags[valid_ref], 
                             fmt=r_sym, color=r_color, alpha=0.5, markersize=4, label=r_label)

    # Magnitudes are plotted inverted by default, fluxes are not.
    invert_y = plot_options.get('invert_y', not use_flux)
    if invert_y and not ax.yaxis_inverted():
        ax.invert_yaxis()
    elif not invert_y and ax.yaxis_inverted():
        ax.invert_yaxis()

    y_min_val = plot_options.get('y_min', "")
    y_max_val = plot_options.get('y_max', "")
    if str(y_min_val).strip() and str(y_max_val).strip():
        try:
            y_min, y_max = float(y_min_val), float(y_max_val)
            if invert_y:
                ax.set_ylim(max(y_min, y_max), min(y_min, y_max))
            else:
                ax.set_ylim(min(y_min, y_max), max(y_min, y_max))
        except ValueError:
            pass
    
    # Default y-axis label depends on mode/quantity
    unit = results[0].get('flux_unit', 'ADU')
    if lc_mode == 'calibrated':
        default_ylabel = "Magnitude"
    elif lc_mode == 'raw':
        default_ylabel = f"Net flux [{unit}]" if use_flux else "Instrumental magnitude"
    else:
        default_ylabel = "Relative flux (target / \u03a3 ref)" if use_flux else "Differential instrumental magnitude"
    ylabel = plot_options.get('ylabel', default_ylabel)
    if not str(ylabel).strip() or (ylabel == "Magnitude" and lc_mode != 'calibrated'):
        ylabel = default_ylabel
    
    ax.set_title(plot_options.get('title', f"Light Curve: {target_name}"))
    ax.set_xlabel(plot_options.get('xlabel', f"HJD - {t0}"))
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='upper right', bbox_to_anchor=(1.05, 1.0), framealpha=1.0, edgecolor='black')
    fig.tight_layout()
    
    # Only write a file when a path is given (previously an empty path wrote a
    # stray ".png" into the working directory on every redraw).
    if output_path:
        fig.savefig(output_path)



# ---------------------------------------------------------------- v5.6.1: archive information
def comparison_star_records(ensemble, check, catalog_name, band, match_arcsec=3.0):
    """
    Comparison and check stars with the values used in the light curve AND the reference
    catalogue's values (e.g. AAVSO chart values and ATLAS-RefCat2), so that the light-curve CSV
    stays complete without the FITS files. Returns a list of dicts: role, name, ra, dec,
    mag_used, source, colour_used, cat_id, cat_U..cat_I, cat_source, sep_arcsec.
    The catalogue is read like everywhere else (local copy first).
    """
    from python.calibration import fetch_online_catalog, band_mag
    stars = [('ensemble', s) for s in (ensemble or [])] + ([('check', check)] if check else [])
    stars = [(r, s) for r, s in stars if s.get('ra') is not None and s.get('dec') is not None]
    if not stars:
        return []
    ra = np.radians([s['ra'] for _, s in stars])
    ra_c = float(np.degrees(np.arctan2(np.mean(np.sin(ra)), np.mean(np.cos(ra)))) % 360.0)
    dec_c = float(np.mean([s['dec'] for _, s in stars]))
    rad = max(float(np.hypot((((s['ra'] - ra_c) + 180) % 360 - 180) * np.cos(np.radians(dec_c)), s['dec'] - dec_c))
              for _, s in stars) * 60.0 + 2.0
    try:
        cat = fetch_online_catalog(ra_c, dec_c, rad, catalog_name, verbose=False) or []
    except Exception:
        cat = []
    out = []
    for role, s in stars:
        rec = {'role': role, 'name': s.get('name', ''), 'ra': float(s['ra']), 'dec': float(s['dec']),
               'mag_used': s.get('mag_std'), 'source': s.get('src', ''), 'colour_used': s.get('bv_std'),
               'cat_id': '', 'cat_source': '', 'sep_arcsec': np.nan}
        for b in 'UBVRI':
            rec[f'cat_{b}'] = np.nan
        best = None
        for c in cat:
            d = np.hypot((((c['ra_deg'] - s['ra']) + 180) % 360 - 180) * np.cos(np.radians(s['dec'])),
                         c['dec_deg'] - s['dec']) * 3600.0
            if d < match_arcsec and (best is None or d < best[0]):
                best = (d, c)
        if best:
            c = best[1]
            rec.update({'cat_id': c.get('cat_id', ''), 'cat_source': c.get('cat_source', ''), 'sep_arcsec': best[0]})
            for b in 'UBVRI':
                rec[f'cat_{b}'] = band_mag(c, b)
        rec['cat_band'] = band_mag({f'{b}_mag': rec[f'cat_{b}'] for b in 'UBVRI'}, band)
        out.append(rec)
    return out


def catalogue_offset(records, exclude=()):
    """Mean (catalogue - used) magnitude of the ensemble stars in the light-curve band and the
    number of stars; (nan, 0) if not available. Added to a calibrated magnitude it gives the
    magnitude on the catalogue scale. exclude (v5.34): names left out by the run-level
    comparison-star check (they do not calibrate the points)."""
    d = [r['cat_band'] - float(r['mag_used']) for r in records
         if r['role'] == 'ensemble' and r['name'] not in exclude and r.get('mag_used') is not None
         and np.isfinite(r.get('cat_band', np.nan))]
    return (float(np.mean(d)), len(d)) if d else (np.nan, 0)


def lc_header_lines(meta, records, exclude=()):
    """'#' comment lines at the top of the light-curve CSV (readers in Calibra skip them)."""
    def f(v, nd=4):
        try:
            v = float(v)
            return f"{v:.{nd}f}" if np.isfinite(v) else ''
        except (TypeError, ValueError):
            return str(v or '')
    lines = [f"# Calibra {meta.get('version', '')} light curve - {meta.get('target', '')} - written {meta.get('written', '')}",
             "# " + ", ".join(f"{k}={meta[k]}" for k in ('target', 'target_ra', 'target_dec', 'filter', 'filter_code', 'mode',
                                                       'target_colour', 'transformation', 'coefficient', 'chart',
                                                       'reference_catalogue', 'observer', 'obscode') if k in meta)]
    off, n = catalogue_offset(records, exclude)
    if n:
        lines.append(f"# catalogue scale: mag_catalogue = mag + {off:+.4f} (mean catalogue - used value of {n} "
                     f"ensemble star(s) in {meta.get('filter', '')})")
    lines.append("# star_columns: role,name,ra_deg,dec_deg,mag_used,source,colour_used,cat_id,cat_U,cat_B,cat_V,"
                 "cat_R,cat_I,cat_source,sep_arcsec")
    for r in records:
        lines.append("# star: " + ",".join([r['role'], str(r['name']).replace(',', ' '), f"{r['ra']:.6f}", f"{r['dec']:.6f}",
                                            f(r['mag_used']), str(r['source']), f(r['colour_used']),
                                            str(r['cat_id']).replace(',', ' '), f(r['cat_U']), f(r['cat_B']), f(r['cat_V']),
                                            f(r['cat_R']), f(r['cat_I']), str(r['cat_source']).replace(',', ' '),
                                            f(r['sep_arcsec'], 2)]))
    return lines
