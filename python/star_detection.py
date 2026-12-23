import math
import warnings
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
import numpy as np
import astropy.units as u
from astropy.utils.exceptions import AstropyWarning

def detect_stars(image_data, header, detect_sigma, 
                 sharplo=0.2, sharphi=1.0, roundlo=-1.0, roundhi=1.0,
                 filter_mode='all', xy_bounds=None, radec_bounds=None, fwhm=3.5):
    """Find stars with DAOStarFinder (photutils; the DAOFIND algorithm of Stetson 1987, PASP 99, 191).

    Threshold detect_sigma x the sigma-clipped background noise; sharpness (sharplo/hi) and
    roundness (roundlo/hi) limits reject hot pixels, cosmic rays and galaxies. filter_mode /
    xy_bounds / radec_bounds restrict the search to a region. With a celestial WCS each star
    gets ra/dec (degrees and sexagesimal strings). Returns a list of star dicts (x, y in FITS
    1-based pixels, flux, peak, ra/dec ...)."""
    print("=================================================================")
    print("--- 1. Automated Star Retrieval (DAOStarFinder) ---")
    print("=================================================================\n")

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', AstropyWarning)
        wcs = WCS(header).celestial          # v5.29: 2-D part (FITS cubes)
    has_wcs = wcs.has_celestial

    mean, median_bg, std_bg = sigma_clipped_stats(image_data, sigma=3.0, maxiters=5)
    print(f"Global Image Stats: Median Bkg = {median_bg:.1f} ADU | Noise Sigma = {std_bg:.1f} ADU")
    
    # Initialize DAOStarFinder with user-defined morphology limits
    # We use the older parameter names (sharplo, sharphi, etc.) for compatibility
    # but silence the DeprecationWarning that photutils 2.x+ generates.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=AstropyWarning, message=".*sharplo.*")
        warnings.filterwarnings("ignore", category=AstropyWarning, message=".*roundlo.*")
        # v5.12: minimum separation ~1.2 FWHM - photutils >= 3.0 otherwise drops every star within
        # 2.5 FWHM of a brighter one (close companions silently missing, their light in the aperture)
        from python.cluster_cmd import find_stars
    sources = find_stars(image_data - median_bg, fwhm, detect_sigma * std_bg,
                         sharp=(sharplo, sharphi), round_=(roundlo, roundhi))


    if sources is None:
        print("No targets found above the threshold!")
        return []

    sources.sort('flux')
    sources.reverse()
    print(f"Found {len(sources)} stars before filtering.\n")

    # Pre-parse RA/DEC bounds if needed
    ra_min_deg, ra_max_deg, dec_min_deg, dec_max_deg = None, None, None, None
    if filter_mode == 'radec' and radec_bounds and has_wcs:
        # v4.15: bounds from the GUI are plain numbers in degrees. Previously they
        # were passed to SkyCoord without units, which always raised an error, so
        # the RA/Dec region filter silently fell back to 'all'.
        # RA_min > RA_max is interpreted as a region crossing RA = 0/360 deg.
        def _to_deg(val, is_ra):
            try:
                return float(val)
            except (TypeError, ValueError):
                from astropy.coordinates import Angle  # sexagesimal text, e.g. '9:36:53'
                return Angle(str(val), unit=u.hourangle if is_ra else u.deg).deg
        try:
            ra_min_deg = _to_deg(radec_bounds['ra_min'], True) % 360.0
            ra_max_deg = _to_deg(radec_bounds['ra_max'], True)
            ra_max_deg = 360.0 if ra_max_deg >= 360.0 else ra_max_deg % 360.0
            d1 = _to_deg(radec_bounds['dec_min'], False)
            d2 = _to_deg(radec_bounds['dec_max'], False)
            dec_min_deg, dec_max_deg = min(d1, d2), max(d1, d2)
            print(f"RA/Dec region filter: RA {ra_min_deg:.4f}..{ra_max_deg:.4f} deg"
                  f"{' (wraps through 0)' if ra_min_deg > ra_max_deg else ''}, Dec {dec_min_deg:.4f}..{dec_max_deg:.4f} deg")
        except Exception as e:
            print(f"Error parsing RA/DEC bounds: {e}")
            filter_mode = 'all' # fallback

    results = []

    # Detect column names dynamically to handle different photutils versions
    x_col = 'x_centroid' if 'x_centroid' in sources.colnames else 'xcentroid'
    y_col = 'y_centroid' if 'y_centroid' in sources.colnames else 'ycentroid'
    
    # v5.24: pixel -> sky for all stars at once and the sexagesimal strings formatted directly
    # (before: all_pix2world + SkyCoord + to_string per star, 1.6 s of 2.4 s per frame with
    # 2000 stars). The strings are identical to astropy's to_string(sep='hms'/'dms').
    xs = np.asarray(sources[x_col], dtype=float) + 1.0
    ys = np.asarray(sources[y_col], dtype=float) + 1.0
    peaks = np.asarray(sources['peak'])
    fluxes = np.asarray(sources['flux'])
    if has_wcs and len(xs):
        ras, decs = wcs.all_pix2world(xs, ys, 1)
        ras = np.mod(np.asarray(ras, dtype=float), 360.0)
        decs = np.asarray(decs, dtype=float)
    else:
        ras = decs = None

    valid_count = 0
    for i in range(len(xs)):
        fits_x, fits_y = float(xs[i]), float(ys[i])
        ra_deg, dec_deg, ra_hms, dec_dms = "", "", "", ""
        if ras is not None:
            ra_deg, dec_deg = float(ras[i]), float(decs[i])
            ra_hms = format_hms(ra_deg)
            dec_dms = format_dms(dec_deg)

        # Apply filtering
        if filter_mode == 'xy' and xy_bounds:
            if not (xy_bounds.get('x_min', 0) <= fits_x <= xy_bounds.get('x_max', 1e9) and 
                    xy_bounds.get('y_min', 0) <= fits_y <= xy_bounds.get('y_max', 1e9)):
                continue
                
        if filter_mode == 'radec' and ra_min_deg is not None and ras is not None:
            if ra_min_deg <= ra_max_deg:
                in_ra = ra_min_deg <= ra_deg <= ra_max_deg
            else:  # wrap-around region
                in_ra = ra_deg >= ra_min_deg or ra_deg <= ra_max_deg
            if not (in_ra and dec_min_deg <= dec_deg <= dec_max_deg):
                continue

        valid_count += 1
        star_id = f"Auto_{valid_count:03d}"

        results.append({
            'id': star_id, 
            'x': fits_x, 
            'y': fits_y,
            'peak_adu': peaks[i],
            'dao_flux': fluxes[i],
            'ra_deg': f"{ra_deg:.5f}" if ras is not None else "",
            'dec_deg': f"{dec_deg:.5f}" if ras is not None else "",
            'ra_hms': ra_hms,
            'dec_dms': dec_dms
        })

    print(f"Keeping {valid_count} stars after filtering.\n")

    return results


def format_hms(ra_deg, precision=2):
    """RA in degrees -> '05h34m31.94s' (same as astropy Angle.to_string(unit=hourangle,
    sep='hms', precision=2, pad=True), without building a SkyCoord per star)."""
    q = 10 ** precision
    t = int(math.floor((float(ra_deg) % 360.0) / 15.0 * 3600.0 * q + 0.5))
    t %= 24 * 3600 * q
    h, r = divmod(t, 3600 * q)
    m, r = divmod(r, 60 * q)
    sec, frac = divmod(r, q)
    return f"{h:02d}h{m:02d}m{sec:02d}.{frac:0{precision}d}s"


def format_dms(dec_deg, precision=1):
    """Dec in degrees -> '+22d00m52.2s' (same as astropy to_string(unit=deg, sep='dms',
    precision=1, pad=True, alwayssign=True))."""
    q = 10 ** precision
    sign = '-' if dec_deg < 0 else '+'
    t = int(math.floor(abs(float(dec_deg)) * 3600.0 * q + 0.5))
    d, r = divmod(t, 3600 * q)
    m, r = divmod(r, 60 * q)
    sec, frac = divmod(r, q)
    return f"{sign}{d:02d}d{m:02d}m{sec:02d}.{frac:0{precision}d}s"
