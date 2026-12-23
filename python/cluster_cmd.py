"""
Colour-magnitude (Hertzsprung-Russell) diagrams of star clusters (v5.10).

Workflow (see cluster_tab.py for the GUI):
  1. measure_frame   - all stars inside a circle (centre, radius in arcmin) of one plate-solved
                       frame: detection (DAOStarFinder, find_stars), aperture = factor x FWHM, local
                       sky; or PSF photometry (_measure_psf, v5.13). Series of frames (v5.15):
                       stack_detect finds the stars on the aligned stack, joint_positions (v5.19)
                       merges the detections of all bands, the frames are measured at these
                       positions (forced) and combine_equal adds the fluxes per exposure time.
  2. combine_band    - several frames of one band -> one instrumental magnitude per star
                       (offsets to the deepest frame, weighted mean).
  3. pair_bands      - stars measured in both bands (position match).
  4. calibrate       - standard magnitudes and colour from the reference catalogue stars in the
                       field (match_catalogue): X1 = b1 + Z1 + T1*C, X2 = b2 + Z2 + T2*C, C = X1 - X2
                       (T1, T2 from the instrument setup, fitted in the field, or 0); radial_check
                       (v5.18) tests the zero point against the distance from the cluster centre.
  5. members         - cluster members from Hunt & Reffert 2023 (Gaia DR3) or Cantat-Gaudin
                       2020 (Gaia DR2) via VizieR (main server or mirrors), cached on disk;
                       or a local member list (CSV); mark_members flags them.
  6. selection       - cuts (magnitude, colour, error, radius, membership, flags), select / write_csv.
  7. fits            - fit_main_sequence (reddening and true distance modulus from the main-sequence
                       table, v5.13, or the PARSEC ZAMS, v5.14), parallax_distance (Gaia check), fit_age
                       (PARSEC isochrones, v5.16); globular clusters: python/globular_fit.py (v5.19).
                       plot / plot_fit draw the diagrams. (v5.29: steps 1, 4-7 completed.)
"""
import csv
import os
import warnings

import numpy as np

from python import paths as _pth

BAND_ORDER = ['U', 'B', 'V', 'R', 'I']
# blue band, red band -> (T blue, T red, colour coefficient) names in instrument setups
PAIR_COEFFS = {('B', 'V'): ('Tb_bv', 'Tv_bv', 'Tbv'),
               ('V', 'R'): ('Tv_vr', 'Tr_vr', 'Tvr'),
               ('V', 'I'): ('Tv_vi', 'Ti_vi', 'Tvi'),
               ('U', 'B'): ('Tu_ub', 'Tb_ub', 'Tub'),
               ('R', 'I'): ('Tr_ri', 'Ti_ri', 'Tri')}

MEMBER_SOURCES = {
    'HR23': {'label': 'Hunt & Reffert 2023 (Gaia DR3)', 'table': 'J/A+A/673/A114/members',
             'cols': ['Name', 'GaiaDR3', 'Prob', 'RA_ICRS', 'DE_ICRS', 'Gmag', 'BP-RP', 'Plx', 'pmRA', 'pmDE'],
             'name': 'Name', 'prob': 'Prob'},
    'CG20': {'label': 'Cantat-Gaudin et al. 2020 (Gaia DR2)', 'table': 'J/A+A/640/A1/nodup',
             'cols': ['Cluster', 'GaiaDR2', 'proba', 'RA_ICRS', 'DE_ICRS', 'Gmag', 'BP-RP', 'Plx', 'pmRA*', 'pmDE'],
             'name': 'Cluster', 'prob': 'proba'},
}
CLUSTER_TABLE = 'J/A+A/673/A114/clusters'           # Hunt & Reffert 2023: centre, r50, rt
VIZIER_SERVERS = [None, 'vizier.cfa.harvard.edu', 'vizier.iucaa.in', 'vizier.nao.ac.jp']   # None = astroquery default


# ---------------------------------------------------------------------------------------- helpers
def band_sort_key(b):
    b = str(b).upper()
    return BAND_ORDER.index(b) if b in BAND_ORDER else 99


def default_pair(bands):
    """(blue, red) for the bands available: B-V first, then V-R, V-I, U-B, R-I, else the two
    bands in wavelength order."""
    have = {str(b).upper() for b in bands}
    for p in (('B', 'V'), ('V', 'R'), ('V', 'I'), ('U', 'B'), ('R', 'I')):
        if set(p) <= have:
            return p
    s = sorted(have, key=band_sort_key)
    return (s[0], s[1]) if len(s) >= 2 else None


def name_key(name):
    return ''.join(ch for ch in str(name).lower() if ch.isalnum())


def ang_sep_arcmin(ra1, dec1, ra2, dec2):
    """Angular separation (arcmin), arrays allowed (haversine)."""
    r1, d1, r2, d2 = (np.radians(np.asarray(x, dtype=float)) for x in (ra1, dec1, ra2, dec2))
    s = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1)))) * 60.0


def match_xy(ra1, dec1, ra2, dec2, tol_arcsec):
    """For every position 1 the index of the nearest position 2 within tol (else -1)."""
    ra1, dec1, ra2, dec2 = (np.asarray(x, dtype=float) for x in (ra1, dec1, ra2, dec2))
    out = np.full(len(ra1), -1, dtype=int)
    if not len(ra1) or not len(ra2):
        return out
    from scipy.spatial import cKDTree
    dec0 = np.radians(np.nanmedian(dec1))
    p1 = np.column_stack((ra1 * np.cos(dec0), dec1)) * 3600.0
    p2 = np.column_stack((ra2 * np.cos(dec0), dec2)) * 3600.0
    # RA wrap at 0/360 deg: shift both to the side of the first position set
    if np.nanmax(ra1) - np.nanmin(ra1) > 180 or np.nanmax(ra2) - np.nanmin(ra2) > 180:
        ra1w = np.where(ra1 > 180, ra1 - 360, ra1); ra2w = np.where(ra2 > 180, ra2 - 360, ra2)
        p1[:, 0] = ra1w * np.cos(dec0) * 3600.0; p2[:, 0] = ra2w * np.cos(dec0) * 3600.0
    d, i = cKDTree(p2).query(p1, distance_upper_bound=tol_arcsec)
    ok = np.isfinite(d)
    out[ok] = i[ok]
    return out


def _hdr_float(h, keys, default=None):
    for k in keys:
        try:
            v = h.get(k)
            if v is not None and str(v).strip() != '':
                return float(v)
        except (TypeError, ValueError):
            pass
    return default


def frame_band(header, band_of=None):
    filt = str(header.get('FILTER', '') or '')
    if band_of:
        try:
            b = band_of(filt)
            if b:
                return str(b).upper()
        except Exception:
            pass
    f = filt.strip().upper()
    for b in BAND_ORDER:
        if f in (b, b + 'MAG', 'JOHNSON ' + b, b + 'C'):
            return b
    return f or '?'


def image_centre(path):
    """(ra, dec) in deg of the image centre (None if no WCS)."""
    from python.faint_target import _read_frame
    data, hdr, wcs = _read_frame(path)
    if data is None or not wcs.has_celestial:
        return None
    ny, nx = data.shape
    ra, dec = wcs.all_pix2world((nx + 1) / 2.0, (ny + 1) / 2.0, 1)
    return float(ra), float(dec)


# ---------------------------------------------------------------------------------- 1. one frame
def measure_frame(path, ra0, dec0, radius_arcmin, band_of=None, detect_sigma=5.0, detect_fwhm=3.5,
                  fwhm_factor=2.5, annulus_gap=2.0, annulus_width=5.0,
                  aperture_radius=5.0, annulus_inner=8.0, annulus_outer=13.0,
                  gain=1.0, saturation=60000.0, stack_mode='average', sky_noise_factor=1.0,
                  small_aperture=0.0, close_factor=1.5, close_dmag=2.5, method='aperture', positions=None,
                  log=print):
    """All stars inside the circle (ra0, dec0, radius) of one frame.
    Returns dict with file, band, exptime, airmass, fwhm, r_ap and 'stars' (list of dicts:
    ra, dec, x, y, r (arcmin from centre), flux, flux_err, snr, m (instr. mag per second), e,
    sat, near_sat, blend (= close pair: neighbour within aperture radius + close_factor x FWHM, i.e.
    its light reaches the aperture, and at most close_dmag fainter), edge). small_aperture > 0: aperture small_aperture x FWHM with an aperture correction
    to the normal aperture from isolated bright stars. None if the frame has no WCS or no part of
    the circle on it.
    method='psf' (v5.13, crowded fields / globular clusters): PSF photometry (python.psf_phot) with a
    background map and an empirical PSF; stars found in the residual image are added; aperture
    correction PSF -> normal aperture from isolated bright stars; close pair = neighbour within 1 FWHM.
    positions=(ra, dec) (v5.15): forced photometry at these sky positions (e.g. detected on the stack of a
    series), no detection; every star gets 'idx' = its index in positions."""
    from python.faint_target import _read_frame, frame_fwhm
    from python.aperture_phot import perform_aperture_photometry
    from astropy.stats import sigma_clipped_stats
    import io
    import contextlib

    data, hdr, wcs = _read_frame(path)
    name = os.path.basename(path)
    if data is None:
        log(f"  - {name}: no image data - skipped")
        return None
    if not wcs.has_celestial:
        log(f"  - {name}: no WCS (plate-solve first) - skipped")
        return None
    band = frame_band(hdr, band_of)
    exptime = _hdr_float(hdr, ['EXPTIME', 'EXPOSURE'], 1.0) or 1.0
    hsat = _hdr_float(hdr, ['SATURATE', 'DATAMAX', 'SATLEVEL'])
    if hsat and hsat > 0:
        saturation = min(saturation, hsat)          # level written by the calibration software
    ny, nx = data.shape

    # cut-out containing the circle (+ annulus margin)
    x0, y0 = wcs.all_world2pix(ra0, dec0, 0)
    try:
        from astropy.wcs.utils import proj_plane_pixel_scales
        scale = float(np.mean(proj_plane_pixel_scales(wcs.celestial))) * 3600.0     # arcsec/px
    except Exception:
        scale = 1.0
    rpx = radius_arcmin * 60.0 / scale
    marg = 30
    xa, xb = int(max(0, np.floor(x0 - rpx - marg))), int(min(nx, np.ceil(x0 + rpx + marg)))
    ya, yb = int(max(0, np.floor(y0 - rpx - marg))), int(min(ny, np.ceil(y0 + rpx + marg)))
    if xb - xa < 20 or yb - ya < 20:
        log(f"  - {name}: the circle is not on this image - skipped")
        return None
    sub = data[ya:yb, xa:xb]
    _, med, std = sigma_clipped_stats(sub, sigma=3.0, maxiters=5)

    def detect(kernel):
        """DAOStarFinder in the cut-out; v5.12: minimum separation ~1.2 x kernel FWHM (photutils >= 3.0
        suppresses stars within 2.5 FWHM of a brighter one by default)."""
        src = find_stars(sub - med, kernel, detect_sigma * std)
        if src is None or len(src) == 0:
            return None
        xc = 'x_centroid' if 'x_centroid' in src.colnames else 'xcentroid'
        yc = 'y_centroid' if 'y_centroid' in src.colnames else 'ycentroid'
        xs_ = np.asarray(src[xc], dtype=float) + xa          # 0-based full-frame pixels
        ys_ = np.asarray(src[yc], dtype=float) + ya
        pk_ = np.asarray(src['peak'], dtype=float) + med
        ra_, dec_ = wcs.all_pix2world(xs_, ys_, 0)
        r_ = ang_sep_arcmin(ra0, dec0, ra_, dec_)
        k = r_ <= radius_arcmin
        return xs_[k], ys_[k], np.asarray(ra_)[k], np.asarray(dec_)[k], r_[k], pk_[k]

    def forced():
        ra_, dec_ = np.asarray(positions[0], float), np.asarray(positions[1], float)
        xs_, ys_ = wcs.all_world2pix(ra_, dec_, 0)
        xs_, ys_ = np.asarray(xs_, float), np.asarray(ys_, float)
        ins = np.isfinite(xs_) & np.isfinite(ys_) & (xs_ >= 1) & (xs_ < nx - 2) & (ys_ >= 1) & (ys_ < ny - 2)
        idx_ = np.where(ins)[0]
        xi, yi = np.round(xs_[ins]).astype(int), np.round(ys_[ins]).astype(int)
        pk_ = np.max([data[yi + dy, xi + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
        return (xs_[ins], ys_[ins], ra_[ins], dec_[ins], ang_sep_arcmin(ra0, dec0, ra_[ins], dec_[ins]),
                np.asarray(pk_, float), idx_)

    pos_idx = None
    if positions is not None:
        xs, ys, ra, dec, r, peaks, pos_idx = forced()
        if not len(xs):
            log(f"  - {name}: none of the positions is on this image")
            return None
    else:
        det = detect(detect_fwhm)
        if det is None or not len(det[0]):
            log(f"  - {name}: no stars detected in the circle")
            return None
        xs, ys, ra, dec, r, peaks = det

    # FWHM from bright, unsaturated stars -> detection kernel (second pass) and aperture
    fw = None
    order = np.argsort(-peaks)
    good = [k for k in order if peaks[k] < 0.7 * saturation][:40]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fw = frame_fwhm(data, wcs, [{'ra': ra[k], 'dec': dec[k]} for k in good])
    except Exception:
        fw = None
    if fw is None:
        fw = _hdr_float(hdr, ['FWHM'])
    if fw and abs(fw - detect_fwhm) > 0.3 and positions is None:
        det2 = detect(float(np.clip(fw, 1.5, 10.0)))
        if det2 is not None and len(det2[0]):
            xs, ys, ra, dec, r, peaks = det2
    if fw and fwhm_factor and fwhm_factor > 0:
        r_ap = fwhm_factor * fw
        r_in, r_out = r_ap + annulus_gap, r_ap + annulus_gap + annulus_width
    else:
        r_ap, r_in, r_out = aperture_radius, annulus_inner, annulus_outer

    # close pairs: a neighbour whose light reaches the aperture (within aperture radius + close_factor x
    # FWHM) and that is at most close_dmag fainter (peak)
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack((xs, ys)))
    r_meas = small_aperture * fw if (small_aperture and small_aperture > 0 and fw) else r_ap
    rc = min(r_meas, r_ap) + close_factor * (fw or detect_fwhm)

    def close_pairs(tree_, pk_, rad):
        cl = np.zeros(len(pk_), bool)
        for a, b in tree_.query_pairs(rad):
            if pk_[b] - med >= (pk_[a] - med) * 10 ** (-0.4 * close_dmag):
                cl[a] = True
            if pk_[a] - med >= (pk_[b] - med) * 10 ** (-0.4 * close_dmag):
                cl[b] = True
        return cl
    close = close_pairs(tree, peaks, rc)

    def phot(rad):
        res_ = [{'id': f"S{k}", 'x': xs[k] + 1.0, 'y': ys[k] + 1.0} for k in range(len(xs))]
        with contextlib.redirect_stdout(io.StringIO()):
            perform_aperture_photometry(data, res_, rad, r_in, r_out, print_table=False, gain=gain,
                                        header=hdr, stack_mode=stack_mode,
                                        sky_noise_factor=sky_noise_factor)
        return res_

    res = phot(r_ap)
    if method == 'psf' and fw:
        out = _measure_psf(data, sub, xa, ya, xs, ys, ra, dec, r, peaks, res, close, tree, close_pairs, fw,
                           r_ap, r_out, med, gain, saturation, detect_sigma, exptime, wcs, ra0, dec0,
                           radius_arcmin, name, log, phot_factor=small_aperture if small_aperture > 0 else 1.2,
                           pos_idx=pos_idx)
        if out is not None:
            out.update({'file': path, 'band': band, 'exptime': exptime, 'airmass': _hdr_float(hdr, ['AIRMASS']),
                        'fwhm': fw, 'scale': scale})
            log(f"  - {name} [{band}, {exptime:g} s]: {out.pop('_txt')}")
            return out
        log(f"  - {name}: PSF photometry not possible - aperture photometry used")
    apc, eapc, napc, r_used = 0.0, 0.0, 0, r_ap
    if small_aperture and small_aperture > 0 and fw:
        r_small = small_aperture * fw
        if r_small < r_ap - 0.2:
            big = res
            res = phot(r_small)
            # aperture correction from isolated, bright, unsaturated stars (nothing within the annulus)
            # isolated: no close pair and no neighbour within the annulus with >= 10 % of the peak
            iso = np.array([not close[k] and all(j == k or peaks[j] - med < 0.1 * (peaks[k] - med)
                                                 for j in tree.query_ball_point((xs[k], ys[k]), r_out))
                            for k in range(len(xs))])
            d = []
            for k, (sb, ss) in enumerate(zip(big, res)):
                fb, fs = sb.get('net_flux', np.nan), ss.get('net_flux', np.nan)
                if (iso[k] and np.isfinite(fb) and np.isfinite(fs) and fb > 0 and fs > 0
                        and sb.get('snr', 0) > 30 and peaks[k] < 0.8 * saturation):
                    d.append(-2.5 * np.log10(fb / fs))
            if len(d) >= 5:
                d = np.array(d)
                apc = float(np.median(d))
                eapc = float(1.2533 * np.std(d) / np.sqrt(len(d)))
                napc, r_used = len(d), r_small
            else:
                res = big
                log(f"  - {name}: fewer than 5 isolated bright stars for the aperture correction - "
                    f"normal aperture used")
    stars = []
    for k, s in enumerate(res):
        f, fe = s.get('net_flux', np.nan), s.get('flux_err', np.nan)
        ok = np.isfinite(f) and f > 0 and np.isfinite(fe) and fe > 0
        pk = s.get('peak_raw', peaks[k])
        stars.append({'ra': float(ra[k]), 'dec': float(dec[k]), 'x': float(xs[k] + 1), 'y': float(ys[k] + 1),
                      'r': float(r[k]), 'flux': float(f) if np.isfinite(f) else np.nan,
                      'flux_err': float(fe) if np.isfinite(fe) else np.nan,
                      'snr': float(f / fe) if ok else 0.0,
                      'm': float(-2.5 * np.log10(f / exptime) + apc) if ok else np.nan,
                      'e': float(1.0857 * fe / f) if ok else np.nan,
                      'sat': bool(np.isfinite(pk) and pk >= saturation),
                      'near_sat': bool(np.isfinite(pk) and pk >= 0.8 * saturation),
                      'peak': float(pk) if np.isfinite(pk) else np.nan,
                      'blend': bool(close[k]), 'edge': bool(s.get('edge', False)), 'qfit': np.nan,
                      'idx': int(pos_idx[k]) if pos_idx is not None else k})
    n_ok = sum(1 for s in stars if np.isfinite(s['m']))
    nn = tree.query(np.column_stack((xs, ys)), k=2)[0][:, 1] if len(xs) > 1 else np.array([np.inf])
    aptxt = (f"aperture {r_used:.1f} px ({small_aperture:g} FWHM) + aperture correction {apc:+.3f} +- {eapc:.3f} "
             f"({napc} isolated stars, to {r_ap:.1f} px)" if napc else
             f"aperture {r_ap:.1f} px" + (f" ({fwhm_factor:g} x FWHM {fw:.2f} px)" if fw else " (Settings)"))
    log(f"  - {name} [{band}, {exptime:g} s]: {len(stars)} stars in the circle, {n_ok} measured; {aptxt}; "
        f"{int(close.sum())} in close pairs (< {rc:.1f} px), nearest-neighbour median {np.median(nn):.1f} px; "
        f"{sum(s['sat'] for s in stars)} saturated")
    return {'file': path, 'band': band, 'exptime': exptime, 'airmass': _hdr_float(hdr, ['AIRMASS']),
            'fwhm': fw, 'r_ap': r_used, 'apcorr': apc, 'e_apcorr': eapc, 'n_apcorr': napc, 'scale': scale,
            'n_close': int(close.sum()), 'nn_median_px': float(np.median(nn)), 'stars': stars}


def frame_exptime(path):
    """EXPTIME/EXPOSURE of a FITS file (header only); 0 if missing."""
    from astropy.io import fits
    try:
        h = fits.getheader(path)
        if h.get('NAXIS', 0) == 0:
            with fits.open(path) as hl:     # v5.29: closed (was left open)
                if len(hl) > 1:
                    h = hl[1].header
        return float(h.get('EXPTIME', h.get('EXPOSURE', 0.0)) or 0.0)
    except Exception:
        return 0.0


def stack_detect(paths, ra0, dec0, radius_arcmin, detect_sigma=5.0, detect_fwhm=3.5):      # v5.29: unused log parameter removed
    """v5.15: stars detected on the stack of a frame series (same band, same exposure time): the frames
    are aligned to the first one via their WCS (bilinear), averaged without the highest value per pixel
    (cosmics, satellite trails; with >= 3 frames). Only used for DETECTION - the photometry is done on the
    single frames at these positions (forced). Returns (ra, dec, info) or None."""
    from python.faint_target import _read_frame, frame_fwhm
    from scipy.ndimage import map_coordinates
    from astropy.stats import sigma_clipped_stats
    import io
    import contextlib
    data, hdr, wcs = _read_frame(paths[0])
    if data is None or not wcs.has_celestial:
        return None
    ny, nx = data.shape
    x0, y0 = wcs.all_world2pix(ra0, dec0, 0)
    try:
        from astropy.wcs.utils import proj_plane_pixel_scales
        scale = float(np.mean(proj_plane_pixel_scales(wcs.celestial))) * 3600.0
    except Exception:
        scale = 1.0
    rpx = radius_arcmin * 60.0 / scale
    xa, xb = int(max(0, np.floor(x0 - rpx - 30))), int(min(nx, np.ceil(x0 + rpx + 30)))
    ya, yb = int(max(0, np.floor(y0 - rpx - 30))), int(min(ny, np.ceil(y0 + rpx + 30)))
    if xb - xa < 20 or yb - ya < 20:
        return None
    H, W = yb - ya, xb - xa
    tot = data[ya:yb, xa:xb].astype(np.float32)
    mx = tot.copy()
    cnt = np.isfinite(tot).astype(np.int32)       # v5.29: was uint8 (wrapped at 256 frames)
    tot = np.where(np.isfinite(tot), tot, 0).astype(np.float32)
    used = 1
    step = 32
    gy, gx = np.arange(0, H + step, step, dtype=float), np.arange(0, W + step, step, dtype=float)
    GX, GY = np.meshgrid(gx + xa, gy + ya)
    gra, gdec = wcs.all_pix2world(GX, GY, 0)
    for pth in paths[1:]:
        d2, h2, w2 = _read_frame(pth)
        if d2 is None or not w2.has_celestial:
            continue
        px, py = w2.all_world2pix(gra, gdec, 0)                 # coarse map: reference pixel -> this frame
        for r0 in range(0, H, 512):
            r1 = min(H, r0 + 512)
            yy, xx = np.mgrid[r0:r1, 0:W].astype(float)
            ci = np.array([yy / step, xx / step])
            fx = map_coordinates(px, ci, order=1, mode='nearest')
            fy = map_coordinates(py, ci, order=1, mode='nearest')
            v = map_coordinates(d2, np.array([fy, fx]), order=1, cval=np.nan).astype(np.float32)
            ok = np.isfinite(v)
            tot[r0:r1][ok] += v[ok]
            cnt[r0:r1] += ok
            mx[r0:r1] = np.where(ok & ~(v <= mx[r0:r1]), v, mx[r0:r1])
        used += 1
    with np.errstate(invalid='ignore', divide='ignore'):
        if used >= 3:
            stack = np.where(cnt >= 3, (tot - np.nan_to_num(mx)) / (cnt - 1), tot / np.maximum(cnt, 1))
        else:
            stack = tot / np.maximum(cnt, 1)
    stack[cnt == 0] = np.nan
    _, med, std = sigma_clipped_stats(stack[np.isfinite(stack)], sigma=3.0, maxiters=5)
    img = np.nan_to_num(stack - med, nan=0.0)

    def det(k):
        src = find_stars(img, k, detect_sigma * std)
        if src is None or len(src) == 0:
            return None
        xc = 'x_centroid' if 'x_centroid' in src.colnames else 'xcentroid'
        yc = 'y_centroid' if 'y_centroid' in src.colnames else 'ycentroid'
        return (np.asarray(src[xc], float) + xa, np.asarray(src[yc], float) + ya, np.asarray(src['peak'], float))
    d = det(detect_fwhm)
    if d is None:
        return None
    fw = None
    try:
        rr, dd = wcs.all_pix2world(d[0], d[1], 0)
        o = np.argsort(-d[2])[:40]
        with contextlib.redirect_stdout(io.StringIO()):
            fw = frame_fwhm(data, wcs, [{'ra': rr[k], 'dec': dd[k]} for k in o])
    except Exception:
        fw = None
    if fw and abs(fw - detect_fwhm) > 0.3:
        d2_ = det(float(np.clip(fw, 1.5, 10.0)))
        if d2_ is not None:
            d = d2_
    ra, dec = wcs.all_pix2world(d[0], d[1], 0)
    ra, dec = np.asarray(ra), np.asarray(dec)
    k = ang_sep_arcmin(ra0, dec0, ra, dec) <= radius_arcmin
    info = {'n_frames': used, 'n_stars': int(k.sum()), 'noise': float(std), 'fwhm': fw, 'scale': scale}
    return ra[k], dec[k], info


def joint_positions(dets, ra0, dec0, tol_arcsec=1.5, confirm=None, sep_arcsec=6.0):
    """v5.19: one star list for all bands (globular clusters, faint stars): the union of the detections of
    all stacks (dets: list of (ra, dec) arrays; positions closer than tol_arcsec are one star, the first list
    wins), so that every star found in one band is also measured (forced) in the other - a faint red giant
    found only in V gets its B magnitude.
    confirm: optional pair of (ra, dec) arrays from the two bands at a LOWER threshold: such a detection is
    added if it is found in both bands (within tol_arcsec) and is further than sep_arcsec (~2 FWHM) from every
    star of the union (noise peaks rarely coincide in two bands; tested on M 2: 3 sigma alone gives 4x more
    noise than stars, confirmed in both bands it adds ~4 % real stars).
    Returns (ra, dec, info)."""
    from scipy.spatial import cKDTree
    cosd = np.cos(np.radians(dec0))

    def xy(ra, dec):
        return np.column_stack(((np.asarray(ra, float) - ra0) * cosd * 3600.0, (np.asarray(dec, float) - dec0) * 3600.0))
    RA, DE = np.zeros(0), np.zeros(0)
    n_in = []
    for ra, dec in dets:
        ra, dec = np.asarray(ra, float), np.asarray(dec, float)
        n_in.append(len(ra))
        if not len(ra):
            continue
        if len(RA):
            d = cKDTree(xy(RA, DE)).query(xy(ra, dec))[0]
            new = d > tol_arcsec
            ra, dec = ra[new], dec[new]
        RA, DE = np.concatenate((RA, ra)), np.concatenate((DE, dec))
    n_union, n_conf = len(RA), 0
    if confirm is not None and len(confirm) == 2 and all(len(c[0]) for c in confirm) and len(RA):
        (ra1, de1), (ra2, de2) = confirm
        d, j = cKDTree(xy(ra1, de1)).query(xy(ra2, de2))
        both = d < tol_arcsec
        cra, cde = np.asarray(ra2, float)[both], np.asarray(de2, float)[both]
        far = cKDTree(xy(RA, DE)).query(xy(cra, cde))[0] > sep_arcsec
        RA, DE = np.concatenate((RA, cra[far])), np.concatenate((DE, cde[far]))
        n_conf = int(far.sum())
    return RA, DE, {'n_in': n_in, 'n_union': n_union, 'n_confirmed': n_conf}


def combine_equal(frames, log=print):
    """v5.15: one frame dict from forced measurements (same positions, 'idx') of a series with the same
    exposure time: per star the weighted mean FLUX (signal summed, also negative fluxes of faint stars - no
    bias), each frame first scaled to the first one (transparency) by the median flux ratio of good stars.
    Saturated measurements are left out per frame. v5.19: weights per frame (its noise level), no longer per
    star and frame (see below)."""
    frames = [f for f in frames if f]
    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]
    ref = frames[0]

    def table(f):
        ex = f['exptime'] or 1.0
        c = 10 ** (-0.4 * (f.get('apcorr') or 0.0)) / ex
        return {s['idx']: s for s in f['stars'] if s.get('idx', -1) >= 0}, c
    T = [table(f) for f in frames]
    scales = [1.0]
    r0, c0 = T[0]
    for tj, cj in T[1:]:
        rat = [r0[i]['flux'] * c0 / (s['flux'] * cj) for i, s in tj.items()
               if i in r0 and s['snr'] > 30 and r0[i]['snr'] > 30 and not s['sat'] and not r0[i]['sat']
               and not s.get('near_sat') and not r0[i].get('near_sat') and not s['blend'] and s['flux'] > 0
               and r0[i]['flux'] > 0]
        scales.append(float(np.median(rat)) if len(rat) >= 3 else 1.0)
    # v5.19: weights per FRAME (its noise level relative to the first frame, from the errors of the same stars),
    # not per star and frame: in a crowded core the flux of a star can jump between frames (light shared with
    # a close neighbour), and a low flux has a small error - per-star weights then pull the mean low (M 15 B:
    # +0.5 mag at 1-3')
    # v5.28: with the transparency scale sc of the frame - its values AND errors are multiplied by c * sc
    # below, so its relative noise is median(q) * sc (before without sc: a frame through thin cloud
    # (sc > 1) got too much weight, and faint stars came out worse than in the best single frame)
    fw_ = [1.0]
    for (tj, cj), sc_j in zip(T[1:], scales[1:]):
        q = [s['flux_err'] * cj / (r0[i]['flux_err'] * c0) for i, s in tj.items()
             if i in r0 and np.isfinite(s['flux_err']) and np.isfinite(r0[i]['flux_err']) and s['flux_err'] > 0
             and r0[i]['flux_err'] > 0 and 3 < r0[i]['snr'] < 30 and not s['blend']]
        fw_.append(1.0 / (float(np.median(q)) * sc_j) ** 2 if len(q) >= 10 else 1.0 / sc_j ** 2)
    ids = sorted(set().union(*[set(t.keys()) for t, _ in T]))
    stars = []
    for i in ids:
        vals, sat_all, rows = [], True, []
        for (t, c), sc, wf in zip(T, scales, fw_):
            s = t.get(i)
            if s is None:
                continue
            rows.append(s)
            if s['sat']:
                continue
            sat_all = False
            f, fe = s['flux'], s['flux_err']
            if np.isfinite(f) and np.isfinite(fe) and fe > 0:
                vals.append((f * c * sc, fe * c * sc, bool(s.get('near_sat')), wf))
        if not rows:
            continue
        s0 = rows[0]
        if vals:
            f = np.array([v[0] for v in vals]); e = np.array([v[1] for v in vals]); w = np.array([v[3] for v in vals])
            F = float(np.sum(w * f) / np.sum(w)); E = float(np.sqrt(np.sum(w ** 2 * e ** 2)) / np.sum(w))
            if len(vals) > 2:                                  # real scatter larger than the errors
                chi2 = float(np.sum((f - F) ** 2 / e ** 2) / (len(vals) - 1))
                E *= max(1.0, np.sqrt(chi2))
        else:
            F, E = np.nan, np.nan
        ok = np.isfinite(F) and F > 0
        stars.append({'ra': s0['ra'], 'dec': s0['dec'], 'x': s0['x'], 'y': s0['y'], 'r': s0['r'],
                      'flux': F, 'flux_err': E, 'snr': F / E if ok else 0.0,
                      'm': float(-2.5 * np.log10(F)) if ok else np.nan,
                      'e': float(1.0857 * E / F) if ok else np.nan,
                      'sat': bool(sat_all and rows), 'near_sat': any(v[2] for v in vals),
                      'peak': float(np.nanmax([r_['peak'] for r_ in rows])),
                      'blend': any(r_['blend'] for r_ in rows), 'edge': any(r_['edge'] for r_ in rows),
                      'qfit': float(np.nanmean([r_.get('qfit', np.nan) for r_ in rows])) if any(
                          np.isfinite(r_.get('qfit', np.nan)) for r_ in rows) else np.nan,
                      'idx': i, 'n_frames': len(vals)})
    n = len(frames)
    out = dict(ref)
    out.update({'file': f"{n} x {ref['exptime']:g} s {ref['band']} (summed: " +
                        ", ".join(os.path.basename(f['file']) for f in frames) + ")",
                'stars': stars, 'apcorr': 0.0, 'n_apcorr': 0, 'n_frames': n, 'scales': scales,
                'airmass': float(np.nanmean([f['airmass'] if f['airmass'] else np.nan for f in frames]))
                if any(f['airmass'] for f in frames) else None,
                'fwhm': float(np.nanmean([f['fwhm'] for f in frames if f['fwhm']])) if any(f['fwhm'] for f in frames)
                else None})
    n_ok = sum(1 for s in stars if np.isfinite(s['m']))
    log(f"  = {n} x {ref['exptime']:g} s {ref['band']}: signal of {n} frames summed (weighted), {n_ok} stars "
        f"measured; transparency scales {', '.join(f'{x:.3f}' for x in scales)}")
    return out


def _measure_psf(data, sub, xa, ya, xs, ys, ra, dec, r, peaks, res_ap, close_ap, tree, close_pairs, fw,
                 r_ap, r_out, med, gain, saturation, detect_sigma, exptime, wcs, ra0, dec0, radius_arcmin,
                 name, log, phot_factor=1.2, pos_idx=None):
    """PSF branch of measure_frame (v5.13). Returns the frame dict (without file/band/...) or None.
    Flux = aperture of phot_factor x FWHM on the image with all other stars subtracted (fitted PSF models),
    aperture correction to the normal aperture from isolated bright stars. Crowded stars (subtracted
    neighbour light > 10 % in that aperture) and stars without it (edge, saturated pixel) get the PSF-fit
    flux, scaled to the same system."""
    from python import psf_phot
    try:
        p = psf_phot.psf_photometry(sub, xs - xa, ys - ya, peaks, fw, gain=gain, saturation=saturation,
                                    detect_sigma=detect_sigma, iterate=True, forced=pos_idx is not None,
                                    phot_radius=phot_factor * fw, log=log)
    except Exception as exc:                                    # e.g. too few isolated stars for the PSF
        log(f"  - {name}: PSF: {exc}")
        return None
    n0 = len(xs)
    X, Y = p['x'] + xa, p['y'] + ya
    # new stars from the residual image: sky position, circle, peak
    if len(X) > n0:
        nra, ndec = wcs.all_pix2world(X[n0:], Y[n0:], 0)
        nr = ang_sep_arcmin(ra0, dec0, nra, ndec)
        ny_, nx_ = data.shape
        npk = data[np.clip(np.round(Y[n0:]).astype(int), 0, ny_ - 1), np.clip(np.round(X[n0:]).astype(int), 0, nx_ - 1)]
        ra = np.concatenate((ra, nra)); dec = np.concatenate((dec, ndec)); r = np.concatenate((r, nr))
        peaks = np.concatenate((peaks, npk))
    # refitted positions of the detected stars -> sky positions
    ra_f, dec_f = wcs.all_pix2world(X, Y, 0)
    keep = (r <= radius_arcmin)
    FA, EA = p['flux_ap'], p['flux_ap_err']
    okA = np.isfinite(FA) & (FA > 0) & np.isfinite(EA) & (EA > 0)
    okF = np.isfinite(p['flux']) & (p['flux'] > 0)
    both = okA & okF
    scale_fa = float(np.median(FA[both] / p['flux'][both])) if both.sum() >= 5 else np.nan
    # crowded stars (neighbour light in the small aperture > 10 % of their own): PSF-fit flux, which is
    # better there (tested on the core of M 3); others: aperture on the neighbour-subtracted image, which is
    # more robust against small PSF errors (undersampled frames, PSF varying over the field)
    crowded = ~(p['contam'] <= 0.10)
    useA = okA & ~crowded
    F = np.where(useA, FA, p['flux'] * scale_fa if np.isfinite(scale_fa) else np.nan)
    E = np.where(useA, EA, p['flux_err'] * scale_fa if np.isfinite(scale_fa) else np.nan)
    # aperture correction PSF -> normal aperture from isolated, bright, unsaturated stars
    iso = np.array([not close_ap[k] and all(j == k or peaks[j] - med < 0.1 * (peaks[k] - med)
                                            for j in tree.query_ball_point((xs[k], ys[k]), r_out))
                    for k in range(n0)])
    d = []
    for k in range(n0):
        fb = res_ap[k].get('net_flux', np.nan)
        if (iso[k] and np.isfinite(fb) and fb > 0 and np.isfinite(F[k]) and F[k] > 0
                and res_ap[k].get('snr', 0) > 30 and peaks[k] < 0.8 * saturation and not p['sat_pix'][k]):
            d.append(-2.5 * np.log10(fb / F[k]))
    apc = eapc = 0.0
    if len(d) >= 5:
        d = np.array(d)
        apc = float(np.median(d))
        eapc = float(1.2533 * np.std(d) / np.sqrt(len(d)))
    else:
        log(f"  - {name}: fewer than 5 isolated bright stars for the PSF aperture correction - none applied")
    from scipy.spatial import cKDTree
    tree2 = cKDTree(np.column_stack((X, Y)))
    close = close_pairs(tree2, peaks, 1.0 * fw)          # PSF fitting separates pairs >~ 1 FWHM
    ny_, nx_ = data.shape
    m_edge = 1.5 * fw
    stars = []
    for k in np.where(keep)[0]:
        f, fe = F[k], E[k]
        ok = np.isfinite(f) and f > 0 and np.isfinite(fe) and fe > 0
        pk = peaks[k]
        stars.append({'ra': float(ra_f[k]), 'dec': float(dec_f[k]), 'x': float(X[k] + 1), 'y': float(Y[k] + 1),
                      'r': float(r[k]), 'flux': float(f) if np.isfinite(f) else np.nan,
                      'flux_err': float(fe) if np.isfinite(fe) else np.nan,
                      'snr': float(f / fe) if ok else 0.0,
                      'm': float(-2.5 * np.log10(f / exptime) + apc) if ok else np.nan,
                      'e': float(1.0857 * fe / f) if ok else np.nan,
                      'sat': bool((np.isfinite(pk) and pk >= saturation) or p['sat_pix'][k]),
                      'near_sat': bool(np.isfinite(pk) and pk >= 0.8 * saturation),
                      'peak': float(pk) if np.isfinite(pk) else np.nan,
                      'blend': bool(close[k]),
                      'edge': bool(not (m_edge <= X[k] < nx_ - m_edge and m_edge <= Y[k] < ny_ - m_edge)),
                      'qfit': float(p['qfit'][k]) if np.isfinite(p['qfit'][k]) else np.nan,
                      'idx': (int(pos_idx[k]) if pos_idx is not None else int(k)) if k < n0 else -1})
    n_ok = sum(1 for s in stars if np.isfinite(s['m']))
    nn = tree2.query(np.column_stack((X[keep], Y[keep])), k=2)[0][:, 1] if keep.sum() > 1 else np.array([np.inf])
    info = p['info']
    txt = (f"PSF photometry (neighbours subtracted, aperture {phot_factor:g} FWHM): {len(stars)} stars in the circle ({int(keep[n0:].sum())} found in the residual image), "
           f"{n_ok} measured ({int((~useA & okF)[keep].sum())} crowded: PSF-fit flux); PSF from {info['n_psf_stars']} stars (FWHM {fw:.2f} px, fit box "
           f"{info['fit_box']} px); aperture correction {apc:+.3f} +- {eapc:.3f} ({len(d)} stars, to {r_ap:.1f} px); "
           f"{int(close[keep].sum())} pairs closer than 1 FWHM; nearest-neighbour median {np.median(nn):.1f} px; "
           f"{sum(s['sat'] for s in stars)} saturated; {info['time_s']:.0f} s"
           + (f"; background corrected from the residual image on {100 * info['bkg_corr_frac']:.0f} % of the area "
              f"(up to {info['bkg_corr_max']:.0f} ADU, crowded centre)" if info.get('bkg_corr_max') else ""))
    return {'r_ap': r_ap, 'apcorr': apc, 'e_apcorr': eapc, 'n_apcorr': len(d) if apc else 0, 'n_close': int(close[keep].sum()),
            'nn_median_px': float(np.median(nn)), 'method': 'psf', 'stars': stars, '_txt': txt}


def find_stars(img, fwhm, threshold, min_sep_factor=1.2, sharp=(0.2, 1.0), round_=(-1.0, 1.0)):
    """DAOStarFinder with a minimum separation of max(min_sep_factor x fwhm, 2.5 px).
    v5.12: photutils 3.0 changed the default min_separation from 0 to 2.5 x fwhm, which silently
    dropped every star within ~9 px of a brighter one. Works with older photutils too."""
    from photutils.detection import DAOStarFinder
    ms = max(min_sep_factor * fwhm, 2.5)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for kw in ({'sharpness_range': sharp, 'roundness_range': round_, 'min_separation': ms},
                   {'sharplo': sharp[0], 'sharphi': sharp[1], 'roundlo': round_[0], 'roundhi': round_[1],
                    'min_separation': ms},
                   {'sharplo': sharp[0], 'sharphi': sharp[1], 'roundlo': round_[0], 'roundhi': round_[1]},
                   {}):
            try:
                finder = DAOStarFinder(fwhm=fwhm, threshold=threshold, **kw)
                break
            except TypeError:
                continue
        return finder(img)


# ------------------------------------------------------------------------- 2. frames of one band
def combine_band(frames, tol_arcsec=2.0, log=print):
    """One instrumental magnitude (per second) per star from a series of frames of one band,
    also with different exposure times (larger dynamic range).

    * Star list = union of all frames: the frame with the most measured stars comes first, stars
      found only in other frames (e.g. bright stars that are saturated - or not detected - in the
      long exposures) are added.
    * Every frame is shifted to the reference system by the median magnitude difference of good
      common stars (S/N > 30, not blended, peak below 80 % of the saturation level in both).
    * Saturated measurements are never used. Measurements with a peak above 80 % of the saturation
      level (start of non-linearity) are used only if a star has no other measurement.
      A star saturated in every frame gets no magnitude ('sat' = True) and is left out.
    * Weighted mean; error = max(formal, scatter / sqrt(n))."""
    frames = [f for f in frames if f and f['stars']]
    if not frames:
        return []
    frames = sorted(frames, key=lambda f: -sum(np.isfinite(s['m']) for s in f['stars']))
    master = []          # {'ra','dec','r','x','y','mref','vals':[(m,e,near)],'nsat','nseen','blend','edge'}

    def usable(s):
        return np.isfinite(s['m']) and np.isfinite(s['e']) and s['e'] > 0 and not s['sat']

    for k, f in enumerate(frames):
        st = f['stars']
        name = os.path.basename(f['file'])
        if master:
            idx = match_xy([s['ra'] for s in st], [s['dec'] for s in st], [m['ra'] for m in master],
                           [m['dec'] for m in master], tol_arcsec)
            d = np.array([master[j]['mref'] - s['m'] for s, j in zip(st, idx)
                          if j >= 0 and usable(s) and s['snr'] > 30 and not s['blend'] and not s.get('near_sat')
                          and not master[j]['blend'] and np.isfinite(master[j]['mref'])
                          and not master[j]['ref_near']])
            if len(d) < 3:
                log(f"  - {name}: fewer than 3 common good stars - not combined")
                continue
            off = float(np.median(d))
            log(f"  - {name} ({f['exptime']:g} s): offset {off:+.3f} mag to the reference frame "
                f"({len(d)} stars, scatter {1.4826 * np.median(np.abs(d - off)):.3f})")
        else:
            idx = np.full(len(st), -1)
            off = 0.0
        n_new = 0
        for s, j in zip(st, idx):
            if j < 0:
                master.append({'ra': s['ra'], 'dec': s['dec'], 'r': s['r'], 'x': s['x'], 'y': s['y'],
                               'mref': np.nan, 'ref_near': False, 'vals': [], 'nsat': 0, 'nseen': 0,
                               'blend': s['blend'], 'edge': s['edge']})
                j = len(master) - 1
                n_new += k > 0
            m = master[j]
            m['nseen'] += 1
            if s['sat']:
                m['nsat'] += 1
            elif usable(s):
                m['vals'].append((s['m'] + off, s['e'], bool(s.get('near_sat'))))
                if not np.isfinite(m['mref']) or (m['ref_near'] and not s.get('near_sat')):
                    m['mref'], m['ref_near'] = s['m'] + off, bool(s.get('near_sat'))
            if not s['edge']:
                m['edge'] = False
        if k > 0 and n_new:
            log(f"    {n_new} stars added that were not measured in the frames before")
    out = []
    n_allsat = n_partsat = 0
    for m in master:
        v = [x for x in m['vals'] if not x[2]] or m['vals']      # near-saturated only as a last resort
        if v:
            mm = np.array([a for a, _, _ in v]); e = np.array([b for _, b, _ in v])
            w = 1.0 / e ** 2
            mean = float(np.sum(w * mm) / np.sum(w))
            err = float(1.0 / np.sqrt(np.sum(w)))
            if len(v) > 2:
                err = max(err, float(np.std(mm, ddof=1) / np.sqrt(len(v))))
            n_partsat += m['nsat'] > 0
        else:
            mean, err = np.nan, np.nan
            n_allsat += m['nsat'] > 0
        out.append({'ra': m['ra'], 'dec': m['dec'], 'r': m['r'], 'x': m['x'], 'y': m['y'], 'm': mean, 'e': err,
                    'n': len(v), 'n_sat': m['nsat'], 'sat': bool(m['nsat'] and not v),
                    'near_sat': bool(v and all(x[2] for x in v)),
                    'blend': bool(m['blend']), 'edge': bool(m['edge']),
                    'snr': (1.0857 / err) if err and np.isfinite(err) else 0.0})
    if n_allsat or n_partsat:
        log(f"  saturation: {n_partsat} stars measured only in the frames where they are not saturated; "
            f"{n_allsat} saturated in every frame - left out")
    return out


# ----------------------------------------------------------------------------- 3. pair the bands
def pair_bands(b1, b2, tol_arcsec=2.0):
    """Stars measured in both bands (b1 = blue, b2 = red); position = mean."""
    idx = match_xy([s['ra'] for s in b2], [s['dec'] for s in b2], [s['ra'] for s in b1], [s['dec'] for s in b1],
                   tol_arcsec)
    out = []
    for j, i in enumerate(idx):
        if i < 0:
            continue
        s1, s2 = b1[i], b2[j]
        if not (np.isfinite(s1['m']) and np.isfinite(s2['m'])):
            continue
        out.append({'ra': (s1['ra'] + s2['ra']) / 2, 'dec': (s1['dec'] + s2['dec']) / 2, 'r': s2['r'],
                    'x': s2['x'], 'y': s2['y'],
                    'b1': s1['m'], 'e1': s1['e'], 'b2': s2['m'], 'e2': s2['e'],
                    'n1': s1['n'], 'n2': s2['n'],
                    # only near-saturated measurements left (peak > 80 % of the saturation level)
                    'sat': bool(s1['sat'] or s2['sat'] or s1.get('near_sat') or s2.get('near_sat')),
                    'n_sat': s1.get('n_sat', 0) + s2.get('n_sat', 0),
                    'blend': s1['blend'] or s2['blend'], 'edge': s1['edge'] or s2['edge']})
    return out


# ----------------------------------------------------------------------------------- 4. calibrate
def _clip_mean(y, e, nsig=3.0, iters=5):
    """Weighted mean with iterative sigma clipping; returns (mean, err, rms, mask)."""
    y, e = np.asarray(y, float), np.asarray(e, float)
    m = np.isfinite(y) & np.isfinite(e)
    mean = np.nan
    for _ in range(iters):
        if m.sum() < 2:
            break
        w = 1.0 / (e[m] ** 2 + 0.01 ** 2)
        mean = float(np.sum(w * y[m]) / np.sum(w))
        rms = 1.4826 * np.median(np.abs(y[m] - mean))
        new = m & (np.abs(y - mean) <= max(nsig * rms, 0.02))
        if new.sum() == m.sum():
            break
        m = new
    if m.sum() == 0:
        return np.nan, np.nan, np.nan, m
    w = 1.0 / (e[m] ** 2 + 0.01 ** 2)
    mean = float(np.sum(w * y[m]) / np.sum(w))
    rms = float(np.std(y[m], ddof=1)) if m.sum() > 1 else np.nan
    err = rms / np.sqrt(m.sum()) if m.sum() > 1 else float(e[m][0])
    return mean, float(err), rms, m


def _clip_line(x, y, e, nsig=3.0, iters=5):
    """Weighted straight line y = a + b x with sigma clipping; (a, b, eb, rms, mask)."""
    x, y, e = (np.asarray(v, float) for v in (x, y, e))
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(e)
    a = b = eb = rms = np.nan
    for _ in range(iters + 1):
        if m.sum() < 5:
            return np.nan, np.nan, np.nan, np.nan, m
        w = 1.0 / (e[m] ** 2 + 0.01 ** 2)
        A = np.vstack([np.ones(m.sum()), x[m]]).T
        cov = np.linalg.inv(A.T @ (A * w[:, None]))
        a, b = cov @ (A.T @ (w * y[m]))
        res = y - (a + b * x)
        rms = 1.4826 * np.median(np.abs(res[m]))
        eb = float(np.sqrt(cov[1, 1]) * max(1.0, np.sqrt(np.sum(w * res[m] ** 2) / max(m.sum() - 2, 1))))
        new = m & (np.abs(res) <= max(nsig * rms, 0.02))
        if new.sum() == m.sum():
            break
        m = new
    return float(a), float(b), eb, float(rms), m


def match_catalogue(stars, ref_stars, band1, band2, tol_arcsec=2.0):
    """Catalogue magnitudes (cat1, cat2) of the paired stars (nan if no match / no value)."""
    from python.calibration import band_mag
    for s in stars:
        s['cat1'] = s['cat2'] = np.nan
        s['cat_id'] = ''
    if not ref_stars or not stars:
        return 0
    idx = match_xy([s['ra'] for s in stars], [s['dec'] for s in stars],
                   [c['ra_deg'] for c in ref_stars], [c['dec_deg'] for c in ref_stars], tol_arcsec)
    n = 0
    for s, j in zip(stars, idx):
        if j < 0:
            continue
        c = ref_stars[j]
        s['cat1'], s['cat2'] = band_mag(c, band1), band_mag(c, band2)
        s['cat_id'] = c.get('cat_id', '')
        n += np.isfinite(s['cat1']) and np.isfinite(s['cat2'])
    return int(n)


def calibrate(stars, band1, band2, mode='setup', coeffs=None, err_max=0.05, r_min=None):      # v5.29: unused log parameter removed
    """Standard magnitudes X1, X2 and colour C = X1 - X2 of all paired stars.

    mode 'setup': T1, T2 = coeffs (from the instrument setup); 'field': T1, T2 fitted from the
    catalogue stars of this field (needs a colour range); 'none': T1 = T2 = 0 (zero points only);
    'instrumental': no catalogue - X = instrumental magnitude per second.
    Calibration stars: catalogue match, not saturated/blended/edge, errors <= err_max.
    v5.18: r_min (arcmin) - only catalogue stars at least r_min from the centre: in the unresolved core of a
    globular cluster both the own photometry and the catalogue are blended, and the many bright core stars
    dominate the zero points (M 2, MWT 4 x 60 s: V by 0.16, B by 0.25 mag). Without r_min the residuals of the
    calibration stars are checked against the distance from the centre (radial_check); a note gives the
    radius beyond which they agree.
    Returns a summary dict (Z1, Z2, T1, T2, errors, n, rms, mode used, notes, r_min, radial)."""
    info = {'band1': band1, 'band2': band2, 'mode': mode, 'notes': []}
    cand = [s for s in stars if np.isfinite(s.get('cat1', np.nan)) and np.isfinite(s.get('cat2', np.nan))
            and not s['sat'] and not s['blend'] and not s['edge'] and s['e1'] <= err_max and s['e2'] <= err_max]
    try:
        r_min = float(r_min) if r_min not in (None, '') else None
    except (TypeError, ValueError):
        r_min = None
    cal = [s for s in cand if not r_min or s.get('r', np.inf) >= r_min]
    if r_min:
        info['notes'].append(f"calibration stars only beyond {r_min:g}' from the centre: {len(cal)} of {len(cand)}")
    for s in stars:
        s['cal'] = False
    if mode != 'instrumental' and len(cal) < 3:
        info['notes'].append(f"only {len(cal)} catalogue stars usable - instrumental magnitudes shown")
        mode = 'instrumental'
    if mode == 'instrumental':
        for s in stars:
            s['X1'], s['X2'] = s['b1'], s['b2']
            s['C'] = s['b1'] - s['b2']
            s['eX1'], s['eX2'] = s['e1'], s['e2']
            s['eC'] = float(np.hypot(s['e1'], s['e2']))
        info.update(mode='instrumental', T1=0.0, T2=0.0, Z1=0.0, Z2=0.0, eZ1=0.0, eZ2=0.0, n=0, rms1=np.nan,
                    rms2=np.nan)
        return info
    b1 = np.array([s['b1'] for s in cal]); b2 = np.array([s['b2'] for s in cal])
    e1 = np.array([s['e1'] for s in cal]); e2 = np.array([s['e2'] for s in cal])
    X1 = np.array([s['cat1'] for s in cal]); X2 = np.array([s['cat2'] for s in cal])
    Ccat = X1 - X2
    T1 = T2 = 0.0
    if mode == 'setup':
        T1, T2 = coeffs if coeffs else (None, None)
        if T1 is None or T2 is None:
            info['notes'].append(f"setup has no {band1}/{band2} coefficients - fitted in the field instead")
            mode = 'field'
    if mode == 'field':
        a1, t1, et1, _, m1 = _clip_line(Ccat, X1 - b1, e1)
        a2, t2, et2, _, m2 = _clip_line(Ccat, X2 - b2, e2)
        crange = np.nanpercentile(Ccat, 95) - np.nanpercentile(Ccat, 5) if len(Ccat) > 5 else 0.0
        if not (np.isfinite(t1) and np.isfinite(t2)) or crange < 0.3:
            info['notes'].append(f"colour range of the catalogue stars too small ({crange:.2f}) or too few stars"
                                 " - coefficients set to 0")
            T1 = T2 = 0.0
            mode = 'none'
        else:
            T1, T2 = t1, t2
            info['eT1'], info['eT2'] = et1, et2
            info['notes'].append(f"fitted: T{band1.lower()} = {t1:+.3f} +- {et1:.3f}, "
                                 f"T{band2.lower()} = {t2:+.3f} +- {et2:.3f} (colour range {crange:.2f})")
    T1, T2 = float(T1), float(T2)
    Z1, eZ1, rms1, k1 = _clip_mean(X1 - b1 - T1 * Ccat, e1)
    Z2, eZ2, rms2, k2 = _clip_mean(X2 - b2 - T2 * Ccat, e2)
    keep = k1 & k2
    if keep.sum() >= 2:             # final zero points from the stars that pass both clips
        def wm(y, e):
            w = 1.0 / (e[keep] ** 2 + 0.01 ** 2)
            return float(np.sum(w * y[keep]) / np.sum(w)), float(np.std(y[keep], ddof=1) / np.sqrt(keep.sum()))
        Z1, eZ1 = wm(X1 - b1 - T1 * Ccat, e1)
        Z2, eZ2 = wm(X2 - b2 - T2 * Ccat, e2)
    for s, k in zip(cal, keep):
        s['cal'] = bool(k)
    den = 1.0 - T1 + T2
    for s in stars:
        C = (s['b1'] - s['b2'] + Z1 - Z2) / den
        s['C'] = C
        s['X1'] = s['b1'] + Z1 + T1 * C
        s['X2'] = s['b2'] + Z2 + T2 * C
        s['eC'] = float(np.hypot(s['e1'], s['e2']) / abs(den))
        s['eX1'] = float(np.sqrt(s['e1'] ** 2 + (T1 * s['eC']) ** 2 + eZ1 ** 2))
        s['eX2'] = float(np.sqrt(s['e2'] ** 2 + (T2 * s['eC']) ** 2 + eZ2 ** 2))
    res1 = [s['X1'] - s['cat1'] for s in cal if s['cal']]
    res2 = [s['X2'] - s['cat2'] for s in cal if s['cal']]
    resc = [s['C'] - (s['cat1'] - s['cat2']) for s in cal if s['cal']]
    info.update(mode=mode, T1=T1, T2=T2, Z1=Z1, Z2=Z2, eZ1=eZ1, eZ2=eZ2, n=int(keep.sum()), n_cand=len(cal),
                rms1=float(np.std(res1)) if len(res1) > 1 else np.nan,
                rms2=float(np.std(res2)) if len(res2) > 1 else np.nan,
                rmsC=float(np.std(resc)) if len(resc) > 1 else np.nan,
                offC=float(np.median(resc)) if resc else np.nan, r_min=r_min)
    rc = radial_check(cand)
    info['radial'] = rc
    if rc and rc['offset'] > 0.05:
        where = 'inside' if not r_min else f"inside {r_min:g}' (not used)"
        info['notes'].append(
            f"catalogue stars near the centre ({where}) deviate: within {rc['r_inner']:.1f}' by {band1} "
            f"{rc['d1']:+.2f}, {band2} {rc['d2']:+.2f} mag against those further out - crowded core (both the "
            f"photometry and the catalogue blended)? " + (f"Calibrate only beyond ~{rc['r_ok']:.1f}' and select stars "
                                                         f"from that distance on (Distance from)." if not r_min or r_min < rc['r_ok']
                                                         else f"Select stars from ~{rc['r_ok']:.1f}' on (Distance from)."))
    return info


def radial_check(cand, n_ring=25, tol=0.05):
    """v5.18: residuals (calibrated - catalogue) of the catalogue stars against the distance r from the centre.
    Reference = median of the outer half (by r). Returns dict r_inner (radius of the inner third), d1, d2
    (median residual offsets of the inner third against the reference), offset (max |d1|, |d2|) and r_ok
    (going outwards: the outer edge of the last ring of n_ring stars that deviates by more than tol
    before two rings in a row agree; 0.05 mag - B residuals of single rings scatter by ~0.04), or None with fewer than 30 stars."""
    rows = [(s.get('r', np.nan), s['X1'] - s['cat1'], s['X2'] - s['cat2']) for s in cand
            if np.isfinite(s.get('r', np.nan)) and np.isfinite(s.get('X1', np.nan)) and np.isfinite(s.get('X2', np.nan))]
    if len(rows) < 30:
        return None
    a = np.array(sorted(rows))
    r, d1, d2 = a[:, 0], a[:, 1], a[:, 2]
    n = len(r)
    ref1, ref2 = np.median(d1[n // 2:]), np.median(d2[n // 2:])
    k = n // 3
    o1, o2 = float(np.median(d1[:k]) - ref1), float(np.median(d2[:k]) - ref2)
    r_ok, good = float(r[0]), 0
    for j in range(0, n - n_ring + 1, max(1, n_ring // 2)):        # outwards until two rings in a row agree
        m1, m2 = np.median(d1[j:j + n_ring]) - ref1, np.median(d2[j:j + n_ring]) - ref2
        if max(abs(m1), abs(m2)) > tol:
            good = 0
            r_ok = float(r[min(j + n_ring, n - 1)])
        else:
            good += 1
            if good >= 2:
                break
    return {'r_inner': float(r[k - 1]), 'd1': o1, 'd2': o2, 'offset': max(abs(o1), abs(o2)), 'r_ok': r_ok}


def setup_pair_coeffs(stored, band1, band2):
    """(T1, T2, note) for a band pair from an instrument setup's coefficients {name: value};
    a missing band coefficient is derived from the colour coefficient Tc = 1/(1 - T1 + T2)."""
    names = PAIR_COEFFS.get((band1, band2))
    if not names:
        return None, None, f"no coefficient names for {band1}-{band2}"
    n1, n2, nc = names
    t1, t2, tc = stored.get(n1), stored.get(n2), stored.get(nc)
    note = []
    if t1 is None and t2 is not None and tc:
        t1 = 1.0 + t2 - 1.0 / tc
        note.append(f"{n1} derived from {nc}")
    if t2 is None and t1 is not None and tc:
        t2 = t1 - 1.0 + 1.0 / tc
        note.append(f"{n2} derived from {nc}")
    if t1 is None and t2 is None and tc:
        t1, t2 = 0.0, 1.0 / tc - 1.0          # colour fully transformed, red band as measured
        note.append(f"only {nc} known: {n1} = 0, {n2} = 1/{nc} - 1")
    return t1, t2, "; ".join(note)


# ------------------------------------------------------------------------------------ 5. members
def _vizier_query(fn, log=print):
    """Run fn(Vizier class kwargs) on the default server and the mirrors until one answers."""
    from python import online
    last = None
    for srv in VIZIER_SERVERS:
        key = 'vizier' if srv is None else f"vizier:{srv}"
        if not online.available(key):
            continue
        try:
            r = fn({} if srv is None else {'vizier_server': srv})
            online.ok(key)
            if srv:
                log(f"VizieR mirror {srv} used.")
            return r
        except Exception as e:
            last = e
            online.failed(key, e)
    raise RuntimeError(f"no VizieR server answered ({last})")


def _cache_dir():
    from python import paths
    d = paths.output('cluster_members')
    os.makedirs(d, exist_ok=True)
    return d


# v5.16: Messier and common names -> the names used by Hunt & Reffert 2023 (NGC/IC/Melotte)
MESSIER_CLUSTERS = {
    # open clusters
    6: 'NGC 6405', 7: 'NGC 6475', 11: 'NGC 6705', 16: 'NGC 6611', 18: 'NGC 6613', 21: 'NGC 6531',
    23: 'NGC 6494', 25: 'IC 4725', 26: 'NGC 6694', 29: 'NGC 6913', 34: 'NGC 1039', 35: 'NGC 2168',
    36: 'NGC 1960', 37: 'NGC 2099', 38: 'NGC 1912', 39: 'NGC 7092', 41: 'NGC 2287', 44: 'NGC 2632',
    45: 'Melotte 22', 46: 'NGC 2437', 47: 'NGC 2422', 48: 'NGC 2548', 50: 'NGC 2323', 52: 'NGC 7654',
    67: 'NGC 2682', 93: 'NGC 2447', 103: 'NGC 581',
    # globular clusters
    2: 'NGC 7089', 3: 'NGC 5272', 4: 'NGC 6121', 5: 'NGC 5904', 9: 'NGC 6333', 10: 'NGC 6254',
    12: 'NGC 6218', 13: 'NGC 6205', 14: 'NGC 6402', 15: 'NGC 7078', 19: 'NGC 6273', 22: 'NGC 6656',
    28: 'NGC 6626', 30: 'NGC 7099', 53: 'NGC 5024', 54: 'NGC 6715', 55: 'NGC 6809', 56: 'NGC 6779',
    62: 'NGC 6266', 68: 'NGC 4590', 69: 'NGC 6637', 70: 'NGC 6681', 71: 'NGC 6838', 72: 'NGC 6981',
    75: 'NGC 6864', 79: 'NGC 1904', 80: 'NGC 6093', 92: 'NGC 6341', 107: 'NGC 6171'}
COMMON_CLUSTER_NAMES = {
    'pleiades': 'Melotte 22', 'hyades': 'Melotte 25', 'praesepe': 'NGC 2632', 'beehive': 'NGC 2632',
    'comaberenices': 'Melotte 111', 'comastarcluster': 'Melotte 111', 'alphapersei': 'Melotte 20',
    'alphapercluster': 'Melotte 20', 'hpersei': 'NGC 869', 'hper': 'NGC 869', 'chipersei': 'NGC 884',
    'chiper': 'NGC 884', 'wildduck': 'NGC 6705', 'butterflycluster': 'NGC 6405', 'ptolemycluster': 'NGC 6475',
    'jewelbox': 'NGC 4755', 'owlcluster': 'NGC 457', 'christmastree': 'NGC 2264', 'doublecluster': 'NGC 869'}


def cluster_aliases(name):
    """v5.16: names to try in Hunt & Reffert 2023 for a cluster name: the name itself, and for Messier
    numbers ('M 37', 'M37', 'Messier 37') or common names ('Pleiades', 'h Per') the catalogue name
    ('NGC 2099', 'Melotte 22', ...)."""
    import re
    nm = str(name or '').strip()
    out = [nm] if nm else []
    m = re.fullmatch(r'(?:m|messier)\s*_?(\d{1,3})', nm.lower())
    alt = MESSIER_CLUSTERS.get(int(m.group(1))) if m else COMMON_CLUSTER_NAMES.get(name_key(nm))
    if alt and name_key(alt) != name_key(nm):
        out.insert(0, alt)
    return out


def cluster_info(name, log=print):
    """Centre (deg) and radii (arcmin) of a cluster from Hunt & Reffert 2023 (cached per name).
    Returns dict name, ra, dec, r50, rt or None. v5.16: Messier and common names are translated
    (M 37 -> NGC 2099, Pleiades -> Melotte 22, see cluster_aliases)."""
    names = cluster_aliases(name)
    keys = [name_key(n) for n in names if name_key(n)]
    if not keys:
        return None
    cache = os.path.join(_cache_dir(), 'clusters_HR23.csv')
    rows = []
    if os.path.exists(cache):
        with open(cache, newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        for key in keys:
            for r in rows:
                if name_key(r['name']) == key or key in [name_key(a) for a in r.get('all_names', '').split(';')]:
                    return {k: (float(v) if k in ('ra', 'dec', 'r50', 'rt') else v) for k, v in r.items()}

    def q(kw):
        from astroquery.vizier import Vizier
        v = Vizier(columns=['Name', 'AllNames', 'RA_ICRS', 'DE_ICRS', 'r50', 'rt', 'N', 'Plx', 'dist50'],
                   row_limit=-1, **kw)
        v.TIMEOUT = 30
        cand = []
        for n_ in names:
            for c_ in (n_, n_.replace(' ', '_')):
                if c_ not in cand:
                    cand.append(c_)
        for c in cand:
            t = v.query_constraints(catalog=CLUSTER_TABLE, Name=f"={c}")
            if t and len(t[0]):
                return t[0]
        return None
    t = _vizier_query(q, log)
    if t is None or not len(t):
        return None
    r = t[0]
    rec = {'name': str(r['Name']), 'all_names': str(r['AllNames']).replace(',', ';'),
           'ra': float(r['RA_ICRS']), 'dec': float(r['DE_ICRS']),
           'r50': float(r['r50']) * 60.0, 'rt': float(r['rt']) * 60.0,
           'n': str(r['N']), 'plx': str(r['Plx']), 'dist_pc': str(r['dist50'])}
    rows.append(rec)
    with _pth.atomic_open(cache, 'w', newline='', encoding='utf-8') as f:     # v5.29: atomic (cache)
        w = csv.DictWriter(f, fieldnames=list(rec.keys()))
        w.writeheader()
        for x in rows:
            w.writerow({k: x.get(k, '') for k in rec.keys()})
    return rec


def fetch_members(ra, dec, radius_arcmin, source='HR23', refresh=False, log=print):
    """Members of all clusters within the radius from VizieR (cached as CSV).
    Returns (members, path): members = list of {'cluster','ra','dec','prob','gmag','bp_rp','plx','id'}."""
    src = MEMBER_SOURCES[source]
    fn = os.path.join(_cache_dir(), f"members_{source}_{ra:.3f}_{dec:+.3f}_{radius_arcmin:.1f}.csv")
    if os.path.exists(fn) and not refresh:
        log(f"Members from the cache: {os.path.basename(fn)}")
        return read_member_file(fn), fn
    if not refresh:                     # v5.13.1: a cached list of a larger circle that covers this one
        import glob as _glob
        import re as _re
        best = None
        for f_ in _glob.glob(os.path.join(_cache_dir(), f"members_{source}_*.csv")):
            m_ = _re.match(rf"members_{source}_(-?[0-9.]+)_([-+][0-9.]+)_([0-9.]+)\.csv$", os.path.basename(f_))
            if not m_:
                continue
            r0, d0, R0 = (float(x) for x in m_.groups())
            if ang_sep_arcmin(ra, dec, r0, d0) + radius_arcmin <= R0 + 0.05 and (best is None or R0 < best[1]):
                best = (f_, R0)
        if best:
            mem = [m for m in read_member_file(best[0])
                   if ang_sep_arcmin(ra, dec, m['ra'], m['dec']) <= radius_arcmin]
            log(f"Members from the cache (larger circle): {os.path.basename(best[0])}, {len(mem)} within "
                f"{radius_arcmin:g}'")
            return mem, best[0]

    def q(kw):
        from astroquery.vizier import Vizier
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        v = Vizier(columns=src['cols'], row_limit=-1, **kw)
        v.TIMEOUT = 40
        r = v.query_region(SkyCoord(ra * u.deg, dec * u.deg), radius=radius_arcmin * u.arcmin,
                           catalog=src['table'])
        return r[0] if r else []
    t = _vizier_query(q, log)
    out = []
    for row in t:
        def g(c):
            try:
                v = row[c]
                return float(v) if v is not np.ma.masked else np.nan
            except (KeyError, TypeError, ValueError):
                return np.nan
        out.append({'cluster': str(row[src['name']]).strip(), 'ra': g('RA_ICRS'), 'dec': g('DE_ICRS'),
                    'prob': g(src['prob']), 'gmag': g('Gmag'), 'bp_rp': g('BP-RP'), 'plx': g('Plx'),
                    'id': str(row[src['cols'][1]]) if src['cols'][1] in t.colnames else ''})
    with _pth.atomic_open(fn, 'w', newline='', encoding='utf-8') as f:     # v5.29: atomic (cache)
        w = csv.writer(f)
        w.writerow(['# ' + src['label'] + ' (VizieR ' + src['table'] + ')'])
        w.writerow(['cluster', 'ra', 'dec', 'prob', 'gmag', 'bp_rp', 'plx', 'id'])
        for m in out:
            w.writerow([m['cluster'], f"{m['ra']:.7f}", f"{m['dec']:.7f}", m['prob'], m['gmag'], m['bp_rp'],
                        m['plx'], m['id']])
    log(f"{len(out)} members of {len({m['cluster'] for m in out})} cluster(s) retrieved; saved as {fn}")
    return out, fn


_ALIASES = {'ra': ['ra', 'ra_icrs', 'raj2000', 'ra_deg', '_raj2000', 'radeg'],
            'dec': ['dec', 'de', 'de_icrs', 'dej2000', 'dec_deg', '_dej2000', 'dedeg'],
            'prob': ['prob', 'proba', 'probability', 'pmemb', 'p'],
            'cluster': ['cluster', 'name', 'cl', 'clustername'],
            'plx': ['plx', 'parallax', 'pi']}


def read_member_file(path):
    """Member list from a CSV/TSV/semicolon file with RA/Dec in degrees (or sexagesimal) and
    optional probability and cluster-name columns. Lines starting with '#' are skipped."""
    with open(path, encoding='utf-8-sig', errors='replace') as f:
        lines = [l for l in f if l.strip() and not l.lstrip().startswith('#')]
    if not lines:
        return []
    head = lines[0]
    delim = max([',', ';', '\t', '|'], key=head.count)
    if head.count(delim) == 0:
        delim = None
    rows = list(csv.reader(lines, delimiter=delim)) if delim else [l.split() for l in lines]
    cols = [c.strip().lower().lstrip('_') for c in rows[0]]
    idx = {}
    for k, al in _ALIASES.items():
        for a in al:
            if a.lstrip('_') in cols:
                idx[k] = cols.index(a.lstrip('_'))
                break
    if 'ra' not in idx or 'dec' not in idx:
        raise ValueError(f"no RA/Dec columns found in {os.path.basename(path)} (columns: {', '.join(rows[0])})")
    out = []
    for r in rows[1:]:
        try:
            ra_t, de_t = r[idx['ra']].strip(), r[idx['dec']].strip()
            try:
                ra_, de_ = float(ra_t), float(de_t)
            except ValueError:
                from astropy.coordinates import SkyCoord
                import astropy.units as u
                c = SkyCoord(ra_t, de_t, unit=(u.hourangle, u.deg))
                ra_, de_ = c.ra.deg, c.dec.deg
        except (IndexError, ValueError):
            continue
        prob = np.nan
        if 'prob' in idx:
            try:
                prob = float(r[idx['prob']])
            except (IndexError, ValueError):
                pass
        plx = np.nan
        if 'plx' in idx:
            try:
                plx = float(r[idx['plx']])
            except (IndexError, ValueError):
                pass
        out.append({'cluster': r[idx['cluster']].strip() if 'cluster' in idx and idx['cluster'] < len(r) else '',
                    'ra': ra_, 'dec': de_, 'prob': prob, 'plx': plx})
    return out


def cluster_names(members):
    """[(name, count)] most numerous first."""
    from collections import Counter
    return Counter(m['cluster'] for m in members).most_common()


def mark_members(stars, members, cluster=None, tol_arcsec=2.0):
    """s['member'] (bool) and s['prob'] for the stars; only members of `cluster` (all if None/'')."""
    key = name_key(cluster) if cluster else ''
    mm = [m for m in members if not key or name_key(m['cluster']) == key]
    for s in stars:
        s['member'], s['prob'], s['plx'] = False, np.nan, np.nan
    if not mm or not stars:
        return 0
    idx = match_xy([s['ra'] for s in stars], [s['dec'] for s in stars], [m['ra'] for m in mm],
                   [m['dec'] for m in mm], tol_arcsec)
    n = 0
    for s, j in zip(stars, idx):
        if j >= 0:
            s['member'], s['prob'] = True, mm[j]['prob']
            s['plx'] = mm[j].get('plx', np.nan)
            n += 1
    return n


# ---------------------------------------------------------------------------------- 6. selection
def select(stars, cuts):
    """Boolean mask of the stars passing the cuts. cuts keys (all optional):
    mag_min, mag_max (on the red-band magnitude X2, or X1 with 'mag_band'=1), col_min, col_max,
    err_max (colour error), r_min, r_max (arcmin; r_min v5.18: leave the core out), no_sat, no_blend, members_only,
    prob_min."""
    def val(k):
        v = cuts.get(k)
        try:
            # v5.29: a decimal comma is accepted (was ignored -> no cut)
            return float(str(v).strip().replace(',', '.')) if str(v if v is not None else '').strip() else None
        except (TypeError, ValueError):
            return None
    mk = 'X1' if cuts.get('mag_band') == 1 else 'X2'
    out = []
    for s in stars:
        m, c = s.get(mk, np.nan), s.get('C', np.nan)
        ok = np.isfinite(m) and np.isfinite(c) and not s.get('edge')
        for k, test in (('mag_min', lambda v: m >= v), ('mag_max', lambda v: m <= v),
                        ('col_min', lambda v: c >= v), ('col_max', lambda v: c <= v),
                        ('err_max', lambda v: s.get('eC', np.inf) <= v), ('r_max', lambda v: s['r'] <= v),
                        ('r_min', lambda v: s['r'] >= v)):
            v = val(k)
            if ok and v is not None:
                ok = test(v)
        if ok and cuts.get('no_sat') and s.get('sat'):
            ok = False
        if ok and cuts.get('no_blend') and s.get('blend'):
            ok = False
        if ok and cuts.get('members_only'):
            pm = val('prob_min')
            ok = bool(s.get('member')) and (pm is None or not np.isfinite(s.get('prob', np.nan))
                                             or s['prob'] >= pm)
        out.append(bool(ok))
    return np.array(out, dtype=bool)


# ------------------------------------------------------------------------------------- output
def write_csv(path, stars, mask, meta, fit=None):
    """All paired stars with calibration, flags and the selection; with a main-sequence fit (v5.13) also
    the dereddened colour, absolute magnitude, spectral class (from the dereddened colour, luminosity
    class V assumed), residual from the sequence and whether the star was used in the fit."""
    b1, b2 = meta['band1'], meta['band2']
    with open(path, 'w', newline='', encoding='utf-8') as f:
        for k, v in meta.items():
            if k not in ('notes',):
                f.write(f"# {k}: {v}\n")
        for n in meta.get('notes', []):
            f.write(f"# note: {n}\n")
        mb = fit['mag_band'] if fit else None
        gc = bool(fit) and fit.get('kind') == 'gc'
        if gc:
            f.write(f"# globular-cluster fit: V(HB) {fit['V_HB']:.2f}, [Fe/H] {fit['feh']:+.2f}, E(B-V) "
                    f"{fit['E_BV']:.3f}, (m-M)0 {fit['dm0']:.2f}, distance {fit['dist_pc']:.0f} pc; "
                    f"used_in_fit = red giant used, hb_star = horizontal-branch star\n")
        elif fit:
            f.write(f"# main-sequence fit: E(B-V) {fit['E_BV']:.3f}, (m-M)0 {fit['dm0']:.2f}, distance "
                    f"{fit['dist_pc']:.0f} pc; spectral class from ({b1}-{b2})0 assuming luminosity class V "
                    f"(evolved stars: the class of a dwarf of that colour); ms_residual = M_abs - M(sequence), "
                    f"negative = brighter\n")
        w = csv.writer(f)
        head = ['ra_deg', 'dec_deg', 'r_arcmin', 'x', 'y', b2, f"e_{b2}", b1, f"e_{b1}", f"{b1}-{b2}",
                f"e_{b1}-{b2}", f"inst_{b1}", f"inst_{b2}", f"n_{b1}", f"n_{b2}", 'saturated', 'close_pair',
                f"cat_{b1}", f"cat_{b2}", 'cat_id', 'calibration_star', 'member', 'member_prob', 'selected']
        if fit:
            head += [f"({b1}-{b2})0", f"M_{mb}", f"e_M_{mb}", 'spectral_class', 'ms_residual', 'used_in_fit']
            if gc:
                head += ['hb_star']
        w.writerow(head)
        for s, sel in zip(stars, mask):
            def F(v, nd=4):
                return f"{v:.{nd}f}" if v is not None and np.isfinite(v) else ''
            row = [f"{s['ra']:.6f}", f"{s['dec']:.6f}", F(s['r'], 3), F(s['x'], 1), F(s['y'], 1),
                   F(s.get('X2')), F(s.get('eX2')), F(s.get('X1')), F(s.get('eX1')), F(s.get('C')),
                   F(s.get('eC')), F(s['b1']), F(s['b2']), s['n1'], s['n2'], int(s['sat']), int(s['blend']),
                   F(s.get('cat1', np.nan), 3), F(s.get('cat2', np.nan), 3), s.get('cat_id', ''),
                   int(bool(s.get('cal'))), int(bool(s.get('member'))), F(s.get('prob', np.nan), 3),
                   int(bool(sel))]
            if fit:
                row += [F(s.get('C0'), 3), F(s.get('M_abs'), 3), F(s.get('eM_abs'), 3), s.get('spt', ''),
                        F(s.get('ms_res'), 3), int(bool(s.get('fit_used')))]
                if gc:
                    row += [int(bool(s.get('hb')))]
            w.writerow(row)


def plot(fig, stars, mask, meta, show_removed=True, show_errors=False, title='', fit=None):
    """Colour-magnitude diagram (left) and sky map (right); with a main-sequence fit a second
    row with the fitted diagram (absolute-magnitude scale, spectral classes)."""
    fig.clear()
    gs = fig.add_gridspec(2 if fit else 1, 2, width_ratios=[1.6, 1.0], height_ratios=[1, 1.15] if fit else [1])
    ax = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    b1, b2 = meta.get('band1', 'B'), meta.get('band2', 'V')
    mk = 'X1' if meta.get('mag_band') == 1 else 'X2'
    mb = b1 if mk == 'X1' else b2
    inst = meta.get('mode') == 'instrumental'
    C = np.array([s.get('C', np.nan) for s in stars]); M = np.array([s.get(mk, np.nan) for s in stars])
    eC = np.array([s.get('eC', np.nan) for s in stars]); eM = np.array([s.get('e' + mk, np.nan) for s in stars])
    mem = np.array([bool(s.get('member')) for s in stars])
    mask = np.asarray(mask, dtype=bool)
    have_mem = mem.any()
    if show_removed and (~mask).any():
        ax.scatter(C[~mask], M[~mask], s=6, c='#c8c8c8', lw=0, label=f"removed ({int((~mask).sum())})", zorder=1)
    sel_nm = mask & ~mem
    sel_m = mask & mem
    if show_errors:
        ax.errorbar(C[mask], M[mask], xerr=eC[mask], yerr=eM[mask], fmt='none', ecolor='#9aa7b5', lw=0.6,
                    zorder=2)
    if sel_nm.any():
        ax.scatter(C[sel_nm], M[sel_nm], s=11, c='#1f3b63', lw=0,
                   label=("non-members" if have_mem else "selected") + f" ({int(sel_nm.sum())})", zorder=3)
    if sel_m.any():
        ax.scatter(C[sel_m], M[sel_m], s=16, c='#d1495b', lw=0, label=f"members ({int(sel_m.sum())})", zorder=4)
    # v5.19: axis limits from the bulk of the stars (a few faint stars with absurd colours no longer
    # squeeze the diagram), always including all selected stars
    okp = np.isfinite(C) & np.isfinite(M) & (mask | bool(show_removed))
    if okp.sum() >= 20:
        c_lo, c_hi = np.percentile(C[okp], [0.5, 99.5]); m_lo, m_hi = np.percentile(M[okp], [0.2, 99.8])
        sk = mask & np.isfinite(C) & np.isfinite(M)
        if sk.any():
            c_lo, c_hi = min(c_lo, C[sk].min()), max(c_hi, C[sk].max())
            m_lo, m_hi = min(m_lo, M[sk].min()), max(m_hi, M[sk].max())
        ax.set_xlim(c_lo - 0.1, c_hi + 0.1)
        ax.set_ylim(m_lo - 0.3, m_hi + 0.3)
    ax.invert_yaxis()
    ax.set_xlabel(f"{b1} - {b2}" + (" (instrumental)" if inst else ""))
    ax.set_ylabel(mb + (" (instrumental, per second)" if inst else ""))
    ax.grid(alpha=0.25)
    ax.legend(loc='upper right', fontsize=8, framealpha=0.9)
    ax.set_title(title or "Colour-magnitude diagram", fontsize=10)

    # sky map (arcmin offsets from the centre, east to the left)
    ra0, dec0 = meta.get('ra0'), meta.get('dec0')
    if ra0 is not None:
        ra = np.array([s['ra'] for s in stars]); de = np.array([s['dec'] for s in stars])
        dx = ((ra - ra0 + 180) % 360 - 180) * np.cos(np.radians(dec0)) * 60.0
        dy = (de - dec0) * 60.0
        size = np.clip(3 + 2.2 * (np.nanmax(M[np.isfinite(M)]) - M if np.isfinite(M).any() else 0), 2, 40)
        size = np.where(np.isfinite(size), size, 2)
        ax2.scatter(dx[~mask], dy[~mask], s=size[~mask] * 0.6, c='#c8c8c8', lw=0)
        ax2.scatter(dx[sel_nm], dy[sel_nm], s=size[sel_nm], c='#1f3b63', lw=0)
        ax2.scatter(dx[sel_m], dy[sel_m], s=size[sel_m], c='#d1495b', lw=0)
        R = meta.get('radius', None)
        if R:
            t = np.linspace(0, 2 * np.pi, 200)
            ax2.plot(R * np.cos(t), R * np.sin(t), color='#888', lw=0.8)
            rmax = meta.get('r_max')
            if rmax and rmax < R:
                ax2.plot(rmax * np.cos(t), rmax * np.sin(t), color='#d1495b', lw=0.8, ls='--')
            rmin = meta.get('r_min')
            if rmin and rmin < R:                                   # v5.18: core left out
                ax2.plot(rmin * np.cos(t), rmin * np.sin(t), color='#d1495b', lw=0.8, ls=':')
            ax2.set_xlim(R * 1.05, -R * 1.05)
            ax2.set_ylim(-R * 1.05, R * 1.05)
        ax2.set_aspect('equal')
        ax2.set_xlabel("RA offset (arcmin, E left)")
        ax2.set_ylabel("Dec offset (arcmin)")
        ax2.set_title("Field (symbol size ~ brightness)", fontsize=10)
        ax2.grid(alpha=0.25)
    if fit:
        if fit.get('kind') == 'gc':                       # v5.19: globular-cluster fit
            from python import globular_fit as gf
            gf.plot_gc(fig.add_subplot(gs[1, :]), stars, mask, fit)
        else:
            plot_fit(fig.add_subplot(gs[1, :]), stars, mask, fit, meta)
    fig.tight_layout()


# ------------------------------------------------------------------- 7. main-sequence fit (v5.11)
# Mean dwarf (luminosity class V) sequence: SpT, (B-V)0, M_V, (V-Rc)0, (V-Ic)0 - rounded values after
# Pecaut & Mamajek (2013, ApJS 208, 9; updated online table "A Modern Mean Dwarf Stellar Color and
# Effective Temperature Sequence", E. Mamajek). Accuracy about +-0.1-0.2 mag in M_V. Replace with your
# own table via read_sequence() (CSV with columns spt, bv, mv, vr, vi).
MAIN_SEQUENCE = [
    ('B0', -0.30, -3.7, -0.13, -0.30), ('B1', -0.27, -3.2, -0.12, -0.27), ('B2', -0.24, -2.6, -0.10, -0.23),
    ('B3', -0.20, -1.9, -0.09, -0.20), ('B5', -0.17, -1.2, -0.07, -0.16), ('B7', -0.13, -0.6, -0.05, -0.12),
    ('B8', -0.11, -0.2, -0.04, -0.10), ('B9', -0.07, 0.4, -0.02, -0.05), ('A0', 0.00, 1.1, 0.00, 0.00),
    ('A2', 0.06, 1.4, 0.04, 0.08), ('A5', 0.15, 1.9, 0.09, 0.18), ('A7', 0.21, 2.2, 0.12, 0.24),
    ('F0', 0.30, 2.6, 0.17, 0.37), ('F2', 0.37, 3.0, 0.21, 0.43), ('F5', 0.44, 3.4, 0.25, 0.50),
    ('F8', 0.53, 4.0, 0.30, 0.59), ('G0', 0.59, 4.4, 0.33, 0.66), ('G2', 0.65, 4.8, 0.36, 0.70),
    ('G5', 0.68, 5.1, 0.38, 0.74), ('G8', 0.74, 5.4, 0.41, 0.80), ('K0', 0.82, 5.9, 0.45, 0.87),
    ('K2', 0.91, 6.2, 0.50, 0.99), ('K3', 0.99, 6.6, 0.55, 1.08), ('K5', 1.15, 7.3, 0.65, 1.26),
    ('K7', 1.33, 8.1, 0.78, 1.58), ('M0', 1.43, 8.9, 0.88, 1.84), ('M1', 1.47, 9.4, 0.93, 1.97),
    ('M2', 1.49, 10.1, 0.99, 2.15), ('M3', 1.53, 11.2, 1.11, 2.47), ('M4', 1.63, 12.5, 1.27, 2.81)]

# v5.14: zero-age main sequence for young clusters (< ~300 Myr), solar metallicity Z = 0.0152, from the
# PARSEC v1.2S isochrones (Bressan et al. 2012, MNRAS 427, 127; YBC bolometric corrections - Chen et al. 2019,
# A&A 632, A105 -, Johnson-Cousins
# UBVRI; CMD 3.9, stev.oapd.inaf.it/cmd, retrieved 2026-12-12): for each initial mass the faintest main-
# sequence point of the isochrones log(age) 6.0-10.05; 0.64-8 Msun (B3 to K7). Spectral types from B-V via the
# mean dwarf table. Columns as MAIN_SEQUENCE: SpT, (B-V)0, M_V, (V-Rc)0, (V-Ic)0.
ZAMS_PARSEC = [
    ('B3', -0.217, -1.55, -0.103, -0.242), ('B3', -0.199, -1.18, -0.090, -0.214), ('B4', -0.181, -0.74, -0.081, -0.193),
    ('B5', -0.162, -0.38, -0.071, -0.171), ('B7', -0.137, 0.04, -0.059, -0.144), ('B8', -0.108, 0.46, -0.046, -0.114),
    ('B9', -0.078, 0.92, -0.035, -0.085), ('B9', -0.044, 1.30, -0.023, -0.057), ('A0', -0.013, 1.53, -0.011, -0.031),
    ('A1', 0.035, 1.81, 0.010, 0.012), ('A2', 0.066, 1.93, 0.025, 0.043), ('A5', 0.142, 2.26, 0.071, 0.128),
    ('A6', 0.173, 2.38, 0.091, 0.166), ('A8', 0.238, 2.65, 0.139, 0.256), ('F0', 0.288, 2.88, 0.179, 0.333),
    ('F1', 0.339, 3.13, 0.215, 0.402), ('F2', 0.370, 3.31, 0.236, 0.441), ('F4', 0.412, 3.54, 0.261, 0.488),
    ('F5', 0.453, 3.74, 0.283, 0.529), ('F7', 0.494, 4.03, 0.305, 0.567), ('F8', 0.543, 4.32, 0.332, 0.613),
    ('G0', 0.590, 4.58, 0.357, 0.655), ('G2', 0.641, 4.85, 0.384, 0.702), ('G5', 0.677, 5.01, 0.405, 0.736),
    ('G8', 0.731, 5.31, 0.440, 0.791), ('G9', 0.789, 5.59, 0.481, 0.855), ('K1', 0.845, 5.91, 0.522, 0.919),
    ('K2', 0.894, 6.15, 0.561, 0.980), ('K3', 0.958, 6.51, 0.615, 1.064), ('K3', 1.017, 6.77, 0.664, 1.143),
    ('K4', 1.094, 7.11, 0.727, 1.249), ('K5', 1.190, 7.53, 0.801, 1.399), ('K6', 1.280, 8.00, 0.864, 1.569),
    ('K7', 1.319, 8.26, 0.893, 1.661),
]
# Extinction A_X / E(B-V) for R_V = 3.1 (Landolt/Johnson-Cousins; Schlegel et al. 1998, table 6)
EXTINCTION = {'U': 5.434, 'B': 4.315, 'V': 3.315, 'R': 2.673, 'I': 1.940}
SPT_MAIN = ['O5', 'B0', 'A0', 'F0', 'G0', 'K0', 'M0']
LY_PER_PC = 3.26156


def _spt_num(spt):
    return 'OBAFGKM'.index(spt[0]) * 10 + float(spt[1:] or 0)


def _spt_name(num):
    k = int(np.clip(np.floor(num / 10 + 1e-9), 0, 6))
    sub = int(round(num - 10 * k))
    if sub >= 10:
        k, sub = min(k + 1, 6), 0
    return f"{'OBAFGKM'[k]}{sub}V"


def read_sequence(path=None):
    """The main sequence as dict of arrays (spt, num, bv, mv, vr, vi), sorted by B-V.
    path: None = mean dwarfs (built in); 'ZAMS' = zero-age main sequence (PARSEC, built in, v5.14); or a CSV
    with columns spt, bv, mv[, vr, vi] (other names: b-v, m_v, v-r, v-i)."""
    rows = MAIN_SEQUENCE
    src = 'Pecaut & Mamajek 2013 (rounded, built in)'
    if path and str(path).strip().upper() == 'ZAMS':
        rows = ZAMS_PARSEC
        src = 'ZAMS from PARSEC v1.2S isochrones, Z = 0.0152 (Bressan et al. 2012; built in)'
        path = None
    if path:
        with open(path, encoding='utf-8-sig') as f:
            lines = [l for l in f if l.strip() and not l.lstrip().startswith('#')]
        delim = max([',', ';', '\t'], key=lines[0].count)
        rd = csv.DictReader(lines, delimiter=delim)
        al = {'spt': ['spt', 'sp', 'type'], 'bv': ['bv', 'b-v', 'bmv'], 'mv': ['mv', 'm_v', 'absv'],
              'vr': ['vr', 'v-r', 'v-rc', 'vmr'], 'vi': ['vi', 'v-i', 'v-ic', 'vmi']}
        rows = []
        for r in rd:
            low = {k.strip().lower(): v for k, v in r.items() if k}
            g = {}
            for k, names in al.items():
                g[k] = next((low[n] for n in names if n in low and str(low[n]).strip() != ''), None)
            try:
                rows.append((g['spt'].strip().rstrip('V').strip(), float(g['bv']), float(g['mv']),
                             float(g['vr']) if g['vr'] else np.nan, float(g['vi']) if g['vi'] else np.nan))
            except (TypeError, ValueError, AttributeError):
                continue
        if len(rows) < 3:
            raise ValueError(f"{os.path.basename(path)}: fewer than 3 rows with spt, bv, mv")
        src = os.path.basename(path)
    rows = sorted(rows, key=lambda r: r[1])
    seq = {k: np.array([r[i] for r in rows], dtype=float if i else object)
           for i, k in enumerate(('spt', 'bv', 'mv', 'vr', 'vi'))}
    seq['num'] = np.array([_spt_num(s) for s in seq['spt']], dtype=float)
    seq['source'] = src
    return seq


def sequence_for(seq, band1, band2, mag_band):
    """(colour0, M_band, num) of the sequence for the pair and magnitude band (None if not possible)."""
    col = {('B', 'V'): seq['bv'], ('V', 'R'): seq['vr'], ('V', 'I'): seq['vi'],
           ('R', 'I'): seq['vi'] - seq['vr']}.get((band1, band2))
    absm = {'V': seq['mv'], 'B': seq['mv'] + seq['bv'], 'R': seq['mv'] - seq['vr'],
            'I': seq['mv'] - seq['vi']}.get(mag_band)
    if col is None or absm is None:
        return None
    ok = np.isfinite(col) & np.isfinite(absm)
    c, m, n = col[ok], absm[ok], seq['num'][ok]
    o = np.argsort(c)
    return c[o], m[o], n[o]


def spt_number(spt):
    """'A0' -> 20, 'F5' -> 35, 'G2.5V' -> 42.5 (O=0, B=10, A=20, F=30, G=40, K=50, M=60); None if not valid."""
    import re
    m = re.match(r'\s*([OBAFGKMobafgkm])\s*(\d+(?:\.\d+)?)?', str(spt or ''))
    if not m:
        return None
    return 10.0 * 'OBAFGKM'.index(m.group(1).upper()) + float(m.group(2) or 0)


def _location(r, clip, estimator, info=None, peak_only=False):
    """Location of the sequence in the residuals r and the stars kept (clip x robust sigma).
    'median': clipped median of all. 'mode' (v5.13): peak of the smoothed residual distribution, then
    the median in a window symmetric about it - robust against one-sided contamination (field stars
    below the sequence, binaries above it). v5.29: peak_only=True (mode) stops after info['peak'] and
    returns (None, None) - the E search needs only the peak height."""
    if estimator == 'mode' and len(r) >= 8:
        h, bw = 0.12, 0.01                                         # smoothing (mag), bin width
        lo_, hi_ = np.percentile(r, 1) - 3 * h, np.percentile(r, 99) + 3 * h
        nb = int(np.ceil((hi_ - lo_) / bw)) + 1
        if nb > 4000:                                              # absurd spread: fall back
            return _location(r, clip, 'median')
        # v5.13.1: binned histogram convolved with the Gaussian (was: one Gaussian per star and grid point,
        # 69 s for a fit of 646 stars, now well below 1 s)
        cnt = np.bincount(np.clip(np.round((r - lo_) / bw).astype(int), 0, nb - 1), minlength=nb)
        kx = np.arange(-int(4 * h / bw), int(4 * h / bw) + 1) * bw
        dens = np.convolve(cnt, np.exp(-0.5 * (kx / h) ** 2), mode='same')
        dm = lo_ + bw * int(np.argmax(dens))
        if info is not None:                                       # v5.29: was a function attribute
            info['peak'] = float(dens.max())                       # stars on the sequence (for the E search)
            if peak_only:
                return None, None
        core = np.abs(r - dm) <= 0.5
        s = max(1.4826 * np.median(np.abs(r[core] - dm)), 0.05) if core.sum() >= 3 else 0.1
        for _ in range(3):
            keep = np.abs(r - dm) <= clip * s
            if keep.sum() < 3:
                break
            dm = float(np.median(r[keep]))
            s = max(1.4826 * np.median(np.abs(r[keep] - dm)), 0.05)
        keep = np.abs(r - dm) <= clip * s
        return dm, keep
    dm = np.median(r)
    keep = np.ones(len(r), bool)
    for _ in range(3):
        s = max(1.4826 * np.median(np.abs(r[keep] - dm)), 0.05)
        keep = np.abs(r - dm) <= clip * s
        dm = np.median(r[keep])
    return dm, keep


def _fit_once(C, M, c0s, ms, kc, km, Egrid, clip=2.5, crange=None, estimator='median'):
    """Best E on the grid: true distance modulus = location of M - km E - Mseq(C - kc E) (see _location);
    score = mean absolute residual of the kept stars inside the colour range (sequence range, or crange =
    intrinsic-colour interval of the chosen spectral types), penalised for stars lost."""
    best = None
    lo, hi = c0s[0], c0s[-1]
    if crange is not None:
        lo, hi = max(lo, crange[0]), min(hi, crange[1])
    nin = [int(((C - kc * E >= lo) & (C - kc * E <= hi)).sum()) for E in Egrid]
    nref = len(C) if crange is None else max(max(nin), 1)
    for E, n_in in zip(Egrid, nin):
        if n_in < max(5, 0.6 * nref):
            continue
        C0 = C - kc * E
        ok = (C0 >= lo) & (C0 <= hi)
        r = M[ok] - km * E - np.interp(C0[ok], c0s, ms)
        info_ = {}
        # v5.29: with 'mode' only the peak height per E (the clipping loop is done once, for the best E;
        # identical result, about half the time)
        dm, keep = _location(r, clip, estimator, info_, peak_only=(estimator == 'mode'))
        if estimator == 'mode' and 'peak' in info_:
            score = -info_['peak']        # most stars lined up on the shifted sequence (field stars spread out)
        else:
            score = np.mean(np.abs(r[keep] - dm)) * (1 + 2.0 * (1 - keep.sum() / nref))
        if best is None or score < best[0]:
            best = (score, E, dm, r if dm is None else None)
    if best is not None and best[2] is None:
        best = (best[0], best[1], _location(best[3], clip, estimator)[0])
    return best if best is None else best[:3]


def fit_main_sequence(stars, mask, band1, band2, mag_band, E_fixed=None, seq=None, clip=2.5, nboot=100,
                      seed=1, spt_range=None, estimator='median'):
    """Fit the main sequence to the selected stars: reddening E(B-V) (or fixed) and the true
    distance modulus (m-M)0. Returns a result dict or raises ValueError.
    v5.13: spt_range=('A0', 'F9') fits only stars whose dereddened colour belongs to these spectral types
    (e.g. the well-defined upper sequence of a nearby cluster in a field full of background stars);
    estimator='mode' takes the peak of the residual distribution instead of the clipped median."""
    seq = seq or read_sequence()
    sq = sequence_for(seq, band1, band2, mag_band)
    if sq is None:
        raise ValueError(f"the main sequence has no {band1}-{band2} colour (B-V, V-R, V-I and R-I are supported)")
    c0s, ms, nums = sq
    mk = 'X1' if mag_band == band1 else 'X2'
    crange = None
    if spt_range and any(spt_range):
        a = spt_number(spt_range[0]) if spt_range[0] else float(nums[0])
        b = spt_number(spt_range[1]) if spt_range[1] else float(nums[-1])
        if a is None or b is None:
            raise ValueError(f"spectral type range {spt_range[0]} - {spt_range[1]} not understood (e.g. A0 - F9)")
        a, b = sorted((a, b))
        b = b + 0.999 if spt_range[1] and float(b).is_integer() and b % 10 == 9 else b
        if a > nums[-1] or b < nums[0]:
            raise ValueError("the spectral type range lies outside the main-sequence table")
        crange = (float(np.interp(a, nums, c0s)), float(np.interp(b, nums, c0s)))
    kc = EXTINCTION[band1] - EXTINCTION[band2]
    km = EXTINCTION[mag_band]
    idx = np.array([i for i, (s, k) in enumerate(zip(stars, mask)) if k and np.isfinite(s.get('C', np.nan))
                    and np.isfinite(s.get(mk, np.nan))])
    if len(idx) < 8:
        raise ValueError(f"only {len(idx)} selected stars - at least 8 are needed for the fit")
    C = np.array([stars[i]['C'] for i in idx]); M = np.array([stars[i][mk] for i in idx])
    Egrid = np.array([E_fixed]) if E_fixed is not None else np.arange(0.0, 3.0001, 0.005)
    best = _fit_once(C, M, c0s, ms, kc, km, Egrid, clip, crange, estimator)
    if best is None:
        raise ValueError("no reddening gives enough stars inside the colour range of the main sequence"
                         + (" / of the chosen spectral types" if crange else ""))
    _, E, dm0 = best
    # bootstrap
    rng = np.random.default_rng(seed)
    bE, bD = [], []
    for _ in range(nboot):
        j = rng.integers(0, len(C), len(C))
        g = Egrid if E_fixed is not None else np.arange(max(0.0, E - 0.4), E + 0.4001, 0.01)
        b = _fit_once(C[j], M[j], c0s, ms, kc, km, g, clip, crange, estimator)
        if b:
            bE.append(b[1]); bD.append(b[2])
    eE = float(np.std(bE)) if E_fixed is None and len(bE) > 5 else 0.0
    eD = float(np.std(bD)) if len(bD) > 5 else np.nan
    # final residuals, used stars
    C0 = C - kc * E
    lo, hi = (c0s[0], c0s[-1]) if crange is None else (max(c0s[0], crange[0]), min(c0s[-1], crange[1]))
    inr = (C0 >= lo) & (C0 <= hi)
    r = M - km * E - np.interp(C0, c0s, ms) - dm0
    if estimator == 'mode':
        _, kk = _location(r[inr], clip, 'mode')
        used = np.zeros(len(r), bool); used[np.where(inr)[0][kk]] = True
    else:
        s = max(1.4826 * np.median(np.abs(r[inr])), 0.05)
        used = inr & (np.abs(r) <= clip * s)
    for s_ in stars:
        for k in ('C0', 'M_abs', 'eM_abs', 'spt', 'ms_res'):
            s_.pop(k, None)
        s_['fit_used'] = False
    eMk = 'e' + mk
    for i, st in enumerate(stars):
        c0 = st.get('C', np.nan) - kc * E
        st['C0'] = c0
        st['M_abs'] = st.get(mk, np.nan) - dm0 - km * E
        st['eM_abs'] = float(np.sqrt(st.get(eMk, 0) ** 2 + (eD if np.isfinite(eD) else 0) ** 2 + (km * eE) ** 2))
        if np.isfinite(c0) and c0s[0] - 0.05 <= c0 <= c0s[-1] + 0.05:
            st['spt'] = _spt_name(float(np.interp(c0, c0s, nums)))
            st['ms_res'] = st['M_abs'] - float(np.interp(c0, c0s, ms))
        else:
            st['spt'] = ''
            st['ms_res'] = np.nan
    for i, u in zip(idx, used):
        stars[i]['fit_used'] = bool(u)
    dist = 10 ** (dm0 / 5 + 1)
    dd = [10 ** (d / 5 + 1) for d in bD]
    edist = float(np.std(dd)) if len(dd) > 5 else np.nan
    notes = []
    if E_fixed is None and (E <= 0.0 or E >= 2.99):
        notes.append("reddening at the edge of the search range - fit E(B-V) by hand")
    if E_fixed is None and eE > 0.08:
        notes.append(f"reddening poorly constrained (+-{eE:.2f}): the colour range of the stars is too small or "
                     f"the sequence is contaminated - set E(B-V) to a literature value")
    return {'E_BV': float(E), 'eE_BV': eE, 'E_fixed': E_fixed is not None, 'E_colour': float(kc * E),
            'colour': f"{band1}-{band2}", 'mag_band': mag_band, 'A_band': float(km * E), 'A_V': float(3.315 * E),
            'dm0': float(dm0), 'edm0': eD, 'dm_app': float(dm0 + km * E), 'dist_pc': float(dist),
            'edist_pc': edist, 'dist_ly': float(dist * LY_PER_PC),
            'edist_ly': edist * LY_PER_PC if np.isfinite(edist) else np.nan,
            'n_sel': int(len(idx)), 'n_used': int(used.sum()), 'n_out_range': int((~inr).sum()),
            'rms': float(np.std(r[used])) if used.sum() > 1 else np.nan, 'kc': kc, 'km': km,
            'seq_c0': c0s, 'seq_m': ms, 'seq_num': nums, 'seq_source': seq['source'], 'notes': notes,
            'spt_range': (_spt_name(np.interp(crange[0], c0s, nums)), _spt_name(np.interp(crange[1], c0s, nums)))
            if crange else None, 'crange': crange, 'estimator': estimator}


def parallax_distance(stars, mask, plx_zero=-0.017):
    """Median Gaia parallax (mas) of the selected members (zero point -0.017 mas for DR3: Lindegren et al. 2021,
    A&A 649, A4; -0.029 mas for DR2: Lindegren et al. 2018, A&A 616, A2 - passed by the caller)
    -> (plx, error, n, distance pc) or None."""
    p = np.array([s.get('plx', np.nan) for s, k in zip(stars, mask) if k and s.get('member')], float)
    p = p[np.isfinite(p)]
    if len(p) < 3:
        return None
    pc = np.median(p) - plx_zero
    e = 1.2533 * np.std(p) / np.sqrt(len(p))
    return float(pc), float(e), int(len(p)), float(1000.0 / pc) if pc > 0 else np.nan


def fit_lines(fit, stars, mask, plx=None, cluster=''):
    """Text summary of the fit."""
    if fit.get('kind') == 'gc':                           # v5.19: globular-cluster fit
        from python import globular_fit as gf
        return gf.gc_lines(fit, cluster)
    b = fit['mag_band']
    rng_ = fit.get('spt_range')
    L = [f"Main-sequence fit{(' - ' + cluster) if cluster else ''}: {fit['n_used']} of {fit['n_sel']} selected "
         f"stars used ({fit['n_out_range']} outside the colour range "
         + (f"of spectral types {rng_[0]}-{rng_[1]}" if rng_ else "of the sequence")
         + f", others clipped as evolved/binary/non-members); rms about the sequence {fit['rms']:.3f} mag; "
         + ("location = peak of the residual distribution (robust against field stars below the sequence)."
            if fit.get('estimator') == 'mode' else "location = clipped median."),
         f"Reddening E(B-V) = {fit['E_BV']:.3f}" + (" (fixed)" if fit['E_fixed'] else f" +- {fit['eE_BV']:.3f}")
         + ("" if fit['colour'] == 'B-V' else f",  E({fit['colour']}) = {fit['E_colour']:.3f}")
         + f",  extinction A_V = {fit['A_V']:.2f}" + ("" if b == 'V' else f", A_{b} = {fit['A_band']:.2f}")
         + " mag (A/E(B-V) for R_V = 3.1: Schlegel et al. 1998, ApJ 500, 525, table 6)",
         f"Distance modulus: apparent (m-M)_{b} = {fit['dm_app']:.2f}, true (m-M)0 = {fit['dm0']:.2f} "
         f"+- {fit['edm0']:.2f}",
         f"DISTANCE = {fit['dist_pc']:,.0f} +- {fit['edist_pc']:,.0f} pc  =  {fit['dist_ly']:,.0f} +- "
         f"{fit['edist_ly']:,.0f} light years  (statistical error, bootstrap)"]
    sel = [s for s, k in zip(stars, mask) if k and s.get('fit_used')]
    if sel:
        br = min(sel, key=lambda s: s['M_abs'])
        L.append(f"Brightest main-sequence star used: M_{b} = {br['M_abs']:.2f}, ~{br['spt']} "
                 f"(turn-off region; bluer/brighter members are evolved or blue stragglers)")
        L.append(f"Absolute magnitudes of the selected stars: M_{b} {min(s['M_abs'] for s in sel):.1f} ... "
                 f"{max(s['M_abs'] for s in sel):.1f}")
    if plx:
        L.append(f"Gaia check: median parallax of {plx[2]} selected members {plx[0]:.3f} +- {plx[1]:.3f} mas "
                 f"(Gaia zero point of the member list added: DR3 +0.017, DR2 +0.029 mas) -> {plx[3]:,.0f} pc = {plx[3] * LY_PER_PC:,.0f} ly; "
                 f"photometric/Gaia = {fit['dist_pc'] / plx[3]:.2f}")
    L.append(f"Systematics: main sequence {fit['seq_source']} (+-0.1-0.2 mag), reddening law R_V = 3.1; "
             "unresolved binaries and evolved stars make a sequence brighter -> distance too short if not clipped. "
             + ("ZAMS: valid for unevolved stars only - stars that have begun to evolve (B/A stars in clusters "
                "older than ~30-100 Myr) are brighter and give a too SHORT distance; fit a spectral-type range "
                "well below the turn-off (e.g. Pleiades A0-F9: 135 pc = Gaia)."
                if 'ZAMS' in fit['seq_source'] else
                "Young clusters (< ~300 Myr) lie near the ZAMS, 0.3-0.6 mag below the mean field-dwarf sequence "
                "for B-F stars, so their distance comes out too LONG (Pleiades: ~+15 %) - use the ZAMS option."))
    for n in fit['notes']:
        L.append("Note: " + n)
    if fit.get('iso'):                  # v5.16: the age right after the distance
        L[4:4] = age_lines(fit['iso'], fit)
    return L


def write_fit_csv(path, stars, mask, fit, meta, cluster=''):
    """The included (selected) stars with measured and derived quantities."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    b1, b2, mb = meta['band1'], meta['band2'], fit['mag_band']
    sel = [s for s, k in zip(stars, mask) if k]
    with open(path, 'w', newline='', encoding='utf-8') as f:
        f.write(f"# Calibra cluster CMD - {'globular-cluster' if fit.get('kind') == 'gc' else 'main-sequence'} fit"
                f"{(' - ' + cluster) if cluster else ''}\n")
        for l in fit_lines(fit, stars, mask, meta.get('plx'), cluster):
            f.write("# " + l.replace('\n', ' ') + "\n")
        f.write(f"# catalogue: {meta.get('catalogue')}, zero points {b1} {meta.get('Z1', np.nan):.3f} "
                f"{b2} {meta.get('Z2', np.nan):.3f}, T{b1.lower()} {meta.get('T1', 0):+.4f} "
                f"T{b2.lower()} {meta.get('T2', 0):+.4f}\n")
        gc = fit.get('kind') == 'gc'
        if gc:
            f.write(f"# M_abs = {mb} - (m-M)0 - A_{mb}; colour0 = ({b1}-{b2}) - E({b1}-{b2}); used_in_fit = red "
                    f"giant used for the metallicity/reddening; hb_star = horizontal-branch star (HB level)\n")
        else:
            f.write(f"# M_abs = {mb} - (m-M)0 - A_{mb}; colour0 = ({b1}-{b2}) - E({b1}-{b2}); spectral class from "
                    f"colour0 assuming luminosity class V; ms_residual = M_abs - M(main sequence at colour0) "
                    f"(negative = brighter: evolved, binary or non-member)\n")
        w = csv.writer(f)
        w.writerow(['ra_deg', 'dec_deg', 'ra_hms', 'dec_dms', 'r_arcmin', b1, f"e_{b1}", b2, f"e_{b2}",
                    f"{b1}-{b2}", f"e_{b1}-{b2}", f"({b1}-{b2})0", f"M_{mb}", f"e_M_{mb}", 'spectral_class',
                    'ms_residual', 'used_in_fit', 'member', 'member_prob', 'gaia_plx_mas', 'saturated', 'close_pair']
                   + (['hb_star'] if gc else []))
        if not sel:
            return 0
        cs = SkyCoord([s['ra'] for s in sel] * u.deg, [s['dec'] for s in sel] * u.deg)
        for s, c in zip(sel, cs):
            def F(v, nd=3):
                return f"{v:.{nd}f}" if v is not None and np.isfinite(v) else ''
            w.writerow([f"{s['ra']:.6f}", f"{s['dec']:.6f}",
                        c.ra.to_string(unit=u.hourangle, sep=':', precision=2, pad=True),
                        c.dec.to_string(unit=u.deg, sep=':', precision=1, alwayssign=True, pad=True),
                        F(s['r']), F(s.get('X1')), F(s.get('eX1')), F(s.get('X2')), F(s.get('eX2')), F(s.get('C')),
                        F(s.get('eC')), F(s.get('C0')), F(s.get('M_abs')), F(s.get('eM_abs')), s.get('spt', ''),
                        F(s.get('ms_res')), int(bool(s.get('fit_used'))), int(bool(s.get('member'))),
                        F(s.get('prob', np.nan), 3), F(s.get('plx', np.nan), 4), int(bool(s.get('sat'))),
                        int(bool(s.get('blend')))] + ([int(bool(s.get('hb')))] if gc else []))
    return len(sel)


def plot_fit(ax, stars, mask, fit, meta):
    """Lower panel: CMD with the fitted main sequence (dashed), absolute-magnitude scale (right) and
    spectral classes (top)."""
    b1, b2 = meta['band1'], meta['band2']
    mb = fit['mag_band']
    mk = 'X1' if mb == b1 else 'X2'
    mask = np.asarray(mask, bool)
    C = np.array([s.get('C', np.nan) for s in stars]); M = np.array([s.get(mk, np.nan) for s in stars])
    used = np.array([bool(s.get('fit_used')) for s in stars]) & mask
    other = mask & ~used
    ax.scatter(C[other], M[other], s=12, facecolors='none', edgecolors='#8a96a3', lw=0.7,
               label=f"selected, not used ({int(other.sum())})", zorder=2)
    ax.scatter(C[used], M[used], s=13, c='#d1495b', lw=0, label=f"used in the fit ({int(used.sum())})", zorder=3)
    cs = np.linspace(fit['seq_c0'][0], fit['seq_c0'][-1], 300)
    mline = np.interp(cs, fit['seq_c0'], fit['seq_m'])
    ax.plot(cs + fit['E_colour'], mline + fit['dm_app'], ls='--', color='#1f3b63', lw=1.4,
            label=f"main sequence: E(B-V) {fit['E_BV']:.2f}, (m-M)0 {fit['dm0']:.2f}", zorder=4)
    iso = fit.get('iso')
    if iso and iso.get('isos'):         # v5.16: isochrone of the fitted (or chosen) age, +-0.1 dex dotted
        b1_, b2_ = fit['colour'].split('-')
        for dla, st_, lw_, a_ in ((-0.1, ':', 1.0, 0.7), (0.1, ':', 1.0, 0.7), (0.0, '-', 1.6, 1.0)):
            cv = isochrone_curve(iso['isos'], iso['curve_logage'] + dla, b1_, b2_, mb)
            if cv is None:
                continue
            c_, m_, _, _, la_ = cv
            lab_ = (f"isochrone {_age_text(iso['age_myr'])}" + (" (fit)" if not iso['fixed'] else "")
                    + " (dotted: +-0.1 dex)")
            ax.plot(c_ + fit['E_colour'], m_ + fit['dm_app'], ls=st_, lw=lw_, alpha=a_,
                    color='#24a35a' if dla == 0 else '#7fb98f', zorder=5,
                    label=lab_ if dla == 0 else None)
        to = iso.get('turnoff')
        if to:
            ax.plot(to['colour0'] + fit['E_colour'], to['m_app'], marker='D', ms=7, mfc='none', mec='#24a35a',
                    mew=1.5, ls='none', zorder=6, label=f"turn-off M_{mb} {to['M']:+.2f}")
    ax.invert_yaxis()
    sel_ok = mask & np.isfinite(C) & np.isfinite(M)
    if sel_ok.any():
        x0, x1 = np.nanmin(C[sel_ok]), np.nanmax(C[sel_ok])
        y0, y1 = np.nanmin(M[sel_ok]), np.nanmax(M[sel_ok])
        ax.set_xlim(x0 - 0.15, x1 + 0.15)
        ax.set_ylim(y1 + 0.4, y0 - 0.6)
    ax.set_xlabel(f"{b1} - {b2}")
    ax.set_ylabel(mb)
    ax.grid(alpha=0.25)
    ax.legend(loc='lower left', fontsize=8, framealpha=0.9)
    dm = fit['dm_app']
    sy = ax.secondary_yaxis('right', functions=(lambda m: m - dm, lambda a: a + dm))
    sy.set_ylabel(f"M_{mb} (absolute, corrected for A_{mb} = {fit['A_band']:.2f})")
    pos, lab = [], []
    lo, hi = ax.get_xlim()
    for spt in SPT_MAIN:
        n = _spt_num(spt)
        if fit['seq_num'][0] <= n <= fit['seq_num'][-1]:
            c = float(np.interp(n, fit['seq_num'], fit['seq_c0'])) + fit['E_colour']
            if lo <= c <= hi:
                pos.append(c); lab.append(spt)
    sx = ax.secondary_xaxis('top')
    sx.set_xticks(pos)
    sx.set_xticklabels(lab)
    sx.set_xlabel("spectral class (main sequence, dereddened colour)", fontsize=9)
    ax.set_title(f"Main-sequence fit: distance {fit['dist_ly']:,.0f} +- {fit['edist_ly']:,.0f} ly "
                 f"({fit['dist_pc']:,.0f} pc)", fontsize=10, pad=28)


# ------------------------------------------------------------------- 8. isochrones and age (v5.16)
ISO_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'parsec_isochrones_z0152.csv')
ISO_SOURCE = 'PARSEC v1.2S, Z = 0.0152 (solar; Bressan et al. 2012; built in)'
ISO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'isochrones')     # v5.18: metal-poor
_ISO_CACHE = {}


def builtin_metallicities():
    """v5.18: [M/H] of the built-in PARSEC sets, 0.0 (solar, 1 Myr - 11 Gyr) first, then the metal-poor sets
    (-0.4 ... -2.2 in steps of 0.2, 1 - 12.6 Gyr) found in data/isochrones."""
    import glob as _glob
    out = []
    for f in _glob.glob(os.path.join(ISO_DIR, 'parsec_isochrones_mh*.csv')):
        try:
            out.append(round(float(os.path.basename(f)[len('parsec_isochrones_mh'):-4]), 1))
        except ValueError:
            continue
    return [0.0] + sorted(out, reverse=True)


def builtin_isochrone_path(mh):
    """v5.18: file of the built-in set with [M/H] = mh (nearest grid value within 0.1 dex)."""
    mh = float(mh)
    if abs(mh) < 0.05:
        return ISO_FILE
    grid = [m for m in builtin_metallicities() if m != 0.0]
    if not grid:
        raise ValueError("no built-in metal-poor isochrones (folder python/data/isochrones missing)")
    best = min(grid, key=lambda m: abs(m - mh))
    if abs(best - mh) > 0.1 + 1e-9:
        raise ValueError(f"[M/H] {mh:+.2f}: built-in isochrones exist for {grid[-1]:+.1f} ... {grid[0]:+.1f} and 0.0")
    return os.path.join(ISO_DIR, f"parsec_isochrones_mh{best:+.1f}.csv")


def parse_mh(text):
    """v5.18: [M/H] from the GUI choice ('0.0 (solar)', '-1.4', '−1.4', '-1,4'); None if empty."""
    t = str(text or '').split('(')[0].strip().replace('\u2212', '-').replace(',', '.')
    return float(t) if t else None


def read_isochrones(path=None, mh=None):
    """Isochrones as {'ages': sorted logAge array, 'iso': {logAge: {'mini','label','U','B','V','R','I'}},
    'source': text}. path None = built-in PARSEC table (solar metallicity). Another file: a CMD 3.x output of
    the PARSEC web interface (stev.oapd.inaf.it/cmd, 'isochrone tables', UBVRI) or a CSV with columns logAge,
    Mini, label, Umag, Bmag, Vmag, Rmag, Imag (bands not needed may be missing); one metallicity per file.
    Pre-main-sequence (label 0) and thermally pulsing AGB / post-AGB (label >= 8) points are left out.
    v5.18: path None and mh = [M/H] of a built-in set (builtin_metallicities: 0.0 solar, -0.4 ... -2.2;
    scaled-solar - for alpha-enhanced globular clusters [M/H] ~ [Fe/H] + 0.2)."""
    builtin_mh = None
    if path is None and mh is not None and abs(float(mh)) >= 0.05:
        path = builtin_isochrone_path(mh)
        builtin_mh = round(float(mh), 1)
    p = path or ISO_FILE
    try:
        key = (os.path.abspath(p), os.path.getmtime(p))
    except OSError:
        raise ValueError(f"isochrone file not found: {p}")
    if key in _ISO_CACHE:
        return _ISO_CACHE[key]
    cols, rows = None, []
    with open(p, encoding='utf-8-sig', errors='replace') as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            body = s.lstrip('#').strip()
            low = body.lower()
            if cols is None and 'logage' in low.replace(' ', '') and ('vmag' in low or ',v,' in ',' + low.replace(' ', '') + ','):
                cols = [c.strip() for c in (body.split(',') if ',' in body else body.split())]
                continue
            if s.startswith('#') or cols is None:
                continue
            parts = s.split(',') if ',' in s else s.split()
            if len(parts) < len(cols):
                continue
            try:
                rows.append([float(x) for x in parts[:len(cols)]])
            except ValueError:
                continue
    if cols is None or not rows:
        raise ValueError(f"{os.path.basename(p)}: no isochrone table (header with logAge and Vmag) found")
    a = np.array(rows)
    lc = [c.lower() for c in cols]

    def col(*names):
        for n in names:
            if n.lower() in lc:
                return a[:, lc.index(n.lower())]
        return None
    la, mini, lab = col('logAge', 'log(age)', 'logt'), col('Mini', 'M_ini', 'mass'), col('label', 'stage')
    if la is None:
        raise ValueError(f"{os.path.basename(p)}: column logAge missing")
    z = col('Zini', 'Z')
    if z is not None and len(np.unique(np.round(z, 5))) > 1:
        raise ValueError(f"{os.path.basename(p)}: several metallicities in one file - one metallicity per file")
    bands = {b: col(b + 'mag', b) for b in 'UBVRI'}
    if bands['V'] is None:
        raise ValueError(f"{os.path.basename(p)}: column Vmag missing")
    ok = np.ones(len(a), bool) if lab is None else (lab >= 1) & (lab <= 7)
    iso = {}
    for age in np.unique(np.round(la[ok], 3)):
        k = ok & (np.round(la, 3) == age)
        if k.sum() < 5:
            continue
        d = {'mini': mini[k] if mini is not None else np.full(k.sum(), np.nan),
             'label': lab[k] if lab is not None else np.ones(k.sum())}
        for b, v in bands.items():
            if v is not None:
                d[b] = v[k]
        iso[float(age)] = d
    if not iso:
        raise ValueError(f"{os.path.basename(p)}: no isochrone with at least 5 points")
    src = ISO_SOURCE if path is None else os.path.basename(p)
    if builtin_mh is not None:
        src = f"PARSEC v1.2S, [M/H] {builtin_mh:+.1f} (scaled-solar; Bressan et al. 2012; built in)"
    elif z is not None and path is not None:
        src += f" (Z = {float(z[0]):.4f})"
    out = {'ages': np.array(sorted(iso)), 'iso': iso, 'source': src}
    _ISO_CACHE[key] = out
    return out


def isochrone_curve(isos, logage, band1, band2, mag_band):
    """(colour0, M_mag, label, mass, logage) of the isochrone nearest to logage - logage is the grid
    age actually used; None if a band is missing."""
    ages = isos['ages']
    la = float(ages[np.argmin(np.abs(ages - logage))])
    d = isos['iso'][la]
    if any(b not in d for b in (band1, band2, mag_band)):
        return None
    return d[band1] - d[band2], d[mag_band], d['label'], d['mini'], la


def isochrone_turnoff(isos, logage, band1, band2, mag_band):
    """Turn-off of an isochrone: the bluest main-sequence point (tip of the hook); for very young
    isochrones (< 50 Myr, no hook) the brightest main-sequence point. dict colour0, M, mass or None."""
    cv = isochrone_curve(isos, logage, band1, band2, mag_band)
    if cv is None:
        return None
    c, m, lab, mass, la = cv
    j = np.where(lab == 1)[0]
    if not len(j):
        return None
    k = j[np.argmin(m[j])] if la < 7.7 else j[np.argmin(c[j])]
    return {'colour0': float(c[k]), 'M': float(m[k]), 'mass': float(mass[k]), 'logage': la}


def _dense(c, m, step=0.01):
    """Isochrone resampled along the curve (colour scaled x4, see fit_age) to ~step mag."""
    x, y = c * 4.0, m
    seg = np.hypot(np.diff(x), np.diff(y))
    n = np.maximum(1, np.ceil(seg / step).astype(int))
    xs, ys = [x[:1]], [y[:1]]
    for i in range(len(seg)):
        t = np.arange(1, n[i] + 1) / n[i]
        xs.append(x[i] + (x[i + 1] - x[i]) * t)
        ys.append(y[i] + (y[i + 1] - y[i]) * t)
    return np.concatenate(xs), np.concatenate(ys)


def fit_age(stars, mask, fit, isos=None, age_fixed=None, age_range=None, nboot=50, seed=2, sig_mag=0.15,
            alt_fits=None):
    """Age from the isochrones (v5.16) with the reddening and distance of the main-sequence fit.
    Every selected star (members only is best) is compared with each isochrone, shifted by E(B-V) and
    (m-M)0: distance in the CMD with the colour weighted 4x (0.04 mag colour ~ 0.15 mag magnitude), in units
    of sig_mag, capped at 3 (outliers - field stars, blue stragglers - count only a fixed amount). The age
    with the least sum is the best; refined by a parabola in log(age). Bootstrap over the stars -> error.
    alt_fits: further main-sequence fits (e.g. E(B-V) +- error) -> ages for them (reddening sensitivity).
    age_fixed (Myr): no fit, only this isochrone (turn-off reported). Returns a dict."""
    from scipy.spatial import cKDTree
    isos = isos or read_isochrones()
    b1, b2 = fit['colour'].split('-')
    mb = fit['mag_band']
    mk = 'X1' if mb == b1 else 'X2'
    if isochrone_curve(isos, float(isos['ages'][0]), b1, b2, mb) is None:
        raise ValueError(f"the isochrones have no {b1}, {b2} or {mb} magnitudes")
    res = {'source': isos['source'], 'colour': fit['colour'], 'mag_band': mb, 'fixed': age_fixed is not None,
           'isos': isos}
    if age_fixed is not None:
        la = float(np.log10(float(age_fixed) * 1e6))
        if not isos['ages'][0] - 0.03 <= la <= isos['ages'][-1] + 0.03:
            raise ValueError(f"age {age_fixed} Myr outside the isochrone table "
                             f"({10 ** isos['ages'][0] / 1e6:.0f} Myr - {10 ** isos['ages'][-1] / 1e9:.1f} Gyr)")
        la = float(isos['ages'][np.argmin(np.abs(isos['ages'] - la))])
        res.update(logage=la, e_logage=np.nan, n=0)
    else:
        mask = np.asarray(mask, bool)
        idx = [i for i, (s, k) in enumerate(zip(stars, mask)) if k and np.isfinite(s.get('C', np.nan))
               and np.isfinite(s.get(mk, np.nan))]
        if len(idx) < 8:
            raise ValueError(f"only {len(idx)} selected stars - at least 8 are needed for the age fit")
        C = np.array([stars[i]['C'] for i in idx]); M = np.array([stars[i][mk] for i in idx])
        ages = isos['ages']
        if age_range:
            lo, hi = (np.log10(max(float(x), 0.1) * 1e6) for x in age_range)
            ages = ages[(ages >= lo - 1e-6) & (ages <= hi + 1e-6)]
            if len(ages) < 3:
                raise ValueError("fewer than 3 isochrones in the age range")
        trees = []
        for la in ages:
            c, m = isochrone_curve(isos, la, b1, b2, mb)[:2]
            ok = np.isfinite(c) & np.isfinite(m)
            trees.append(cKDTree(np.c_[_dense(c[ok], m[ok])]))

        def qterms(fitd):
            """Capped squared distances of every star to every isochrone (one tree query each)."""
            P = np.c_[(C - fitd['E_colour']) * 4.0, M - fitd['dm_app']]
            return [np.minimum(t.query(P)[0] / sig_mag, 3.0) ** 2 for t in trees]

        def costs(fitd):
            return np.array([float(np.sum(q)) for q in qterms(fitd)])

        def best(cs, ag=None):
            ag = ages if ag is None else ag
            j = int(np.argmin(cs))
            if 0 < j < len(cs) - 1:
                y0, y1, y2 = cs[j - 1], cs[j], cs[j + 1]
                den = y0 - 2 * y1 + y2
                if den > 0:
                    dx = 0.5 * (y0 - y2) / den
                    return float(ag[j] + np.clip(dx, -0.5, 0.5) * (ag[j + 1] - ag[j - 1]) / 2)
            return float(ag[j])
        # v5.29: the distances are queried once - the bootstrap only re-weights the stars (before, every
        # bootstrap sample queried the trees again; identical result, ~4x faster)
        q_fit = qterms(fit)
        cs = np.array([float(np.sum(q)) for q in q_fit])
        la = best(cs)
        rng = np.random.default_rng(seed)
        bl = []
        j0 = int(np.argmin(cs))                         # bootstrap only near the minimum (speed)
        sub = list(range(max(0, j0 - 6), min(len(ages), j0 + 7)))
        for _ in range(nboot):
            w = np.bincount(rng.integers(0, len(C), len(C)), minlength=len(C)).astype(float)
            bl.append(best(np.array([float(np.sum(q_fit[i] * w)) for i in sub]), ages[sub]))
        res.update(logage=la, e_logage=float(np.std(bl)) if len(bl) > 5 else np.nan, n=len(C),
                   ages=ages, cost=cs, edge=bool(np.argmin(cs) in (0, len(cs) - 1)))
        res['alt'] = []
        for f2 in alt_fits or []:
            try:
                res['alt'].append((f2['E_BV'], f2['dm0'], best(costs(f2))))
            except Exception:
                pass
    res['age_myr'] = 10 ** res['logage'] / 1e6
    res['curve_logage'] = float(isos['ages'][np.argmin(np.abs(isos['ages'] - res['logage']))])
    to = isochrone_turnoff(isos, res['curve_logage'], b1, b2, mb)
    res['turnoff'] = to
    if to:
        # spectral class at the turn-off from the main-sequence table of the fit
        if fit['seq_c0'][0] - 0.05 <= to['colour0'] <= fit['seq_c0'][-1] + 0.05:
            to['spt'] = _spt_name(float(np.interp(to['colour0'], fit['seq_c0'], fit['seq_num'])))
        to['m_app'] = to['M'] + fit['dm_app']
    return res


def _age_text(myr):
    return f"{myr:,.0f} Myr" if myr < 1000 else f"{myr / 1000:.2f} Gyr"


def age_lines(iso, fit):
    """Text lines for the isochrone age."""
    b1, b2 = fit['colour'].split('-')
    mb = fit['mag_band']
    L = []
    if iso['fixed']:
        L.append(f"Isochrone ({iso['source']}): age {_age_text(iso['age_myr'])} (set by hand, log t = "
                 f"{iso['logage']:.2f}), shifted by E(B-V) {fit['E_BV']:.3f} and (m-M)0 {fit['dm0']:.2f}.")
    else:
        lo, hi = 10 ** (iso['logage'] - iso['e_logage']) / 1e6, 10 ** (iso['logage'] + iso['e_logage']) / 1e6
        L.append(f"AGE (isochrone fit, {iso['n']} stars, {iso['source']}): {_age_text(iso['age_myr'])}  "
                 f"(log t = {iso['logage']:.2f} +- {iso['e_logage']:.2f}: {_age_text(lo)} - {_age_text(hi)}, "
                 f"statistical, bootstrap)")
        if iso.get('alt'):
            L.append("   with the reddening varied: " + "; ".join(
                f"E(B-V) {e:.3f}, (m-M)0 {d:.2f} -> {_age_text(10 ** a / 1e6)}" for e, d, a in iso['alt'])
                + "  (reddening and age are coupled: more reddening -> younger)")
        if iso.get('edge'):
            L.append("Note: best age at the edge of the isochrone range - check the selection "
                     "(members only, turn-off and giants included?)")
    to = iso.get('turnoff')
    if to:
        L.append(f"Turn-off of this isochrone: M_{mb} = {to['M']:+.2f} ({mb} = {to['m_app']:.2f} observed), "
                 f"({b1}-{b2})0 = {to['colour0']:+.2f}" + (f" ~{to['spt']}" if to.get('spt') else "")
                 + (f", mass {to['mass']:.2f} Msun" if np.isfinite(to.get('mass', np.nan)) else "") + ".")
    L.append("Systematics: metallicity (choose PARSEC [M/H] to match the cluster; built-in grids are scaled-solar, "
             "for alpha-enhanced clusters use [M/H] ~ [Fe/H] + 0.2; globular clusters: fit type 'globular "
             "cluster'), binaries, rotation and convective overshoot (+-0.1 dex).")
    return L
