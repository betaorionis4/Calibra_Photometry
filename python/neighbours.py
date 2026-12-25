"""
Light curves: light of neighbouring stars in the aperture (v5.21).

Two methods, applied in the same way to the target, the comparison and the check stars of a frame
(so all of them stay on the same system):

'catalogue'  Aperture photometry as usual, then the light of catalogue stars near each star is
             subtracted: flux of the neighbour (catalogue magnitude in the band, frame zero point
             from the comparison stars) x the part of its light that falls into the aperture
             (Moffat profile - Moffat 1969, A&A 3, 455 - beta = 3, with the measured FWHM, at the neighbour's distance).
             Neighbours more than 5 mag fainter than the star are ignored. 20 % of the subtracted
             light is added to the error (profile shape, catalogue magnitude).
'psf'        PSF photometry as in the Cluster CMD tab: an empirical PSF from isolated bright stars
             of the frame; in a cutout around each star all stars (detected ones, plus catalogue
             neighbours at their catalogue positions) are fitted together; the flux is the light in
             the same aperture on the image with all other stars subtracted (DAOPHOT-like). Target
             and check star sit at the position predicted from the comparison stars (fixed), so the
             fit cannot move onto a neighbour.

Field stars: list of dicts {'ra', 'dec', 'mag'} (catalogue magnitudes in the light-curve band).
"""
import functools
import numpy as np

BETA = 3.0
FAINT_LIMIT = 5.0        # neighbours more than this many mag fainter than the star are ignored
SUB_ERR = 0.20           # fraction of the subtracted light added to the error
MODES = ('none', 'catalogue', 'psf')


@functools.lru_cache(maxsize=4096)
def _enclosed(d10, r10, f10):
    d, r, fwhm = d10 / 10.0, r10 / 10.0, f10 / 10.0
    alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / BETA) - 1.0))
    step = max(min(r, fwhm) / 25.0, 0.02)
    g = np.arange(-r + step / 2, r, step)
    X, Y = np.meshgrid(g, g)
    inside = X ** 2 + Y ** 2 <= r * r
    rr2 = (X[inside] - d) ** 2 + Y[inside] ** 2
    prof = (BETA - 1.0) / (np.pi * alpha ** 2) * (1.0 + rr2 / alpha ** 2) ** (-BETA)
    return float(np.sum(prof) * step * step)


def enclosed_fraction(d, r_ap, fwhm):
    """Part of the light of a star at distance d [px] that falls into a circular aperture of radius r_ap
    (Moffat profile with the given FWHM, beta = 3)."""
    if not (np.isfinite(d) and r_ap > 0 and fwhm > 0):
        return 0.0
    return min(_enclosed(int(round(d * 10)), int(round(r_ap * 10)), int(round(fwhm * 10))), 1.0)


def field_pixels(field, wcs, offset=(0.0, 0.0)):
    """Pixel positions (x, y) and magnitudes of the field stars in a frame (WCS + mean offset of the
    comparison stars)."""
    if not field:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    ra = np.array([f['ra'] for f in field], float)
    dec = np.array([f['dec'] for f in field], float)
    mag = np.array([f['mag'] for f in field], float)
    x, y = wcs.world_to_pixel_values(ra, dec)
    return np.asarray(x, float) + offset[0], np.asarray(y, float) + offset[1], mag


def frame_zero_point(refs):
    """Median of mag_std + 2.5 log10(flux) over the comparison stars (instrumental -> catalogue scale)."""
    z = [r['mag_std'] + 2.5 * np.log10(r['flux']) for r in refs
         if r.get('mag_std') is not None and np.isfinite(r.get('mag_std', np.nan))
         and r.get('flux') is not None and np.isfinite(r['flux']) and r['flux'] > 0]
    return float(np.median(z)) if z else np.nan


UNRESOLVED = 1.0          # catalogue stars closer than this x FWHM belong to the star itself (its own entry,
                          # shifted by WCS distortion or a wrong chart position, or a pair that the seeing merges and
                          # that the chart value includes)
CLOSE_FIXED = 2.0         # PSF: catalogue neighbours closer than this x FWHM keep their catalogue flux


def _neighbours_of(x, y, fx, fy, fm, r_ap, fwhm, m_star):
    d = np.hypot(fx - x, fy - y)
    self_r = max(UNRESOLVED * fwhm, 1.5)
    sel = (d > self_r) & (d < r_ap + 4.0 * fwhm) & np.isfinite(fm)
    if np.isfinite(m_star):
        sel &= fm < m_star + FAINT_LIMIT
    return d[sel], fm[sel], np.where(sel)[0]


def subtract_catalogue(stars, field_xy, r_ap, fwhm, zp):
    """Catalogue method. stars: list of dicts with 'x', 'y', 'flux', 'err' (aperture). Returns a list of
    dicts {'flux', 'err', 'sub', 'n_nb'} (None where nothing could be done)."""
    fx, fy, fm = field_xy
    out = []
    for s in stars:
        if s is None or not np.isfinite(zp) or not np.isfinite(s.get('flux', np.nan)):
            out.append(None)
            continue
        m_star = zp - 2.5 * np.log10(s['flux']) if s['flux'] > 0 else np.nan
        d, m, _ = _neighbours_of(s['x'], s['y'], fx, fy, fm, r_ap, fwhm, m_star)
        # v5.23: 10**(-0.4 (m - zp)) is the neighbour's APERTURE flux (zp comes from aperture fluxes),
        # enclosed_fraction is a fraction of the TOTAL light - so divide by the aperture fraction of a
        # centred star first (as the PSF method does); before, 9-24 % too little light was removed
        f_ap0 = enclosed_fraction(0.0, r_ap, fwhm)
        sub = float(sum(10 ** (-0.4 * (mi - zp)) / f_ap0 * enclosed_fraction(di, r_ap, fwhm) for di, mi in zip(d, m))) if f_ap0 > 0 else 0.0
        out.append({'flux': s['flux'] - sub, 'err': float(np.hypot(s['err'], SUB_ERR * sub)),
                    'sub': sub, 'n_nb': int(len(d))})
    return out


# ------------------------------------------------------------------ PSF method
_EPSF_CACHE = {}
# v5.29: 'fast' - ePSF from the central 2048 x 2048 px with at most 25 stars and oversampling 2 (instead of
# the whole frame, up to 60 stars, oversampling 4): several times faster per frame, the fluxes change
# slightly (option in Light Curves, off by default)
OPTIONS = {'fast': False}


def set_fast_psf(on):
    OPTIONS['fast'] = bool(on)


def _clip_stats(a):
    a = a[np.isfinite(a)]
    med = np.median(a)
    for _ in range(3):
        s = 1.4826 * np.median(np.abs(a - med))
        a = a[np.abs(a - med) < 3 * s] if s > 0 else a
        med = np.median(a)
    return float(med), float(1.4826 * np.median(np.abs(a - med)))


def frame_epsf(data, fwhm, saturation, key=None, log=print, fast=None):
    """Empirical PSF of a frame from its isolated bright stars (cached per key).
    fast (v5.29; None = OPTIONS['fast']): at most 25 stars and oversampling 2."""
    fast = OPTIONS['fast'] if fast is None else bool(fast)
    if key is not None:
        key = (key, fast)
    if key is not None and key in _EPSF_CACHE:
        return _EPSF_CACHE[key]
    from python import psf_phot
    from python.cluster_cmd import find_stars
    if fast:                        # v5.29: central 2048 x 2048 px only (star finding and background map
        ny0, nx0 = data.shape       # of a 26 Mpx frame took 10 s); one PSF is used for the frame anyway
        ya, xa = max(0, ny0 // 2 - 1024), max(0, nx0 // 2 - 1024)
        data = data[ya:ya + 2048, xa:xa + 2048]
    med, sd = _clip_stats(data[::4, ::4].ravel())
    src = find_stars(data - med, fwhm, 10.0 * sd)
    if src is None or len(src) < 5:
        raise ValueError("too few stars for a PSF")
    xs, ys = np.asarray(src['x_centroid'], float), np.asarray(src['y_centroid'], float)
    peaks = np.asarray(src['peak'], float) + med
    bkg, rms, _ = psf_phot.background_map(data, xs, ys, fwhm)
    ny, nx = data.shape
    iy, ix = np.clip(np.round(ys).astype(int), 0, ny - 1), np.clip(np.round(xs).astype(int), 0, nx - 1)
    sel = psf_phot.select_psf_stars(xs, ys, peaks, bkg[iy, ix], fwhm, saturation, data.shape, rms_at=rms[iy, ix],
                                    n_max=25 if fast else 60)
    epsf, n, ov, _ = psf_phot.build_epsf(data - bkg, xs[sel], ys[sel], fwhm,
                                         oversampling=2 if fast and len(sel) >= 12 else None)
    if key is not None:
        if len(_EPSF_CACHE) > 200:
            _EPSF_CACHE.clear()
        _EPSF_CACHE[key] = (epsf, n)
    return epsf, n


def saturation_level(data, header=None, stack_mode='average', flat_tops=None):
    """Pixel level from which PSF stars and fit pixels count as saturated: SATURATE / DATAMAX of the
    header, else the saturation limit of the Pre-processing settings (x N for a summed stack).
    v5.29 (C-R4): before, without header keys 0.95 x the frame's highest pixel was used, so the core of
    the brightest star was always masked in the PSF fit even when it was not saturated."""
    for k in ('SATURATE', 'DATAMAX'):
        try:
            v = float(header.get(k)) if header is not None and header.get(k) is not None else None
        except (TypeError, ValueError):
            v = None
        if v and v > 0:
            return v
    # v5.34: a measured linearity limit of the instrument setup is used as it is (the 0.95 margin of the
    # unmeasured case is taken off again to get the saturation level itself)
    from python.time_series import saturation_rule
    v, _txt, measured = saturation_rule(header or {}, stack_mode)
    v = v if measured else v / 0.95
    # v5.34: without a measured limit, flat-topped (saturated) stars of the frame give the level itself
    # (python/saturation_level.py; e.g. MWT frames calibrated by MaxIm saturate at 33 000-37 000 ADU on some
    # nights). flat_tops: their peaks, if the caller has them already; else they are found here.
    if not measured:
        if flat_tops is None and data is not None:
            from python.saturation_level import frame_plateaus
            try:
                flat_tops = [p_ for p_, _x, _y in frame_plateaus(data)]
            except Exception:
                flat_tops = []
        if flat_tops:
            v = min(v, min(flat_tops))
    return v


def epsf_aperture_fraction(epsf, r_ap):
    """Part of the light of the frame's PSF inside a circular aperture of radius r_ap (star centred on a pixel)."""
    from python.psf_phot import _Stamp
    from photutils.aperture import CircularAperture
    st = _Stamp(epsf)
    h = int(np.ceil(max(st.half, r_ap + 1)))
    g = np.arange(-h, h + 1, dtype=float)
    img = st(0.0, 0.0, g, g)
    tot = float(img.sum())
    if tot <= 0:
        return np.nan
    m = CircularAperture((h, h), r_ap).to_mask(method='exact')
    return float(np.sum(m.multiply(img)) / tot)


def psf_fluxes(data, stars, field_xy, r_ap, fwhm, gain=1.0, saturation=np.inf, key=None, zp=np.nan, log=print):
    """PSF method. stars: list of dicts {'x', 'y', 'fixed'} (None entries allowed). Returns a list of dicts
    {'flux', 'err', 'contam', 'n_nb'} (aperture of radius r_ap on the image with all other stars
    subtracted) or None per star."""
    from python import psf_phot
    from python.cluster_cmd import find_stars
    epsf, _ = frame_epsf(data, fwhm, saturation, key=key, log=log)
    try:
        f_ap = epsf_aperture_fraction(epsf, r_ap)
    except Exception:
        f_ap = np.nan
    if not (np.isfinite(f_ap) and f_ap > 0.3):
        f_ap = max(enclosed_fraction(0.0, r_ap, fwhm), 0.3)
    fx, fy, fm = field_xy
    ny, nx = data.shape
    h = int(max(12 * fwhm, r_ap + 8 * fwhm, 30))
    out = []
    for s in stars:
        if s is None or not (np.isfinite(s.get('x', np.nan)) and np.isfinite(s.get('y', np.nan))):
            out.append(None)
            continue
        x0, y0 = s['x'], s['y']
        xa, xb = max(0, int(x0) - h), min(nx, int(x0) + h + 1)
        ya, yb = max(0, int(y0) - h), min(ny, int(y0) + h + 1)
        cut = data[ya:yb, xa:xb]
        cx, cy = x0 - xa, y0 - ya
        try:
            med, sd = _clip_stats(cut.ravel())
            src = find_stars(cut - med, fwhm, 5.0 * sd)
            dx_ = np.asarray(src['x_centroid'], float) if src is not None and len(src) else np.zeros(0)
            dy_ = np.asarray(src['y_centroid'], float) if src is not None and len(src) else np.zeros(0)
            keep = np.hypot(dx_ - cx, dy_ - cy) > 0.7 * fwhm          # the star itself is inserted below
            dx_, dy_ = dx_[keep], dy_[keep]
            # catalogue neighbours not detected separately (e.g. merged with the star): at their catalogue
            # position, fixed
            m_star = zp - 2.5 * np.log10(s['flux']) if (np.isfinite(zp) and s.get('flux', 0) > 0) else np.nan
            d, m, idx = _neighbours_of(x0, y0, fx, fy, fm, r_ap, fwhm, m_star)
            ncx, ncy = fx[idx] - xa, fy[idx] - ya
            # a detection at a catalogue neighbour is replaced by the catalogue star: its position is better than
            # the centroid of a blend (pulled towards the star)
            if len(dx_) and len(ncx):
                dup = np.array([np.min(np.hypot(ncx - a, ncy - b)) < 0.7 * fwhm for a, b in zip(dx_, dy_)])
                dx_, dy_ = dx_[~dup], dy_[~dup]
            xs = np.concatenate(([cx], ncx, dx_))
            ys = np.concatenate(([cy], ncy, dy_))
            fixed = np.concatenate(([bool(s.get('fixed'))], np.ones(len(ncx), bool), np.zeros(len(dx_), bool)))
            # close, catalogue-placed neighbours: flux from the catalogue (total flux = aperture flux on the
            # zero-point scale / aperture fraction); a free fit would trade light with the star at low S/N
            ff = np.full(len(xs), np.nan)
            if np.isfinite(zp) and len(ncx):
                mk = m
                dk = np.hypot(ncx - cx, ncy - cy)
                tot = 10 ** (-0.4 * (mk - zp)) / f_ap
                ff[1:1 + len(ncx)] = np.where(dk < CLOSE_FIXED * fwhm, tot, np.nan)
            ok = (xs > 1) & (xs < cut.shape[1] - 2) & (ys > 1) & (ys < cut.shape[0] - 2)
            ok[0] = True
            xs, ys, fixed, ff = xs[ok], ys[ok], fixed[ok], ff[ok]
            peaks = cut[np.clip(np.round(ys).astype(int), 0, cut.shape[0] - 1),
                        np.clip(np.round(xs).astype(int), 0, cut.shape[1] - 1)]
            p = psf_phot.psf_photometry(cut, xs, ys, peaks, fwhm, gain=gain, saturation=saturation,
                                        iterate=False, epsf=epsf, phot_radius=r_ap, refine_bkg=False,
                                        fixed=fixed, fixed_flux=ff, log=lambda *a, **k: None)
            fa, ea = float(p['flux_ap'][0]), float(p['flux_ap_err'][0])
            if not (np.isfinite(fa) and np.isfinite(ea)):
                out.append(None)
                continue
            out.append({'flux': fa, 'err': ea, 'contam': float(p['contam'][0]), 'n_nb': int(len(d)),
                        'x': float(p['x'][0] + xa), 'y': float(p['y'][0] + ya)})
        except Exception as e:
            log(f"  PSF photometry at ({x0:.0f}, {y0:.0f}) failed: {e}")
            out.append(None)
    return out


def adjust(mode, data, wcs, stars, refs_idx, field, r_ap, fwhm, offset=(0.0, 0.0), gain=1.0, saturation=np.inf,
           key=None, log=print):
    """Neighbour correction of all stars of one frame.
    stars: list of dicts {'x', 'y', 'flux', 'err', 'mag_std' (comparison stars), 'fixed' (PSF: keep the
    position)} or None; refs_idx: indices of the comparison stars (for the zero point).
    Returns (list of dicts or None per star, info)."""
    info = {'mode': mode, 'zp': np.nan}
    if mode not in ('catalogue', 'psf') or data is None or wcs is None or not fwhm or not np.isfinite(fwhm):
        return [None] * len(stars), info
    zp = frame_zero_point([stars[i] for i in refs_idx if stars[i] is not None])
    info['zp'] = zp
    fxy = field_pixels(field, wcs, offset)
    if mode == 'catalogue':
        return subtract_catalogue(stars, fxy, r_ap, fwhm, zp), info
    return psf_fluxes(data, stars, fxy, r_ap, fwhm, gain=gain, saturation=saturation, key=key, zp=zp, log=log), info


def field_from_catalogue(rows, band):
    """Field-star list {'ra','dec','mag'} from catalogue rows (fetch_online_catalog) in the band."""
    b = str(band or 'V').upper()
    col = f"{b}_mag" if b in ('U', 'B', 'V', 'R', 'I') else 'V_mag'
    out = []
    for r in rows or []:
        try:
            m = float(r.get(col))
            ra, dec = float(r['ra_deg']), float(r['dec_deg'])
        except (TypeError, ValueError, KeyError):
            continue
        if np.isfinite(m) and np.isfinite(ra) and np.isfinite(dec):
            out.append({'ra': ra, 'dec': dec, 'mag': m})
    return out
