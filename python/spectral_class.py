"""
Spectral classification of slitless grating spectra with the Pickles (1998) library (v5.7).

Method (tested on the MWT Deneb field 2026-11-29, see CHANGELOG 5.7):
  1. Instrument response (sensor QE x grating x optics x atmosphere at the frame's airmass) from
     catalogued field stars of the SAME frame: each star's first order divided by the dwarf
     template whose colour matches its catalogue B-V; median of the normalised log ratios.
  2. The clicked star: observed / response compared with the templates of classes V, IV, III
     (supergiants and bright giants optional); the reddening of each template is tied to the
     star's catalogue colour, E(B-V) = (B-V)cat - (B-V)0 (>= 0). Score = chi2 of the continuum
     shape + chi2 of the normalised line pattern.
  Without a catalogue colour E(B-V) is fitted freely (temperature and reddening are then nearly
  degenerate at this resolution - the result says so).

Library: folder with dat_uvi/pickles_N.fits (+ pickles.fits index) and AA_README (Teff table),
e.g. C:\\Astro\\Catalogues\\Pickles_1998 - stored locally, no online access.
"""
import os
import re

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

GRID = np.arange(380.0, 760.1, 1.0)            # nm
TELLURIC = ((626, 632), (684, 697), (712, 735), (755, 761))
_CACHE = {}


def class_of(n):
    """Luminosity class of Pickles spectrum number n (1-131)."""
    return 'I' if n >= 114 else 'II' if n >= 106 else 'III' if n >= 60 else 'IV' if n >= 46 else 'V'


def ccm(lam_nm, rv=3.1):
    """Cardelli, Clayton & Mathis (1989), optical: A_lambda / E(B-V)."""
    x = 1000.0 / np.asarray(lam_nm, float)
    y = x - 1.82
    a = (1 + 0.17699 * y - 0.50447 * y ** 2 - 0.02427 * y ** 3 + 0.72085 * y ** 4 + 0.01979 * y ** 5
         - 0.77530 * y ** 6 + 0.32999 * y ** 7)
    b = (1.41338 * y + 2.28305 * y ** 2 + 1.07233 * y ** 3 - 5.38434 * y ** 4 - 0.62251 * y ** 5
         + 5.30260 * y ** 6 - 2.09002 * y ** 7)
    return rv * (a + b / rv)


def fit_mask(grid=GRID):
    m = (grid >= 388) & (grid <= 755)
    for lo, hi in TELLURIC:
        m &= ~((grid >= lo) & (grid <= hi))
    return m


def _band(f, grid, c, fwhm):
    w = np.exp(-0.5 * ((grid - c) / (fwhm / 2.355)) ** 2)
    return np.sum(f * w / grid) / np.sum(w)          # photon units -> energy weighting


def find_library(folder):
    """Folder that contains dat_uvi/ (the folder itself or a 'Pickles*' sub-folder)."""
    if not folder:
        return None
    cands = [folder] + [os.path.join(folder, d) for d in (os.listdir(folder) if os.path.isdir(folder) else [])
                        if d.lower().startswith('pickles')]
    for c in cands:
        if os.path.isfile(os.path.join(c, 'dat_uvi', 'pickles_1.fits')):
            return c
    return None


def load_templates(folder, sigma_nm=2.4, grid=GRID):
    """Pickles UVI templates on `grid`, smoothed to the instrument resolution (Gaussian sigma in nm),
    in photon units (lambda * F_lambda). Each: n, sp, cls, teff, f, bv0 (synthetic, A0V = 0)."""
    from astropy.io import fits
    lib = find_library(folder)
    if lib is None:
        raise FileNotFoundError(f"Pickles library not found in '{folder}' (expected dat_uvi/pickles_N.fits)")
    key = (lib, round(float(sigma_nm), 2), float(grid[0]), float(grid[-1]), len(grid))
    if key in _CACHE:
        return _CACHE[key]
    teff = {}
    readme = os.path.join(lib, 'AA_README')
    if os.path.isfile(readme):
        txt = open(readme, encoding='latin-1').read()
        teff = {int(n): float(t) for n, _, t in re.findall(r"pickles_uk_(\d+)\s+(\S+)\s+([\d.]+)", txt)}
    idx = fits.getdata(os.path.join(lib, 'dat_uvi', 'pickles.fits'))
    out = []
    for fn, sp in idx:
        fn = str(fn).strip()
        n = int(fn.split('_')[-1])
        d = fits.getdata(os.path.join(lib, 'dat_uvi', fn + '.fits'))
        w = np.asarray(d['WAVELENGTH'], float) / 10.0
        f = np.asarray(d['FLUX'], float)
        m = (w > grid[0] - 40) & (w < grid[-1] + 40)
        step = float(np.median(np.diff(w[m])))
        fine = np.arange(grid[0] - 30, grid[-1] + 30, step)
        ff = gaussian_filter1d(np.interp(fine, w[m], f[m]), max(0.3, np.sqrt(max(sigma_nm ** 2 - 0.5 ** 2, 0.09))) / step)
        fg = np.interp(grid, fine, ff) * grid
        out.append({'n': n, 'sp': str(sp).strip(), 'cls': class_of(n), 'teff': teff.get(n, np.nan), 'f': fg})
    for t in out:
        t['bv_raw'] = -2.5 * np.log10(_band(t['f'], grid, 440, 95) / _band(t['f'], grid, 548, 85))
    z = next((t['bv_raw'] for t in out if t['sp'] == 'A0V'), 0.0)
    for t in out:
        t['bv0'] = t['bv_raw'] - z
    known = sorted((t['bv0'], np.log10(t['teff'])) for t in out if np.isfinite(t['teff']))
    if known:
        for t in out:
            if not np.isfinite(t['teff']):
                t['teff'] = float(10 ** np.interp(t['bv0'], [a for a, _ in known], [b for _, b in known]))
    _CACHE[key] = out
    return out


def on_grid(lam, flux, grid=GRID):
    ok = np.isfinite(flux)
    if ok.sum() < 20:
        return None
    return gaussian_filter1d(np.interp(grid, np.asarray(lam)[ok], np.asarray(flux)[ok]), 0.6)


def _norm(f):
    c = gaussian_filter1d(median_filter(f, 51), 10)
    return f / np.where(c > 0, c, np.nan)


def _noise(y, mask):
    hp = y - gaussian_filter1d(y, 3)
    v = hp[mask & np.isfinite(hp)]
    return 1.4826 * np.median(np.abs(v - np.median(v))) * 1.3 + 1e-3 if v.size else 1.0


def response(spectra, templates, grid=GRID):
    """Log response (smooth) from field-star spectra [(lam, flux, bv_cat), ...] using dwarf templates
    matched by colour. Returns (log_response, n_used) or (None, 0)."""
    mask = fit_mask(grid)
    dw = [t for t in templates if t['cls'] == 'V']
    L = []
    for lam, flux, bv in spectra:
        g = on_grid(lam, flux, grid)
        if g is None or not np.isfinite(bv):
            continue
        t = min(dw, key=lambda q: abs(q['bv0'] - bv))
        r = np.log(np.clip(g, 1.0, None)) - np.log(t['f'])
        L.append(r - np.median(r[mask]))
    if len(L) < 3:
        return None, len(L)
    return gaussian_filter1d(np.median(np.array(L), axis=0), 4), len(L)


def classify(lam, flux, bv_cat, log_resp, templates, classes=('V', 'IV', 'III'), grid=GRID, snr=None):
    """Best Pickles template for one first-order spectrum. Returns dict: sp, cls, teff, teff_range,
    ebv, ebv_source, top (list of (sp, ebv, score)), model_lam/model (template x reddening x response,
    scaled to the observed flux), quality text."""
    mask = fit_mask(grid)
    g = on_grid(lam, flux, grid)
    if g is None:
        raise ValueError("spectrum too short")
    y = np.log(np.clip(g, 1.0, None)) - log_resp
    o = _norm(g)
    sy, so = _noise(y, mask), _noise(o, mask)
    ext = ccm(grid)
    have_bv = bv_cat is not None and np.isfinite(bv_cat)
    egrid = np.arange(0.0, 1.61, 0.02)
    scores = []
    for t in templates:
        if t['cls'] not in classes:
            continue
        lt = np.log(t['f'])
        tn = _norm(t['f'])
        cl = np.nanmean(((o - tn)[mask] / so) ** 2)
        if have_bv:
            E = bv_cat - t['bv0']
            if E < -0.08 or E > 1.6:
                continue
            Es = [max(E, 0.0)]
        else:
            Es = egrid
        best = None
        for E in Es:
            d = (y - (lt - 0.4 * np.log(10) * E * ext))[mask]
            d = d - np.mean(d)
            c = np.mean((d / sy) ** 2) + cl
            if best is None or c < best[0]:
                best = (c, E)
        scores.append((best[0], t, best[1]))
    if not scores:
        raise ValueError("no template compatible with the catalogue colour")
    scores.sort(key=lambda q: q[0])
    c0, t0, e0 = scores[0]
    near = [q for q in scores if q[0] <= c0 * 1.15]
    trange = (min(q[1]['teff'] for q in near), max(q[1]['teff'] for q in near))
    model = t0['f'] * 10 ** (-0.4 * e0 * ext) * np.exp(log_resp)
    sc = np.exp(np.median((np.log(np.clip(g, 1.0, None)) - np.log(model))[mask]))
    q = []
    if snr is not None and snr < 15:
        q.append(f"SNR {snr:.0f} < 15: type uncertain")
    if trange[1] > 1.6 * trange[0]:
        q.append("several types fit similarly")
    if not have_bv:
        q.append("no catalogue colour: reddening fitted freely (degenerate with temperature)")
    return {'sp': t0['sp'], 'cls': t0['cls'], 'teff': float(t0['teff']), 'teff_range': trange,
            'ebv': float(e0), 'ebv_source': 'catalogue B-V' if have_bv else 'fitted', 'score': float(c0),
            'top': [(s[1]['sp'], float(s[2]), float(s[0])) for s in scores[:5]],
            'model_lam': grid, 'model': model * sc, 'quality': '; '.join(q) or 'ok'}


# --------------------------------------------------------------------------- field stars of a frame
def field_spectra(data, wcs, stars, px_per_nm, tilt, side=+1, exclude_xy=None, max_good=15, max_try=45,
                  saturation=None, progress=None):
    """Extract first-order spectra of catalogued stars of the frame for the response. stars: dicts
    with ra_deg, dec_deg, V_mag, B_mag. Isolated stars with the order in the frame, brightest first;
    saturated/weak ones skipped. Returns list of (lam, flux, bv, info)."""
    from python import spectra as sp
    k = float(px_per_nm)
    ny, nx = data.shape
    st = [s for s in stars if s.get('V_mag') is not None and s.get('B_mag') is not None
          and np.isfinite(s['V_mag']) and np.isfinite(s['B_mag'])]
    if not st:
        return []
    xs, ys = wcs.all_world2pix([s['ra_deg'] for s in st], [s['dec_deg'] for s in st], 0)
    V = np.array([s['V_mag'] for s in st], float)
    a = np.radians(tilt)
    ux, uy = np.sin(a), np.cos(a)
    out, tried = [], 0
    for i in np.argsort(V):
        x, y = float(xs[i]), float(ys[i])
        if not (150 < x < nx - 150 and 150 < y < ny - 150):
            continue
        # the whole first order (350-800 nm) inside the frame
        xe, ye = x + side * ux * k * 820, y + side * uy * k * 820
        if not (5 < xe < nx - 5 and 5 < ye < ny - 5):
            continue
        if exclude_xy is not None and np.hypot(x - exclude_xy[0], y - exclude_xy[1]) < 15:
            continue
        # isolation: no comparable star (< V+1) within 20 px of the zero order or the spectrum
        dx, dy = xs - x, ys - y
        s_ = side * (dx * ux + dy * uy)
        t_ = dx * uy - dy * ux
        near = (np.abs(t_) < 20) & (s_ > -k * 300) & (s_ < k * 820) & (V < V[i] + 1.0)
        near[i] = False
        if near.any():
            continue
        tried += 1
        if tried > max_try:
            break
        if progress:
            progress(f"Response: field star {tried} ({len(out)} usable) ...")
        try:
            r = sp.analyse(data, x, y, px_per_nm=k, tilt_guess=tilt, use_balmer=False, saturation=saturation)
        except Exception:
            continue
        o = r['orders'][side]
        if (np.hypot(r['x0'] - x, r['y0'] - y) > 4 or o['status'] != 'ok' or o['saturated'] or o['snr'] < 10):
            continue
        out.append((o['lam'], o['flux'], float(st[i]['B_mag'] - st[i]['V_mag']),
                    {'V': float(V[i]), 'snr': o['snr'], 'id': st[i].get('cat_id', '')}))
        if len(out) >= max_good:
            break
    return out
