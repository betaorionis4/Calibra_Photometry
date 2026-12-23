"""
Slitless grating spectra (v5.7).

A transmission grating in the converging beam (e.g. Paton Hawksley Star Analyser 100/200 in
front of the camera) gives every star its normal image (zero order, m=0) and spectra on both
sides along a common direction (m=+1 / m=-1, further out the second orders). The distance from
the zero order grows with wavelength: s = k * lambda, with k [px/nm] = L / (d * pixel) for a
grating with line spacing d at a distance L from the sensor (small-angle form of the grating
equation d sin(theta) = m lambda, with tan(theta) = s * pixel / L).

This module holds the computation only (no GUI): zero order, tilt, trace, projection, extraction
of the first orders, wavelength scale, line identification and the CSV export. The plot window
is python/spectrum_window.py.

Conventions:
  * angle (deg): direction of the dispersion measured from the +y axis of the image towards +x;
    unit vector along the dispersion u = (sin a, cos a) in (x, y); s > 0 along u is called m=+1.
  * t = perpendicular coordinate, unit vector (cos a, -sin a).
  * Pixel coordinates are 0-based (numpy), like the FITS viewer's matplotlib coordinates.

MWT test (2026-11-29, ZWO ASI6200MM, 3.76 um pixels, bin 1, SA200): k = 1.989 px/nm from five
Balmer lines (rms 0.38 nm), intercept ~0, tilt about -1.5 deg; grating 37.4 mm before the sensor.
"""
import re

import numpy as np
from scipy.ndimage import map_coordinates, median_filter, gaussian_filter1d

DEFAULT_PX_PER_NM = 1.99        # MWT + SA200, bin 1
DEFAULT_TILT_DEG = -1.5
DEFAULT_GATE_PX = 6

# Lines worth marking: (wavelength nm, label, kind). kind: 'H' Balmer, 'star' other stellar lines,
# 'tell' telluric (Earth's atmosphere).
LINES = [
    (383.54, 'H9', 'H'), (388.91, 'H8', 'H'), (393.37, 'Ca II K', 'star'), (397.01, 'Hε', 'H'),
    (410.17, 'Hδ', 'H'), (430.8, 'G band', 'star'), (434.05, 'Hγ', 'H'),
    (447.15, 'He I', 'star'), (468.6, 'He II', 'star'), (486.13, 'Hβ', 'H'),
    (517.0, 'Mg b', 'star'), (527.0, 'Fe I', 'star'), (587.56, 'He I', 'star'), (589.3, 'Na D', 'star'),
    (615.9, 'TiO', 'star'), (628.0, 'O\u2082 \u03b3', 'tell'), (656.28, 'Hα', 'H'), (686.9, 'O₂ B', 'tell'),
    (705.5, 'TiO', 'star'), (718.0, 'H₂O', 'tell'), (760.5, 'O₂ A', 'tell'),
]
BALMER = [l for l in LINES if l[2] == 'H']

_GRATING_RE = re.compile(r"grating|grism|star\s*analy[sz]er|\bsa[\s_-]?(100|200)\b", re.I)


def is_grating(filter_name, keyword="Grating"):
    """True if the FITS filter name denotes a grating (the keyword from Settings, or
    'Grating', 'Star Analyser', 'SA100', 'SA200', 'Grism')."""
    f = str(filter_name or '').strip()
    if not f:
        return False
    k = str(keyword or '').strip().lower()
    return (bool(k) and k in f.lower()) or bool(_GRATING_RE.search(f))


def scale_for_binning(px_per_nm_bin1, binning):
    """The scale in Settings is for bin 1; binned frames have proportionally fewer px/nm."""
    try:
        b = max(1, int(binning or 1))
    except (TypeError, ValueError):
        b = 1
    return float(px_per_nm_bin1) / b


# --------------------------------------------------------------------------- data checks
def dead_checkerboard(img):
    """MWT frames of 2026-11-28 (raw and calibrated): every other pixel ((x+y) even) carries no
    signal (exactly the camera offset, 500 ADU raw). Returns the dead parity (0/1) or None.
    Criterion: the bright tail of one sublattice is tiny compared with the other one."""
    a = np.asarray(img, dtype=np.float32)
    ny, nx = a.shape
    yy, xx = np.indices((min(ny, 1200), min(nx, 1200)))
    sub = a[:yy.shape[0], :xx.shape[1]]
    par = (xx + yy) % 2
    spreads = []
    for q in (0, 1):
        v = sub[par == q]
        v = v[np.isfinite(v)]
        if v.size < 100:
            return None
        spreads.append(float(np.percentile(v, 99.9) - np.median(v)))
    lo, hi = min(spreads), max(spreads)
    if hi > 0 and lo < 0.05 * hi:
        return int(np.argmin(spreads))
    return None


def fill_checkerboard(img, parity):
    """Replace the dead sublattice by the mean of its four (live) neighbours."""
    a = np.array(img, dtype=np.float32, copy=True)
    pad = np.pad(a, 1, mode='edge')
    nb = (pad[:-2, 1:-1] + pad[2:, 1:-1] + pad[1:-1, :-2] + pad[1:-1, 2:]) / 4.0
    yy, xx = np.indices(a.shape)
    m = (xx + yy) % 2 == parity
    a[m] = nb[m]
    return a


def saturation_level(img, configured=None):
    """Level at which pixels count as saturated: the configured limit (Settings) or, if lower,
    a plateau of the brightest pixels (calibrated frames saturate below 65535 after the flat)."""
    v = np.asarray(img)
    mx = float(np.nanmax(v))
    lvl = float(configured) if configured else np.inf
    if mx > 0 and np.count_nonzero(v >= 0.995 * mx) >= 4:
        lvl = min(lvl, 0.99 * mx)
    return lvl


# --------------------------------------------------------------------------- geometry
def zero_order(data, x, y, box=15, r=6):
    """Zero order near the click: brightest (3x3-median-smoothed) pixel within +-box, then
    the background-subtracted centroid within radius r. Returns (x0, y0, peak_adu)."""
    ny, nx = data.shape
    xi, yi = int(round(x)), int(round(y))
    x1, x2 = max(0, xi - box), min(nx, xi + box + 1)
    y1, y2 = max(0, yi - box), min(ny, yi + box + 1)
    cut = np.nan_to_num(data[y1:y2, x1:x2].astype(np.float32))
    if cut.size == 0:
        raise ValueError("click outside the image")
    sm = median_filter(cut, 3)
    py, px = np.unravel_index(int(np.argmax(sm)), sm.shape)
    xc, yc = x1 + px, y1 + py
    bx1, bx2 = max(0, xc - 4 * r), min(nx, xc + 4 * r + 1)
    by1, by2 = max(0, yc - 4 * r), min(ny, yc + 4 * r + 1)
    bg = float(np.nanmedian(data[by1:by2, bx1:bx2]))
    peak = float(np.nanmax(cut))
    if np.count_nonzero(cut >= 0.995 * peak) >= 4:
        # saturated: flat top -> centre of the plateau (pixels >= 90 % of the peak) in a wide box
        b2 = 60
        X1, X2 = max(0, xc - b2), min(nx, xc + b2 + 1)
        Y1, Y2 = max(0, yc - b2), min(ny, yc + b2 + 1)
        big = np.nan_to_num(data[Y1:Y2, X1:X2])
        from scipy.ndimage import label
        lab, _ = label(big >= 0.9 * peak)
        lv = lab[yc - Y1, xc - X1]
        if lv > 0:
            yy, xx = np.nonzero(lab == lv)
            return float(xx.mean() + X1), float(yy.mean() + Y1), peak
    rr = r
    xf, yf = float(xc), float(yc)
    for _ in range(4):
        xi_, yi_ = int(round(xf)), int(round(yf))
        wx1, wx2 = max(0, xi_ - rr), min(nx, xi_ + rr + 1)
        wy1, wy2 = max(0, yi_ - rr), min(ny, yi_ + rr + 1)
        w = np.clip(np.nan_to_num(data[wy1:wy2, wx1:wx2]) - bg, 0, None)
        yy, xx = np.mgrid[wy1:wy2, wx1:wx2]
        if w.sum() <= 0:
            break
        xn, yn = float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())
        done = abs(xn - xf) < 0.05 and abs(yn - yf) < 0.05
        xf, yf = xn, yn
        if done:
            break
    return xf, yf, peak


def strip(data, x0, y0, angle_deg, s, t):
    """Image resampled on the (s, t) grid around (x0, y0); outside the frame = NaN.
    Returns array [len(t), len(s)]."""
    a = np.radians(angle_deg)
    ux, uy = np.sin(a), np.cos(a)
    vx, vy = uy, -ux
    S, T = np.meshgrid(np.asarray(s, float), np.asarray(t, float))
    return map_coordinates(data, [y0 + S * uy + T * vy, x0 + S * ux + T * vx], order=1,
                           mode='constant', cval=np.nan)


def find_tilt(data, x0, y0, k, guess=DEFAULT_TILT_DEG, span=3.0, gate=4):
    """Tilt that collects the most first-order light (both sides, 400-700 nm). Returns
    (angle, ok); ok False if there is too little signal (then the guess is returned)."""
    s = np.concatenate([-np.arange(k * 400, k * 700), np.arange(k * 400, k * 700)])
    t = np.arange(-gate, gate + 1)
    tb = np.array([-40, -35, -30, 30, 35, 40])

    def score(a):
        st = strip(data, x0, y0, a, s, t)
        bg = np.nanmedian(strip(data, x0, y0, a, s, tb), axis=0)
        v = st - bg
        return float(np.nansum(v))

    best = None
    for step, half in ((0.1, span), (0.02, 0.15)):
        c = guess if best is None else best[0]
        for a in np.arange(c - half, c + half + step / 2, step):
            sc = score(a)
            if best is None or sc > best[1]:
                best = (float(a), sc)
    base = score(guess + 10.0)          # well off the spectrum: just sky/noise
    ok = best[1] > 0 and best[1] > 3 * abs(base) + 1.0
    return (best[0] if ok else float(guess)), ok


def fit_trace(st, s, t, side, k, min_snr=5.0):
    """Quadratic trace t_c(s) of one first order (side +1/-1) from the transverse centroids in
    25-px bins (420..800 nm); None if too few good bins. st must be sky-subtracted."""
    cs, ct, cw = [], [], []
    lo_nm, hi_nm = 400, 760
    edges = np.arange(k * lo_nm, k * hi_nm, 25)
    win = np.abs(t) <= 20
    for e in edges:
        m = (side * s >= e) & (side * s < e + 25)
        if not m.any():
            continue
        p = np.nansum(st[:, m], axis=1)
        pw = np.clip(p[win], 0, None)
        noise = np.nanstd(p[np.abs(t) >= 25]) * np.sqrt(win.sum()) + 1e-9
        if pw.sum() > min_snr * noise:
            cs.append(side * (e + 12.5))
            ct.append(float((pw * t[win]).sum() / pw.sum()))
            cw.append(pw.sum())
    if len(cs) < 6:
        return None
    cs, ct, cw = np.array(cs), np.array(ct), np.array(cw)
    co = np.polyfit(cs, ct, 2, w=np.sqrt(cw))
    res = ct - np.polyval(co, cs)
    good = np.abs(res) < 3 * max(np.std(res), 0.3)
    if good.sum() >= 6:
        co = np.polyfit(cs[good], ct[good], 2, w=np.sqrt(cw[good]))
    return {'coef': co, 's_min': float(cs.min()), 's_max': float(cs.max()),
            'rms': float(np.std(ct - np.polyval(co, cs)))}


def trace_offset(trace, s):
    """Transverse offset of the trace at s (held constant beyond the fitted range)."""
    if trace is None:
        return np.zeros_like(np.asarray(s, float))
    sc = np.clip(s, trace['s_min'], trace['s_max'])
    return np.polyval(trace['coef'], sc)


def extract_weighted(st, s, t, offs, half=20, block=50):
    """v5.17: profile-weighted extraction (in the spirit of Horne, K. 1986, PASP 98, 609). The spectra are wider than the gate (MWT: core sigma ~3 px with broad,
    asymmetric wings; +-6 px hold only ~70 % of the light). Sky per column = median of half+6..half+30 px on
    both sides; the profile of the star itself (median over blocks of `block` columns, >= 0, normalised within
    +-half px) weights the pixels: flux = sum(P (D - sky)) / sum(P^2) - the full signal within +-half px with
    less noise from the wings. Returns the signal per column (NaN where the column is mostly outside)."""
    n = len(s)
    tg = np.arange(-half, half + 1).astype(float)
    cols = np.full((n, len(tg)), np.nan)
    for i in range(n):
        col = st[:, i]
        d = t - offs[i]
        b = (np.abs(d) >= half + 6) & (np.abs(d) <= half + 30)
        cb = col[b]
        if np.isfinite(cb).sum() < 5:
            continue
        sky = np.nanmedian(cb)
        g = np.abs(d) <= half + 1
        if np.isnan(col[g]).mean() > 0.3:
            continue
        cols[i] = np.interp(tg, d[g], col[g] - sky, left=np.nan, right=np.nan)
    sig = np.full(n, np.nan)
    for b0 in range(0, n, block):
        blk = cols[b0:b0 + block]
        ok = np.isfinite(blk).all(axis=1)
        if ok.sum() < 5:
            continue
        P = np.clip(np.median(blk[ok], axis=0), 0, None)
        if P.sum() <= 0:
            continue
        P = P / P.sum()
        den = float(np.sum(P * P))
        for j in np.nonzero(ok)[0]:
            sig[b0 + j] = float(np.sum(P * blk[j])) / den
    return sig


def extract(st, s, t, offs, gate=DEFAULT_GATE_PX):
    """Sum over |t - off| <= gate minus the median sky of gate+16..gate+44 px on both sides,
    per column. Returns (signal, sky_noise_per_column)."""
    sig = np.full(len(s), np.nan)
    for i in range(len(s)):
        col = st[:, i]
        d = np.abs(t - offs[i])
        g = d <= gate
        b = (d >= gate + 16) & (d <= gate + 44)
        cg, cb = col[g], col[b]
        if np.isnan(cg).mean() > 0.3 or np.isfinite(cb).sum() < 5:
            continue
        sig[i] = np.nansum(cg - np.nanmedian(cb))
    return sig


# --------------------------------------------------------------------------- analysis
def normalise(flux, k):
    """Continuum by a running median (~50 nm) smoothed (~10 nm); returns flux/continuum."""
    f = np.where(np.isfinite(flux), flux, np.nanmedian(flux))
    w = max(15, int(round(k * 50)) | 1)
    cont = gaussian_filter1d(median_filter(f, w), max(1.0, k * 10))
    with np.errstate(divide='ignore', invalid='ignore'):
        r = np.where(cont > 0, f / cont, np.nan)
    return r, cont


def find_dips(lam, r, k, min_depth=0.04, nsig=4.0, cont=None, lam_range=(375.0, 765.0)):
    """Absorption features of the normalised spectrum: list of (lambda_nm, depth). Only where
    the continuum is at least 20 % of its maximum and within lam_range (beyond ~760 nm the
    second order overlaps the first)."""
    from scipy.signal import find_peaks
    ok = np.isfinite(r) & (lam >= lam_range[0]) & (lam <= lam_range[1])
    if cont is not None:
        c = np.where(np.isfinite(cont), cont, 0)
        ok &= c >= 0.2 * np.nanmax(c[ok]) if ok.any() else False
    if ok.sum() < 20:
        return []
    rs = gaussian_filter1d(np.where(ok, r, 1.0), max(0.8, k * 0.7))
    hp = r - gaussian_filter1d(np.where(ok, r, 1.0), max(2.0, k * 3))
    noise = 1.4826 * np.nanmedian(np.abs(hp[ok] - np.nanmedian(hp[ok]))) / np.sqrt(max(1.0, k * 1.4))
    prom = max(min_depth, nsig * noise)
    rs = np.where(ok, rs, 1.0)
    pk, pr = find_peaks(-rs, prominence=prom, distance=max(3, int(k * 4)))
    out = []
    for p, pm in zip(pk, pr['prominences']):
        if 2 <= p < len(lam) - 2 and ok[p - 2:p + 3].all() and pm < 0.9:
            y = rs[p - 1:p + 2]
            den = y[0] - 2 * y[1] + y[2]
            dp = 0.5 * (y[0] - y[2]) / den if den != 0 else 0.0
            out.append((float(np.interp(p + dp, np.arange(len(lam)), lam)), float(pm)))
    return out


def identify(dips, tol_nm=4.0):
    """Match dips to LINES; returns list of dicts {nm, depth, label, ref_nm, kind} (label ''
    for unidentified dips). Each catalogue line is used at most once (nearest dip)."""
    used = {}
    for i, (l, dep) in enumerate(dips):
        best = None
        for ref, lab, kind in LINES:
            d = abs(l - ref)
            if d <= tol_nm and (best is None or d < best[0]):
                best = (d, ref, lab, kind)
        if best:
            key = best[1]
            if key not in used or best[0] < used[key][0]:
                used[key] = (best[0], i, best)
    taken = {v[1]: v[2] for v in used.values()}
    out = []
    for i, (l, dep) in enumerate(dips):
        b = taken.get(i)
        out.append({'nm': l, 'depth': dep, 'label': b[2] if b else '', 'ref_nm': b[1] if b else None,
                    'kind': b[3] if b else ''})
    return out


def balmer_scale(dist_px, flux, k_guess, tol_nm=6.0):
    """Refine the scale from Balmer lines: fit Gaussian dips near the expected positions and
    a line s = k*lambda through the zero order. Returns (k, n_lines, rms_nm, [(label, nm, s)])
    or None (fewer than 3 lines or the result >6% off the guess)."""
    from scipy.optimize import curve_fit
    r, cont = normalise(flux, k_guess)
    weak = ~(np.nan_to_num(cont) >= 0.3 * np.nanmax(cont))       # band edges: no reliable dips there
    g = lambda x, a, mu, sig, c: c - a * np.exp(-(x - mu) ** 2 / (2 * sig ** 2))
    # coarse search (+-6 %): the scale at which the Balmer positions fall into the deepest dips
    rs = gaussian_filter1d(np.where(np.isfinite(r) & ~weak, r, 1.0), max(1.0, k_guess * 1.5))
    refs = np.array([l[0] for l in BALMER if l[1] not in ('H9', 'H8', 'Hε')])
    best = None
    for kk in np.arange(0.94, 1.0605, 0.001) * k_guess:
        pos = kk * refs
        if pos.max() > dist_px.max() or pos.min() < dist_px.min():
            continue
        sc = float(np.sum(np.interp(pos, dist_px, rs)))
        if best is None or sc < best[1]:
            best = (kk, sc)
    k0 = k_guess
    if best is not None:
        k0 = best[0]
    found = []
    for ref, lab, _ in BALMER:
        if lab in ('H9', 'H8'):
            continue
        s0 = k0 * ref
        hw = k0 * 3.0
        m = (dist_px > s0 - hw) & (dist_px < s0 + hw) & np.isfinite(r) & ~weak
        if m.sum() < 8:
            continue
        try:
            hw2 = k0 * tol_nm
            m = (dist_px > s0 - hw2) & (dist_px < s0 + hw2) & np.isfinite(r)
            p, cv = curve_fit(g, dist_px[m], r[m], p0=[0.15, s0, 2.2 * k0, 1.0],
                              bounds=([0.03, s0 - hw, 0.7 * k0, 0.5], [1.0, s0 + hw, 6 * k0, 1.5]))
            e = float(np.sqrt(cv[1, 1]))
            if np.isfinite(e) and e < 2.0 * k_guess:
                found.append((lab, ref, float(p[1]), max(e, 0.3)))
        except Exception:
            continue
    if len(found) < 3:
        return None
    L = np.array([f[1] for f in found]); P = np.array([f[2] for f in found]); E = np.array([f[3] for f in found])
    # drop the worst line while the fit is poor (a noise dip fitted where a line is weak/absent)
    while len(found) > 3:
        k = float(np.sum(P * L / E ** 2) / np.sum(L * L / E ** 2))
        res = (P - k * L) / k
        if np.sqrt(np.mean(res ** 2)) <= 0.8:
            break
        j = int(np.argmax(np.abs(res)))
        keep = np.arange(len(found)) != j
        L, P, E = L[keep], P[keep], E[keep]
        found = [f for f, kk in zip(found, keep) if kk]
    k = float(np.sum(P * L / E ** 2) / np.sum(L * L / E ** 2))
    rms = float(np.sqrt(np.mean(((P - k * L) / k) ** 2)))
    if abs(k / k_guess - 1) > 0.06 or rms > 1.0:
        return None
    return k, len(found), rms, [(f[0], f[1], f[2]) for f in found]


def analyse(data, x, y, px_per_nm=DEFAULT_PX_PER_NM, tilt_guess=DEFAULT_TILT_DEG, gate=DEFAULT_GATE_PX,
            auto_tilt=True, use_balmer=True, curved_trace=True, saturation=None, weighted=False, tilt_span=0.3):
    """
    Complete analysis around a click at (x, y) (0-based pixels). Returns a dict:
      x0, y0, peak, angle, tilt_auto, k (px/nm used), k_source, s (projection axis), proj,
      orders: {+1: {...}, -1: {...}} each with status ('ok' | 'weak' | 'outside frame'),
      dist (px from m=0), lam (nm), flux, norm, lines, trace, snr.
    v5.17: the tilt is searched within +-tilt_span of the guess first (in crowded fields the wide search locked
    onto neighbouring spectra: 82 of 230 stars of the M 38 frame > 0.3 deg off) and only widened to +-3 deg if
    the best tilt lies at the edge or the signal is too weak; weighted=True: profile-weighted extraction of the
    first orders (extract_weighted) instead of the sum over the gate - the full light of isolated stars, but in
    crowded fields the wider window collects more neighbour light (M 38: colour scatter 0.21 -> 0.33 mag), so off
    by default; crowded fields with WCS: python/spectra_field.py.
    """
    k = float(px_per_nm)
    full = data
    # work on a cut-out around the star. v5.23: sized from the tilt guess (tilt 0 = along y); before it
    # assumed the spectra run along y, so with a camera rotated by ~90 deg both orders were 'outside frame'
    ny, nx = full.shape
    a_ = np.radians(float(tilt_guess or 0.0))
    reach = k * 1250
    hy = int(abs(np.cos(a_)) * reach) + 120
    hx = max(420, int(abs(np.sin(a_)) * reach) + 120)
    hy = max(hy, 420 if abs(np.sin(a_)) > 0.5 else hy)
    cx1, cx2 = max(0, int(x) - hx), min(nx, int(x) + hx)
    cy1, cy2 = max(0, int(y) - hy), min(ny, int(y) + hy)
    data = np.asarray(full[cy1:cy2, cx1:cx2], dtype=np.float32)
    dead = dead_checkerboard(data)
    if dead is not None:
        data = fill_checkerboard(data, dead)        # parity found on the cut-out itself
    x, y = x - cx1, y - cy1
    x0, y0, peak = zero_order(data, x, y)
    zc = data[max(0, int(y0) - 15):int(y0) + 16, max(0, int(x0) - 15):int(x0) + 16]
    plateau = np.count_nonzero(zc >= 0.995 * peak) >= 4
    sat_level = min(float(saturation) if saturation else np.inf, 0.99 * peak if plateau else np.inf)
    if not np.isfinite(sat_level):
        sat_level = saturation_level(data, None)
    if auto_tilt:
        angle, tilt_ok = find_tilt(data, x0, y0, k, guess=tilt_guess, span=tilt_span)
        if not tilt_ok or abs(angle - tilt_guess) > tilt_span - 0.03:
            angle, tilt_ok = find_tilt(data, x0, y0, k, guess=tilt_guess)
    else:
        angle, tilt_ok = float(tilt_guess), False
    smax = int(k * 1150)
    s = np.arange(-smax, smax + 1).astype(float)
    t = np.arange(-60, 61).astype(float)
    st = strip(data, x0, y0, angle, s, t)
    sky = np.nanmedian(st[np.abs(t) >= 25], axis=0)
    st0 = st - sky

    offs = np.zeros(len(s))
    traces = {}
    for side in (+1, -1):
        tr = fit_trace(st0, s, t, side, k) if curved_trace else None
        traces[side] = tr
        m = side * s > 0
        if tr is not None:
            offs[m] = trace_offset(tr, s[m])
    proj = extract(st, s, t, offs, gate)
    projw = extract_weighted(st, s, t, offs) if weighted else proj

    # noise per column from the empty gap between m=0 and m=1 (and beyond the zero-order wings)
    orders = {}
    for side in (+1, -1):
        gap = (side * s > 60) & (side * s < k * 330)
        rng = (side * s >= k * 350) & (side * s <= k * 1000)
        o = {'trace': traces[side]}
        dist = side * s[rng]
        flux = projw[rng]
        nan_frac = float(np.mean(~np.isfinite(flux)))
        gv = projw[gap]
        gv = gv[np.isfinite(gv)]
        noise = 1.4826 * np.median(np.abs(gv - np.median(gv))) if gv.size > 20 else np.nan
        strong = (dist >= k * 420) & (dist <= k * 700)
        level = np.nanmedian(flux[strong]) if np.isfinite(flux[strong]).any() else np.nan
        snr = float(level / noise) if (np.isfinite(noise) and noise > 0 and np.isfinite(level)) else 0.0
        o['snr'] = snr
        # saturation: raw pixels in the gate of this order at the frame's maximum level
        g_ = np.abs(t) <= gate
        raw = st[np.ix_(g_, rng)]
        o['saturated'] = bool(np.isfinite(raw).any() and np.nanmax(raw) >= sat_level)
        if nan_frac > 0.5:
            o['status'] = 'outside frame'
        elif snr < 5:
            o['status'] = 'weak'
        else:
            o['status'] = 'ok'
        order = np.argsort(dist)
        o['dist'] = dist[order]
        o['flux'] = flux[order]
        orders[side] = o

    # scale: Balmer lines of the strongest order (if wanted and found)
    k_used, k_source, balmer = k, 'Settings', None
    good = [sd for sd in (+1, -1) if orders[sd]['status'] == 'ok' and not orders[sd]['saturated']]
    if use_balmer and good:
        sd = max(good, key=lambda q: orders[q]['snr'])
        o = orders[sd]
        res = balmer_scale(o['dist'], np.nan_to_num(o['flux']), k)
        if res is not None:
            k_used, k_source, balmer = res[0], f"Balmer lines of this star (m={sd:+d}, {res[1]} lines, rms {res[2]:.2f} nm)", res
    for sd, o in orders.items():
        o['lam'] = o['dist'] / k_used
        if o['status'] != 'outside frame' and np.isfinite(o['flux']).sum() > 20:
            o['norm'], o['cont'] = normalise(o['flux'], k_used)
            o['lines'] = (identify(find_dips(o['lam'], o['norm'], k_used, cont=o['cont']))
                          if o['status'] == 'ok' and o['snr'] >= 8 and not o['saturated'] else [])
        else:
            o['norm'] = np.full(len(o['dist']), np.nan)
            o['cont'] = o['norm']
            o['lines'] = []
    return {'x0': x0 + cx1, 'y0': y0 + cy1, 'peak': peak, 'zero_saturated': peak >= sat_level,
            'dead_checkerboard': dead is not None, 'sat_level': sat_level, 'angle': angle, 'tilt_auto': bool(tilt_ok),
            'k': k_used, 'k_settings': k, 'k_source': k_source, 'balmer': balmer, 'gate': gate, 'weighted': bool(weighted),
            's': s, 'proj': proj, 'orders': orders}


# --------------------------------------------------------------------------- export
def write_csv(path, res, meta):
    """Signal against pixel distance and wavelength for each order present, with '#' header
    lines (file, star, coordinates, catalogue ID, tilt, scale, lines found)."""
    lines = ["# Calibra slitless grating spectrum"]
    for kk in ('file', 'date_obs', 'exptime', 'filter', 'star', 'catalogue_id', 'ra_deg', 'dec_deg', 'catalogue_mags',
               'classification'):
        if meta.get(kk) not in (None, ''):
            lines.append(f"# {kk}: {meta[kk]}")
    lines.append(f"# zero_order_xy (0-based px): {res['x0']:.2f}, {res['y0']:.2f}; peak {res['peak']:.0f} ADU")
    lines.append(f"# tilt_deg (from +y towards +x): {res['angle']:.2f} ({'fitted' if res['tilt_auto'] else 'Settings'})")
    lines.append(f"# scale: lambda_nm = pixel_from_m0 / {res['k']:.4f} ({res['k_source']}); gate +-{res['gate']} px")
    if res.get('deblended'):
        lines.append(f"# extraction: deblended (field model of the catalogue stars; main order m={res['side']:+d}); "
                     f"rows with another first order within 4 px: {100 * res.get('blend_frac', 0):.0f} % of 420-700 nm "
                     f"(column 'blended'); {res.get('field_note', '')}")
    elif res.get('weighted'):
        lines.append("# extraction: profile-weighted within +-20 px of the trace (v5.17)")
    for sd, o in res['orders'].items():
        lines.append(f"# order m={sd:+d}: {o['status']}{' (saturated)' if o.get('saturated') else ''}, SNR {o['snr']:.0f}" +
                     (", lines: " + "; ".join(f"{l['label'] or '?'} {l['nm']:.1f} nm (depth {l['depth']:.2f})"
                                               for l in o['lines']) if o['lines'] else ''))
    lines.append("# rows: order +1/-1 = first orders (pixel_from_m0 >= 0); order 'projection' = whole cut, "
                 "signed pixel distance (m=+1 side positive)")
    lines.append("# signal_adu: sky-subtracted signal across the spectrum (not flux-calibrated); normalised = signal / running-median continuum")
    with open(path, 'w', newline='', encoding='utf-8') as f:
        for l in lines:
            f.write(l + "\n")
        f.write("order,pixel_from_m0,wavelength_nm,signal_adu,normalised,blended\n")
        for sd, o in res['orders'].items():
            if o['status'] == 'outside frame':
                continue
            bl = o.get('blend')
            for q, (d, l, fl, nr) in enumerate(zip(o['dist'], o['lam'], o['flux'], o['norm'])):
                b = '' if bl is None else str(int(bool(bl[q])))
                f.write(f"{sd:+d},{d:.0f},{l:.2f},{'' if not np.isfinite(fl) else f'{fl:.1f}'},"
                        f"{'' if not np.isfinite(nr) else f'{nr:.4f}'},{b}\n")
        # the whole cut (both sides, m=0 in the middle; signed pixel distance, no wavelength)
        for d, fl in zip(res['s'], res['proj']):
            f.write(f"projection,{d:.0f},,{'' if not np.isfinite(fl) else f'{fl:.1f}'},,\n")
