"""
Transformation coefficients U B V R I (+ L -> V) from a standard field (v5.5, step C of the
UBVRI plan).

Input: the pipeline result lists of one field, one per band (best: the combined lists of
several frames, see multiframe.py), and a reference catalogue with standard magnitudes
(Landolt, Stetson standard fields; for L -> V also any catalogue with V and B-V).

Equations (AAVSO conventions, as in the Transform Generator / color_calibration.py):
  band coefficients       X - x0 = T_x * C_X + Z_x     (x0 = instrumental magnitude corrected
                                                        for extinction: x - k_X * airmass)
      T_u: C = U-B    T_b, T_v: C = B-V    T_r: C = V-R    T_i: C = V-I
      T_l (luminance to V):  V - l0 = T_l * (B-V) + Z_l
  colour coefficients     (x0 - y0) = (X - Y) / T_xy + const   ->  T_xy = 1 / slope
      T_ub, T_bv, T_vr, T_ri, T_vi
References: AAVSO CCD Photometry Guide (transformation chapter) and the AAVSO Transform Generator;
Henden & Kaitchuck, Astronomical Photometry (1982); extinction k * airmass: Hardie 1962, in
Astronomical Techniques (ed. Hiltner), ch. 8; standards Landolt 1992 (AJ 104, 340), 2009 (AJ 137,
4186), Stetson 2000 (PASP 112, 925).
Weighted robust straight-line fits (color_calibration.perform_robust_fit). Stored per
instrument setup (setup['transforms']) and as a JSON file in <user folder>/output/transforms.
"""
import csv
import json
import os
import time

import numpy as np

from python import paths

BAND_COLOUR = {'U': ('U', 'B'), 'B': ('B', 'V'), 'V': ('B', 'V'), 'R': ('V', 'R'), 'I': ('V', 'I'), 'L': ('B', 'V')}
STANDARD_OF = {'L': 'V'}                         # standard magnitude a band is transformed to
COLOUR_PAIRS = (('U', 'B'), ('B', 'V'), ('V', 'R'), ('R', 'I'), ('V', 'I'))
BAND_COEFF = {'U': 'Tu_ub', 'B': 'Tb_bv', 'V': 'Tv_bv', 'R': 'Tr_vr', 'I': 'Ti_vi', 'L': 'Tl_bv'}
COLOUR_COEFF = {('U', 'B'): 'Tub', ('B', 'V'): 'Tbv', ('V', 'R'): 'Tvr', ('R', 'I'): 'Tri', ('V', 'I'): 'Tvi'}
COLOUR_NAME = {'U': 'U-B', 'B': 'B-V', 'V': 'B-V', 'R': 'V-R', 'I': 'V-I', 'L': 'B-V'}
KEYS = {'U': 'U_mag', 'B': 'B_mag', 'V': 'V_mag', 'R': 'R_mag', 'I': 'I_mag'}


def _f(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_list(path, k=0.0, min_snr=20.0, peak_limit=None):
    """Usable measurements of a pipeline / combined CSV: [{ra, dec, m0, e}] with m0 = mag_inst
    - k * airmass; saturated, blended, low-S/N and over-peak stars left out."""
    out = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            if str(r.get('saturated', '')).lower() in ('yes', 'true', '1'):
                continue
            if str(r.get('blended', '')).lower() in ('yes', 'true', '1'):
                continue
            ra, dec, m, e = _f(r.get('ra_deg')), _f(r.get('dec_deg')), _f(r.get('mag_inst')), _f(r.get('mag_inst_err'))
            snr, peak, X = _f(r.get('snr')), _f(r.get('peak_raw')), _f(r.get('airmass'))
            if not (np.isfinite(ra) and np.isfinite(dec) and np.isfinite(m)):
                continue
            if np.isfinite(snr) and snr < min_snr:
                continue
            if peak_limit and np.isfinite(peak) and peak > peak_limit:
                continue
            e = e if np.isfinite(e) and e > 0 else (1.0857 / snr if np.isfinite(snr) and snr > 0 else 0.02)
            out.append({'ra': ra, 'dec': dec, 'm0': m - k * (X if np.isfinite(X) else 1.0), 'e': e})
    return out


def match_standards(lists, standards, tol_arcsec=2.0):
    """For every standard star, the measured m0/e per band (nearest within tol)."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    if not standards:
        return []
    cs = SkyCoord([s['ra_deg'] for s in standards] * u.deg, [s['dec_deg'] for s in standards] * u.deg)
    rows = [{'std': s, 'meas': {}} for s in standards]
    for band, ms in lists.items():
        if not ms:
            continue
        cm = SkyCoord([m['ra'] for m in ms] * u.deg, [m['dec'] for m in ms] * u.deg)
        idx, d2d, _ = cs.match_to_catalog_sky(cm)
        # v5.29: one-to-one - a measurement close to two standards (a close pair) goes to the closer
        # one only; before, both standards got the same measurement
        best = {}
        for i, (j, d) in enumerate(zip(idx, d2d.arcsec)):
            if d < tol_arcsec and (j not in best or d < best[j][1]):
                best[j] = (i, d)
        for j, (i, _d) in best.items():
            rows[i]['meas'][band] = ms[j]
    return [r for r in rows if r['meas']]


def _std_mag(s, band):
    return _f(s.get(KEYS.get(STANDARD_OF.get(band, band), 'V_mag')))


def _fit(x, y, sig, min_n, min_range):
    from python.color_calibration import perform_robust_fit
    x, y, sig = np.asarray(x, float), np.asarray(y, float), np.asarray(sig, float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(sig)
    x, y, sig = x[ok], y[ok], sig[ok]
    if x.size < min_n:
        return None, f"only {x.size} standard stars (need {min_n})"
    if np.ptp(x) < min_range:
        return None, f"colour range {np.ptp(x):.2f} mag too small (need {min_range})"
    fit, keep, std, _, _ = perform_robust_fit(x, y, sigma_clip=3.0, sig=sig)
    return {'fit': fit, 'keep': keep, 'rms': std, 'x': x, 'y': y, 'sig': sig}, None


def fit_transforms(matched, cat_error=0.01, min_n=5, min_range=0.3, bands=None):
    """All coefficients that the available bands allow. Returns {name: {...}} incl. failures.
    v5.5.4: bands = the bands supplied (also those in which no standard star was measured -
    they get a 'not determined' entry instead of being left out silently)."""
    out = {}
    bands = sorted(set(bands or []) | {b for r in matched for b in r['meas']})
    for band in bands:                                   # band coefficients
        c1, c2 = BAND_COLOUR[band]
        x, y, sig = [], [], []
        for r in matched:
            m = r['meas'].get(band)
            X = _std_mag(r['std'], band)
            C = _f(r['std'].get(KEYS[c1])) - _f(r['std'].get(KEYS[c2]))
            if m is None or not np.isfinite(X) or not np.isfinite(C):
                continue
            x.append(C); y.append(X - m['m0']); sig.append(np.hypot(m['e'], cat_error))
        name = BAND_COEFF[band]
        res, why = _fit(x, y, sig, min_n, min_range)
        if res is None:
            out[name] = {'ok': False, 'why': why, 'band': band}
            continue
        f = res['fit']
        out[name] = {'ok': True, 'value': f.slope, 'err': f.stderr, 'zp': f.intercept, 'zp_err': f.intercept_stderr,
                     'n': int(res['keep'].sum()), 'n_all': int(len(x)), 'rms': res['rms'],
                     'range': [float(np.min(res['x'])), float(np.max(res['x']))], 'band': band,
                     'colour': COLOUR_NAME[band], 'kind': 'band',
                     'data': {'x': res['x'].tolist(), 'y': res['y'].tolist(), 'keep': res['keep'].tolist()}}
    for (b1, b2) in COLOUR_PAIRS:                        # colour coefficients
        if b1 not in bands or b2 not in bands:
            continue
        x, y, sig = [], [], []
        for r in matched:
            m1, m2 = r['meas'].get(b1), r['meas'].get(b2)
            C = _f(r['std'].get(KEYS[b1])) - _f(r['std'].get(KEYS[b2]))
            if m1 is None or m2 is None or not np.isfinite(C):
                continue
            x.append(C); y.append(m1['m0'] - m2['m0']); sig.append(np.sqrt(m1['e'] ** 2 + m2['e'] ** 2 + 2 * cat_error ** 2))
        name = COLOUR_COEFF[(b1, b2)]
        res, why = _fit(x, y, sig, min_n, min_range)
        if res is None:
            out[name] = {'ok': False, 'why': why}
            continue
        f = res['fit']
        if abs(f.slope) < 1e-3:
            out[name] = {'ok': False, 'why': 'slope ~ 0'}
            continue
        out[name] = {'ok': True, 'value': 1.0 / f.slope, 'err': f.stderr / f.slope ** 2, 'zp': f.intercept,
                     'zp_err': f.intercept_stderr, 'n': int(res['keep'].sum()), 'n_all': int(len(x)), 'rms': res['rms'],
                     'range': [float(np.min(res['x'])), float(np.max(res['x']))], 'colour': f"{b1}-{b2}",
                     'kind': 'colour', 'data': {'x': res['x'].tolist(), 'y': res['y'].tolist(), 'keep': res['keep'].tolist()}}
    return out


def compute(lists, catalog_name, center_ra, center_dec, radius_arcmin, k=None, min_snr=20.0, tol_arcsec=2.0,
            peak_limit=None, cat_error=None, min_n=5, min_range=0.3, exclude_variables=True, verbose=False):
    """
    lists: {band: csv path} (bands 'U','B','V','R','I','L'). Returns a result dict:
    {'coeffs': {...}, 'n_standards', 'catalog', 'field', 'files', 'date', 'k'}.
    """
    from python.calibration import fetch_online_catalog, mark_variable_stars
    k = k or {}
    meas = {b: load_list(p, k.get(b, 0.0), min_snr=min_snr, peak_limit=peak_limit) for b, p in lists.items() if p}
    stds = fetch_online_catalog(center_ra, center_dec, radius_arcmin, catalog_name, verbose=verbose) or []
    if exclude_variables and stds:
        try:
            mark_variable_stars(stds, center_ra, center_dec, radius_arcmin, verbose=False)
        except Exception:
            pass
        stds = [s for s in stds if not s.get('is_variable')]
    source = stds[0].get('cat_source', '') if stds else ''
    if cat_error is None:
        cat_error = 0.01 if any(w in str(catalog_name).upper() for w in ('LANDOLT', 'STETSON')) else 0.03
    matched = match_standards(meas, stds, tol_arcsec)
    coeffs = fit_transforms(matched, cat_error=cat_error, min_n=min_n, min_range=min_range, bands=list(meas))
    # v5.5.4: say why a band failed - how many stars of the list pass the S/N limit, how many
    # standards of the catalogue have a value in that band
    for name, c in coeffs.items():
        if c.get('ok') or not c.get('band'):
            continue
        b = c['band']
        n_std = sum(1 for s in stds if np.isfinite(_std_mag(s, b)))
        n_hit = sum(1 for r in matched if b in r['meas'])
        c['why'] += (f" - {len(meas.get(b, []))} stars of the {b} list have S/N >= {min_snr:g}, {n_hit} of them are "
                     f"among the {n_std} standards with a {STANDARD_OF.get(b, b)} value"
                     + ("; lower 'min. S/N' or take longer / more exposures" if n_hit < min_n else ""))
    return {'coeffs': coeffs, 'n_standards': len(stds), 'n_matched': len(matched), 'catalog': catalog_name,
            'cat_source': source, 'field': {'ra': center_ra, 'dec': center_dec, 'radius': radius_arcmin},
            'files': dict(lists), 'n_measured': {b: len(v) for b, v in meas.items()}, 'k': dict(k),
            'date': time.strftime('%Y-%m-%d %H:%M'), 'min_snr': min_snr, 'cat_error': cat_error}


def summary_lines(result):
    lines = [f"Standards: {result['n_standards']} in the catalogue ({result['catalog']}, {result.get('cat_source', '')}), "
             f"{result['n_matched']} measured. Stars per list: "
             + ", ".join(f"{b} {n}" for b, n in result['n_measured'].items())]
    order = ['Tv_bv', 'Tb_bv', 'Tu_ub', 'Tr_vr', 'Ti_vi', 'Tl_bv', 'Tbv', 'Tub', 'Tvr', 'Tri', 'Tvi']
    for name in order + [n for n in result['coeffs'] if n not in order]:
        c = result['coeffs'].get(name)
        if not c:
            continue
        if c['ok']:
            lines.append(f"  {name:6s} = {c['value']:+.4f} ± {c['err']:.4f}   (N = {c['n']}/{c['n_all']}, rms {c['rms']:.3f}, "
                         f"{c['colour']} {c['range'][0]:+.2f} .. {c['range'][1]:+.2f})")
        else:
            lines.append(f"  {name:6s}   not determined: {c['why']}")
    cf = result['coeffs']
    if all(cf.get(n, {}).get('ok') for n in ('Tbv', 'Tb_bv', 'Tv_bv')):
        pred = 1.0 / (1.0 - cf['Tb_bv']['value'] + cf['Tv_bv']['value'])
        err = np.hypot(cf['Tbv']['err'], pred ** 2 * np.hypot(cf['Tb_bv']['err'], cf['Tv_bv']['err']))
        dev = (cf['Tbv']['value'] - pred) / err if err > 0 else 0.0
        lines.append(f"  Check: Tbv = {cf['Tbv']['value']:.4f}, 1/(1 - Tb_bv + Tv_bv) = {pred:.4f}  ({dev:+.1f} sigma)"
                     + ("  - consistent" if abs(dev) <= 2 else "  - NOT consistent: Tb_bv/Tv_bv poorly determined "
                                                              "(more standards / wider colour range / more frames)"))
    return lines


def plot(result, fig):
    """One panel per determined coefficient (data, fit, rejected points)."""
    ok = [(n, c) for n, c in result['coeffs'].items() if c.get('ok')]
    fig.clear()
    if not ok:
        ax = fig.add_subplot(111)
        ax.text(0.5, 0.5, "No coefficient determined", ha='center', va='center', transform=ax.transAxes)
        return fig
    ncol = min(3, len(ok))
    nrow = int(np.ceil(len(ok) / ncol))
    for i, (name, c) in enumerate(ok):
        ax = fig.add_subplot(nrow, ncol, i + 1)
        x, y, keep = np.array(c['data']['x']), np.array(c['data']['y']), np.array(c['data']['keep'], bool)
        ax.plot(x[keep], y[keep], 'o', ms=3, color='#1f77b4')
        ax.plot(x[~keep], y[~keep], 'x', ms=4, color='#d62728')
        xx = np.linspace(x.min(), x.max(), 10)
        slope = c['value'] if c['kind'] == 'band' else 1.0 / c['value']
        ax.plot(xx, c['zp'] + slope * xx, '-', color='k', lw=1)
        band = c.get('band', '')
        ylab = (f"{STANDARD_OF.get(band, band)} - {band.lower()}0" if c['kind'] == 'band'
                else f"({c['colour'].lower().replace('-', ' - ')})0")
        ax.set_xlabel(c['colour'] if c['kind'] == 'band' else f"{c['colour']} (standard)", fontsize=8)
        ax.set_ylabel(ylab, fontsize=8)
        ax.set_title(f"{name} = {c['value']:+.3f} ± {c['err']:.3f} (N={c['n']})", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def compact(result):
    """What is stored in the instrument setup: values, errors, N, ranges, provenance."""
    return {'date': result['date'], 'catalog': result['catalog'], 'field': result['field'],
            'files': result['files'], 'coeffs': {n: {k: c[k] for k in ('value', 'err', 'n', 'rms', 'range', 'colour')}
                                                 for n, c in result['coeffs'].items() if c.get('ok')}}


def save_result(result, setup_name=None):
    """JSON in <user folder>/output/transforms; with setup_name also into that instrument setup
    (setup['transforms'][name] - coefficients of earlier fits that are not redetermined stay)."""
    d = paths.output('transforms')
    os.makedirs(d, exist_ok=True)
    tag = time.strftime('%Y-%m-%d_%H%M')
    p = os.path.join(d, f"transforms_{(setup_name or 'no_setup').replace(' ', '_')}_{tag}.json")
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=1, default=float)
    if setup_name:
        from python import instruments as inst
        s = inst.load(setup_name)
        if s is not None:
            cur = s.get('transforms') or {}
            new = compact(result)
            merged = dict(cur.get('coeffs', {}))
            merged.update(new['coeffs'])
            s['transforms'] = dict(new, coeffs=merged, history=(cur.get('history', []) + [p])[-10:])
            inst.save(s)
    return p


def setup_coeff(setup_name, band):
    """(coefficient value, colour index name) of a band from an instrument setup, or (None, colour)."""
    colour = COLOUR_NAME.get(str(band).upper(), 'B-V')
    if not setup_name:
        return None, colour
    from python import instruments as inst
    s = inst.load(setup_name)
    c = ((s or {}).get('transforms') or {}).get('coeffs', {}).get(BAND_COEFF.get(str(band).upper(), ''))
    return (float(c['value']) if c else None), colour


def colour_index(star, band):
    """Standard colour index of a reference star for a band (B-V for B/V/L, U-B, V-R, V-I)."""
    c1, c2 = BAND_COLOUR.get(str(band).upper(), ('B', 'V'))
    return _f(star.get(KEYS[c1])) - _f(star.get(KEYS[c2]))
