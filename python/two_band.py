"""
Two-band transformation of light curves (v5.8).

Light Curves transforms a band with ONE assumed target colour. For very red or strongly
changing stars (Miras: V-R 2..4) that colour must come from the observations themselves.
This module takes two calibrated light-curve CSVs of the same target in two bands
(B+V, V+R or V+I), pairs the points in time and solves, for every point, for the target's
colour and the transformed magnitudes in both bands.

Model (as in Light Curves, time_series.py): with an ensemble of comparison stars

    X = b + T_X * C,        b = a - T_X * cbar

    a     untransformed magnitude (the run's transformation term removed again)
    cbar  mean colour (pair colour, e.g. V-R) of the run's ensemble stars
    T_X   band coefficient of X for the colour C of the pair (Tb_bv, Tv_bv, Tv_vr, Tr_vr, ...)

For the pair X1 - X2 = C:
    C  = (b1 - b2) / (1 - T1 + T2)
    X1 = b1 + T1 * C,  X2 = b2 + T2 * C
The partner value of a point is the weighted mean of the other band's points within
`window` days (default 0.5 d = the same night; Mira colours change over weeks).
"""
import csv
import os
import re

import numpy as np

PAIRS = {('B', 'V'): ('Tb_bv', 'Tv_bv', 'Tbv'),
         ('V', 'R'): ('Tv_vr', 'Tr_vr', 'Tvr'),
         ('V', 'I'): ('Tv_vi', 'Ti_vi', 'Tvi')}


def _f(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def read_lc(path):
    """Calibrated light-curve CSV written by Light Curves (v5.6.1+ '#' header).
    Returns {'path', 'meta', 'band', 'stars': [..], 'rows': [..]} (rows with a finite mag only)."""
    meta, stars, lines = {}, [], []
    with open(path, newline='', encoding='utf-8', errors='replace') as f:
        for ln in f:
            if ln.startswith('#'):
                s = ln[1:].strip()
                if s.startswith('star:'):
                    p = [x.strip() for x in s[5:].split(',')]
                    if len(p) >= 15:
                        stars.append({'role': p[0], 'name': p[1], 'mag_used': _f(p[4]), 'source': p[5],
                                      'colour_used': _f(p[6]),
                                      'cat': {b: _f(p[8 + i]) for i, b in enumerate('UBVRI')}})
                elif 'filter=' in s and not s.startswith('star_columns'):
                    for k, v in re.findall(r'(\w+)=([^,]*)', s):
                        meta[k] = v.strip()
            else:
                lines.append(ln)
    rows = []
    for r in csv.DictReader(lines):
        if str(r.get('upper_limit', '')).lower() in ('true', '1', 'yes'):
            continue
        if str(r.get('lc_mode', 'calibrated') or 'calibrated') != 'calibrated':
            continue
        m, e, t = _f(r.get('mag')), _f(r.get('mag_err')), _f(r.get('hjd'))
        if np.isfinite(m) and np.isfinite(t):
            r = dict(r)
            r.update(mag=m, mag_err=e if np.isfinite(e) and e > 0 else 0.05, hjd=t,
                     airmass=_f(r.get('airmass')), check_mag=_f(r.get('check_mag')))
            rows.append(r)
    band = (meta.get('filter') or '').upper()
    if meta.get('mode', 'calibrated') != 'calibrated':
        raise ValueError(f"{os.path.basename(path)}: mode '{meta.get('mode')}' - a calibrated light curve is needed")
    return {'path': path, 'meta': meta, 'band': band, 'stars': stars, 'rows': rows}


def order_pair(b1, b2):
    """(blue band, red band) of a supported pair, or None."""
    for p in PAIRS:
        if {b1, b2} == set(p):
            return p
    return None


def coefficients(stored, pair):
    """Band coefficients (T1, T2) of a pair from a setup's stored coefficients {name: value};
    a missing band coefficient is derived from the colour coefficient Tc = 1/(1 - T1 + T2).
    Returns (T1, T2, note) - values None if not available."""
    n1, n2, nc = PAIRS[pair]
    t1, t2, tc = stored.get(n1), stored.get(n2), stored.get(nc)
    note = []
    if t1 is None and t2 is not None and tc:
        t1 = 1.0 + t2 - 1.0 / tc
        note.append(f"{n1} = 1 + {n2} - 1/{nc} = {t1:+.4f} (derived)")
    if t2 is None and t1 is not None and tc:
        t2 = t1 - 1.0 + 1.0 / tc
        note.append(f"{n2} = {n1} - 1 + 1/{nc} = {t2:+.4f} (derived)")
    return t1, t2, "; ".join(note)


def setup_coefficients(setup_name):
    """{name: value} of the transformation coefficients stored in an instrument setup."""
    if not setup_name:
        return {}
    from python import instruments as inst
    s = inst.load(setup_name) or {}
    return {k: float(v['value']) for k, v in ((s.get('transforms') or {}).get('coeffs') or {}).items()}


def star_colour(name, lc_a, lc_b, pair, role=None):
    """Pair colour (e.g. V-R) of a comparison star: from the values used in the two runs
    (same star name in both files), else from the reference catalogue columns."""
    def find(lc):
        for s in lc['stars']:
            if s['name'] == name and (role is None or s['role'] == role):
                return s
        return None
    sa, sb = find(lc_a), find(lc_b)
    by = {lc_a['band']: sa, lc_b['band']: sb}
    s1, s2 = by.get(pair[0]), by.get(pair[1])
    if s1 and s2 and np.isfinite(s1['mag_used']) and np.isfinite(s2['mag_used']):
        return s1['mag_used'] - s2['mag_used'], 'used'
    s = sa or sb
    if s:
        c = s['cat'][pair[0]] - s['cat'][pair[1]]
        if np.isfinite(c):
            return c, 'catalogue'
    return np.nan, None


def ensemble_colour(lc, other, pair):
    """Mean pair colour of the ensemble of `lc`, the mean colour the run itself used (for
    removing its transformation term) and notes."""
    cs, used, src = [], [], []
    for s in lc['stars']:
        if s['role'] != 'ensemble':
            continue
        c, how = star_colour(s['name'], lc, other, pair, role='ensemble')
        if np.isfinite(c):
            cs.append(c); src.append(how)
        if np.isfinite(s['colour_used']):
            used.append(s['colour_used'])
    return (float(np.mean(cs)) if cs else np.nan, float(np.mean(used)) if used else 0.0,
            f"{len(cs)} stars ({src.count('used')} from the values used, {src.count('catalogue')} from the catalogue)")


def untransformed(lc):
    """Magnitudes with the run's own transformation term removed:
    a = mag - T_used * (target colour assumed - mean colour of the ensemble used)."""
    m = lc['meta']
    T = _f(m.get('coefficient')) if str(m.get('transformation', 'NO')).upper() == 'YES' else 0.0
    T = T if np.isfinite(T) else 0.0
    tc = _f(m.get('target_colour'))
    tc = tc if np.isfinite(tc) else 0.0
    used = [s['colour_used'] for s in lc['stars'] if s['role'] == 'ensemble' and np.isfinite(s['colour_used'])]
    cbar_used = float(np.mean(used)) if used else 0.0
    corr = T * (tc - cbar_used)
    return corr, T


def _partner(t, rows, b_of, window):
    """Weighted mean of b over the rows within window days of t: (b, err, n, dt)."""
    sel = [r for r in rows if abs(r['hjd'] - t) <= window]
    if not sel:
        return np.nan, np.nan, 0, np.nan
    w = np.array([1.0 / r['mag_err'] ** 2 for r in sel])
    b = np.array([b_of(r) for r in sel])
    tm = np.array([r['hjd'] for r in sel])
    bm = float(np.sum(w * b) / np.sum(w))
    err = float(1.0 / np.sqrt(np.sum(w)))
    if len(sel) > 2:                                   # scatter of the night, if larger
        err = max(err, float(np.std(b, ddof=1) / np.sqrt(len(sel))))
    return bm, err, len(sel), float(np.sum(w * tm) / np.sum(w) - t)


def solve(lc_a, lc_b, T=None, window=0.5, setup=None):
    """Two-band transformation of two calibrated light curves of one target.
    T: (T1, T2) for the pair (blue, red), or None -> from the instrument setup `setup`.
    Returns {'pair', 'T', 'note', 'bands': {band: {'rows': [...], 'n_in', 'n_out', 'cbar', ...}}}."""
    pair = order_pair(lc_a['band'], lc_b['band'])
    if pair is None:
        raise ValueError(f"bands {lc_a['band']} + {lc_b['band']}: supported are B+V, V+R and V+I")
    by = {lc_a['band']: lc_a, lc_b['band']: lc_b}
    l1, l2 = by[pair[0]], by[pair[1]]
    note = ""
    if T is None:
        t1, t2, note = coefficients(setup_coefficients(setup), pair)
        if t1 is None or t2 is None:
            n1, n2, nc = PAIRS[pair]
            raise ValueError(f"coefficients {n1} and {n2} (or one of them and {nc}) are not in instrument setup "
                             f"'{setup}' - determine them (Analysis & Calib > Transformation Coefficients) or enter them")
        T = (t1, t2)
    T1, T2 = float(T[0]), float(T[1])
    D = 1.0 - T1 + T2
    info = {}
    for lc, other, Tx in ((l1, l2, T1), (l2, l1, T2)):
        cbar, cbar_used, how = ensemble_colour(lc, other, pair)
        if not np.isfinite(cbar):
            raise ValueError(f"{lc['band']}: no {pair[0]}-{pair[1]} colour for the comparison stars")
        corr, Tused = untransformed(lc)
        chk = next((s for s in lc['stars'] if s['role'] == 'check'), None)
        c_chk = star_colour(chk['name'], lc, other, pair, role='check')[0] if chk else np.nan
        info[lc['band']] = {'lc': lc, 'T': Tx, 'cbar': cbar, 'cbar_used': cbar_used, 'cbar_note': how,
                            'corr': corr, 'T_used': Tused,
                            'check': chk, 'check_colour': c_chk}

    def b_of(band):
        d = info[band]
        return lambda r: (r['mag'] - d['corr']) - d['T'] * d['cbar']

    out = {'pair': pair, 'T': (T1, T2), 'note': note, 'window': window, 'bands': {}}
    for me, oth, sign in ((pair[0], pair[1], 1), (pair[1], pair[0], -1)):
        d, rows_o = info[me], info[oth]['lc']['rows']
        res, n_out = [], 0
        for r in d['lc']['rows']:
            b_me, s_me = b_of(me)(r), r['mag_err']
            b_o, s_o, n_o, dt = _partner(r['hjd'], rows_o, b_of(oth), window)
            if not np.isfinite(b_o):
                n_out += 1
                continue
            b1, b2 = (b_me, b_o) if sign > 0 else (b_o, b_me)
            C = (b1 - b2) / D
            sC = np.hypot(s_me, s_o) / abs(D)
            X = b_me + d['T'] * C
            # dX/db_me = 1 + sign*T/D, dX/db_o = -sign*T/D
            sX = np.hypot((1 + sign * d['T'] / D) * s_me, d['T'] / D * s_o)
            # error of the run includes the zero point; keep the larger of the two
            sX = max(sX, s_me)
            k = r.get('check_mag', np.nan)
            if np.isfinite(k) and np.isfinite(d['check_colour']):
                cu = d['check']['colour_used'] if np.isfinite(d['check']['colour_used']) else 0.0
                k = (k - d['T_used'] * (cu - d['cbar_used'])            # the run's own term removed
                     + d['T'] * (d['check_colour'] - d['cbar']))
            else:
                k = np.nan
            row = {kk: r.get(kk) for kk in ('file', 'date_ut', 'ut_mid', 'hjd', 'airmass', 'exptime', 'n_frames', 'snr', 'fwhm')
                   if r.get(kk) not in (None, '')}
            row.update({'mag': X, 'mag_err': sX, 'mag_untransformed': r['mag'] - d['corr'],
                        'transformation': X - (r['mag'] - d['corr']),
                        f'{pair[0]}-{pair[1]}': C, 'colour_err': sC, 'partner_n': n_o, 'partner_dt_d': dt,
                        'check_mag': k})
            res.append(row)
        out['bands'][me] = {'rows': res, 'n_in': len(d['lc']['rows']), 'n_out': n_out, 'T': d['T'],
                            'cbar': d['cbar'], 'cbar_note': d['cbar_note'], 'T_used': d['T_used'],
                            'meta': d['lc']['meta'], 'stars': d['lc']['stars'], 'path': d['lc']['path']}
    return out


def summary_lines(res):
    p = res['pair']
    cn = f"{p[0]}-{p[1]}"
    n1, n2, _ = PAIRS[p]
    L = [f"Two-band transformation {p[0]} + {p[1]}: {n1} = {res['T'][0]:+.4f}, {n2} = {res['T'][1]:+.4f}"
         + (f"  ({res['note']})" if res['note'] else ""), f"Pairing window: +-{res['window']:g} d"]
    for b in p:
        d = res['bands'][b]
        L.append(f"  {b}: {len(d['rows'])} of {d['n_in']} points transformed ({d['n_out']} without a {p[1] if b == p[0] else p[0]} "
                 f"point within the window); ensemble mean {cn} = {d['cbar']:.3f} [{d['cbar_note']}]")
        if d['rows']:
            tr = np.array([r['transformation'] for r in d['rows']])
            cc = np.array([r[cn] for r in d['rows']])
            L.append(f"     target {cn} {np.min(cc):.2f} .. {np.max(cc):.2f} (median {np.median(cc):.2f}); "
                     f"transformation {np.min(tr):+.3f} .. {np.max(tr):+.3f} mag")
            if d['T_used']:
                L.append(f"     (the run's own transformation, coefficient {d['T_used']:+.4f}, was removed first)")
    rng = [c for b in p for c in [res['bands'][b]['cbar']]]
    allc = [r[cn] for b in p for r in res['bands'][b]['rows']]
    if allc and np.median(allc) - max(rng) > 1.5:
        L.append(f"  NOTE: the target is {np.median(allc) - max(rng):.1f} mag redder in {cn} than the comparison stars - "
                 f"the transformation is an extrapolation; the coefficients' colour range and red comparison stars matter.")
    return L


def write(res, out_dir, target):
    """CSV per band (light_curve_<target>_<band>_2band_<night>.csv, '#' header with the
    coefficients). Returns {band: path}."""
    from python.time_series import date_label
    p = res['pair']
    cn = f"{p[0]}-{p[1]}"
    safe = re.sub(r'[^A-Za-z0-9_.+-]+', '_', target).strip('_') or 'target'
    paths_ = {}
    for b in p:
        d = res['bands'][b]
        if not d['rows']:
            continue
        night = date_label([r['hjd'] - 0.0 for r in d['rows']]) if d['rows'] else 'nodate'
        fn = os.path.join(out_dir, f"light_curve_{safe}_{b}_2band_{night}.csv")
        m = d['meta']
        cols = []
        for r in d['rows']:
            for k in r:
                if k not in cols:
                    cols.append(k)
        with open(fn, 'w', newline='', encoding='utf-8') as f:
            f.write(f"# Calibra two-band transformation ({cn}) - {target} - band {b} - from {os.path.basename(d['path'])}\n")
            f.write("# " + ", ".join([f"target={m.get('target', target)}", f"target_ra={m.get('target_ra', '')}",
                                      f"target_dec={m.get('target_dec', '')}", f"filter={b}", "mode=calibrated",
                                      f"target_colour=two-band ({cn} per point)", "transformation=YES",
                                      f"coefficient={d['T']:.4f}", f"chart={m.get('chart', '')}",
                                      f"reference_catalogue={m.get('reference_catalogue', '')}"]) + "\n")
            f.write(f"# coefficients: {PAIRS[p][0]}={res['T'][0]:+.4f}, {PAIRS[p][1]}={res['T'][1]:+.4f}"
                    + (f" ({res['note']})" if res['note'] else "") + f"; ensemble mean {cn} = {d['cbar']:.4f}; "
                    f"pairing window {res['window']:g} d\n")
            w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
            w.writeheader()
            w.writerows(d['rows'])
        paths_[b] = fn
    return paths_
