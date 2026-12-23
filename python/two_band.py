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
Transformation equations as in the AAVSO CCD Photometry Guide (transformation chapter) and the AAVSO
Transform Generator (v5.29: reference added).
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
        if str(r.get('lc_mode', 'calibrated') or 'calibrated') != 'calibrated':
            continue
        if str(r.get('upper_limit', '')).lower() in ('true', '1', 'yes'):
            # v5.9.2: upper limits ("fainter than") are kept - mag = the limit, no error; they are
            # transformed as limits but never used as colour partners
            lim, t = _f(r.get('mag_limit')), _f(r.get('hjd'))
            if not (np.isfinite(lim) and np.isfinite(t)):
                lim = _f(r.get('mag'))
            if np.isfinite(lim) and np.isfinite(t):
                r = dict(r)
                r.update(mag=lim, mag_err=np.nan, hjd=t, upper_limit=True, airmass=_f(r.get('airmass')),
                         check_mag=_f(r.get('check_mag')))
                rows.append(r)
            continue
        m, e, t = _f(r.get('mag')), _f(r.get('mag_err')), _f(r.get('hjd'))
        if np.isfinite(m) and np.isfinite(t):
            r = dict(r)
            r.update(mag=m, mag_err=e if np.isfinite(e) and e > 0 else 0.05, hjd=t, upper_limit=False,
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


def _time_index(rows):
    """v5.29: (order, sorted times) of rows for _partner."""
    ts = np.array([r['hjd'] for r in rows], float)
    order = np.argsort(ts, kind='stable')
    return order, ts[order]


def _partner(t, rows, b_of, window, index=None):
    """Weighted mean of b over the rows within window days of t: (b, err, n, dt).
    index (v5.29): _time_index(rows) - candidates by binary search instead of a scan of all rows (O(N^2) for
    two long light curves); the same rows in the same order, so the result is identical."""
    if index is None:
        sel = [r for r in rows if abs(r['hjd'] - t) <= window]
    else:
        order, tsorted = index
        eps = 1e-9 * (abs(t) + window + 1.0)            # the exact test below decides at the edges
        lo = int(np.searchsorted(tsorted, t - window - eps, 'left'))
        hi = int(np.searchsorted(tsorted, t + window + eps, 'right'))
        sel = [rows[i] for i in np.sort(order[lo:hi]) if abs(rows[i]['hjd'] - t) <= window]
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
        d = info[me]
        rows_o = [r for r in info[oth]['lc']['rows'] if not r.get('upper_limit')]   # limits are no partners
        res, n_out = [], 0
        idx_o = _time_index(rows_o)
        for r in d['lc']['rows']:
            b_me, s_me = b_of(me)(r), r['mag_err']
            b_o, s_o, n_o, dt = _partner(r['hjd'], rows_o, b_of(oth), window, idx_o)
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
            ul = bool(r.get('upper_limit'))
            if ul:
                # a fainter instrumental magnitude always gives a fainter transformed one (dX/db_me > 0),
                # so the transformed limit is a valid limit; colour and errors are not defined
                sX, sC = np.nan, np.nan
            k = r.get('check_mag', np.nan)
            if np.isfinite(k) and np.isfinite(d['check_colour']):
                cu = d['check']['colour_used'] if np.isfinite(d['check']['colour_used']) else 0.0
                k = (k - d['T_used'] * (cu - d['cbar_used'])            # the run's own term removed
                     + d['T'] * (d['check_colour'] - d['cbar']))
            else:
                k = np.nan
            # v5.29: comp_inst / check_inst kept - the AAVSO writer needs them for CMAG/KMAG with ONE
            # comparison star (since 5.28; they were dropped here, giving CMAG = KMAG = na)
            row = {kk: r.get(kk) for kk in ('file', 'date_ut', 'ut_mid', 'hjd', 'airmass', 'exptime', 'n_frames', 'snr', 'fwhm',
                                            'comp_inst', 'check_inst')
                   if r.get(kk) not in (None, '')}
            row.update({'mag': X, 'mag_err': sX, 'mag_untransformed': r['mag'] - d['corr'],
                        'transformation': X - (r['mag'] - d['corr']),
                        f'{pair[0]}-{pair[1]}': C, 'colour_err': sC, 'partner_n': n_o, 'partner_dt_d': dt,
                        'check_mag': k, 'upper_limit': ul, 'mag_limit': X if ul else np.nan})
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
        meas = [r for r in d['rows'] if not r.get('upper_limit')]
        n_ul = len(d['rows']) - len(meas)
        if n_ul:
            L.append(f"     {n_ul} upper limit(s) ('fainter than') transformed as limits")
        if meas:
            tr = np.array([r['transformation'] for r in meas])
            cc = np.array([r[cn] for r in meas])
            L.append(f"     target {cn} {np.min(cc):.2f} .. {np.max(cc):.2f} (median {np.median(cc):.2f}); "
                     f"transformation {np.min(tr):+.3f} .. {np.max(tr):+.3f} mag")
            if d['T_used']:
                L.append(f"     (the run's own transformation, coefficient {d['T_used']:+.4f}, was removed first)")
    rng = [c for b in p for c in [res['bands'][b]['cbar']]]
    allc = [r[cn] for b in p for r in res['bands'][b]['rows'] if not r.get('upper_limit')]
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
        fn = os.path.join(out_dir, f"light_curve_{safe}_{b}_2band_{p[0]}{p[1]}_{night}.csv")    # v5.9: pair in the name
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


def aavso_reports(res, out_dir, target, obs_code='na', version=''):
    """AAVSO Extended reports (TRANS=YES) of both bands of a two-band result (v5.9: moved here from the
    dialog). Returns {band: path}."""
    from python.time_series import save_aavso_report, date_label
    p = res['pair']
    cn = f"{p[0]}-{p[1]}"
    n1, n2, _ = PAIRS[p]
    safe = re.sub(r'[^A-Za-z0-9_.+-]+', '_', target).strip('_') or 'target'
    out = {}
    for band in p:
        d = res['bands'][band]
        if not d['rows']:
            continue
        ens = [s for s in d['stars'] if s['role'] == 'ensemble']
        chk = next((s for s in d['stars'] if s['role'] == 'check'), None)
        fn = os.path.join(out_dir, f"aavso_{safe}_{band}_2band_{p[0]}{p[1]}_{date_label([r['hjd'] for r in d['rows']])}.txt")
        save_aavso_report(d['rows'], fn, target, band, obs_code or "na",       # AAVSO codes B, V, R (= Rc), I (= Ic)
                          comp_name="ENSEMBLE" if len(ens) > 1 else (ens[0]['name'] if ens else "na"),
                          comp_mag="na",   # v5.28: one comparison star -> instrumental (row's comp_inst)
                          check_name=chk['name'] if chk else "na",
                          trans="YES", software_version=version,
                          comments=f"RefCat: {d['meta'].get('reference_catalogue', 'na')} | two-band transformation "
                                   f"{cn} ({n1}={res['T'][0]:+.3f} {n2}={res['T'][1]:+.3f})",
                          notes=f"Ensemble of {len(ens)}- " + " ".join(s['name'] for s in ens)
                                + f" | target {cn} from the same night",
                          chart=d['meta'].get('chart', 'na'))
        out[band] = fn
    return out


def plot(res, target, fig):
    """Both bands (transformed and untransformed) and the target colour into a matplotlib Figure."""
    fig.clear()
    p = res['pair']
    cn = f"{p[0]}-{p[1]}"
    ax = fig.add_subplot(211)
    ax2 = fig.add_subplot(212, sharex=ax)
    cols = {p[0]: '#1f5fbf', p[1]: '#c0392b'}
    t0 = None
    for band in p:
        lims = [r for r in res['bands'][band]['rows'] if r.get('upper_limit')]
        rows = [r for r in res['bands'][band]['rows'] if not r.get('upper_limit')]
        if lims:
            tl = np.array([r['hjd'] for r in lims])
            t0 = t0 if t0 is not None else np.floor(tl.min())
            ax.plot(tl - t0, [r['mag'] for r in lims], 'v', ms=6, mfc='none', color=cols[band], label=f"{band} upper limit")
        if not rows:
            continue
        t = np.array([r['hjd'] for r in rows])
        t0 = t0 if t0 is not None else np.floor(t.min())
        ax.errorbar(t - t0, [r['mag'] for r in rows], yerr=[r['mag_err'] for r in rows], fmt='o', ms=3,
                    color=cols[band], label=f"{band} transformed")
        ax.plot(t - t0, [r['mag_untransformed'] for r in rows], '.', ms=3, color=cols[band], alpha=0.35,
                label=f"{band} untransformed")
        ax2.errorbar(t - t0, [r[cn] for r in rows], yerr=[r['colour_err'] for r in rows], fmt='o', ms=3,
                     color=cols[band], alpha=0.7, label=f"from {band} points")
    ax.invert_yaxis()
    ax.set_ylabel("mag")
    ax.set_title(f"{target}: two-band transformation {cn}", fontsize=10)
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.3)
    ax2.set_ylabel(f"{cn} (target)")
    ax2.set_xlabel(f"HJD - {t0:.0f}" if t0 is not None else "HJD")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=7)
    fig.tight_layout()
    return fig


def save_plot(res, target, out_dir, fig=None):
    """PNG of plot() in out_dir; returns the path."""
    from python.time_series import date_label
    if fig is None:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(9, 5))
        plot(res, target, fig)
    p = res['pair']
    rows = [r for b in p for r in res['bands'][b]['rows']]
    safe = re.sub(r'[^A-Za-z0-9_.+-]+', '_', target).strip('_') or 'target'
    fn = os.path.join(out_dir, f"plot_{safe}_{p[0]}{p[1]}_2band_{date_label([r['hjd'] for r in rows])}.png")
    fig.savefig(fn, dpi=120)
    return fn


def colour_quality(res):
    """Median error of the target colour over all transformed points (smaller = better partner band)."""
    e = [r['colour_err'] for b in res['pair'] for r in res['bands'][b]['rows'] if np.isfinite(r.get('colour_err', np.nan))]
    return float(np.median(e)) if e else np.inf


def night_groups(times, gap=0.25):
    """AAVSO GROUP label per time: points closer than `gap` days in time form one group (one night);
    label = integer part of the group's first HJD, last 5 digits (e.g. 61372 for HJD 2461372.34)."""
    order = np.argsort(times)
    labels = [None] * len(times)
    start, prev = None, None
    for i in order:
        t = times[i]
        if prev is None or t - prev > gap:
            start = t
        labels[i] = f"{int(np.floor(start)) % 100000:05d}"
        prev = t
    return labels


def submission_report(chosen, out_dir, target, obs_code='na', version='', gap=0.25):
    """v5.9: ONE AAVSO Extended file with the recommended transformed light curve of every band.
    chosen: {band: two-band result to take that band from}. GROUP links the points of all bands of one
    night (multi-filter set). Returns (path, number of rows, {band: pair})."""
    from python.time_series import save_aavso_report, date_label
    rows, used, comments = [], {}, []
    chart = 'na'
    for band, res in chosen.items():
        d = res['bands'][band]
        p = res['pair']
        n1, n2, _ = PAIRS[p]
        ens = [s for s in d['stars'] if s['role'] == 'ensemble']
        chk = next((s for s in d['stars'] if s['role'] == 'check'), None)
        chart = d['meta'].get('chart') or chart
        used[band] = p
        comments.append(f"{band} from {p[0]}+{p[1]} ({n1}={res['T'][0]:+.3f} {n2}={res['T'][1]:+.3f})")
        for r in d['rows']:
            rr = dict(r)
            rr.update(aavso_filter=band,
                      cname="ENSEMBLE" if len(ens) > 1 else (ens[0]['name'] if ens else "na"),
                      cmag="na",           # v5.28: one comparison star -> the writer uses the row's comp_inst
                      kname=chk['name'] if chk else "na",
                      notes=f"Ensemble of {len(ens)}- " + " ".join(s['name'] for s in ens)
                            + f" | two-band {p[0]}-{p[1]}; target colour from the same night")
            rows.append(rr)
    if not rows:
        return None, 0, used
    rows.sort(key=lambda r: r['hjd'])
    for r, g in zip(rows, night_groups([r['hjd'] for r in rows], gap)):
        r['group'] = g
    safe = re.sub(r'[^A-Za-z0-9_.+-]+', '_', target).strip('_') or 'target'
    fn = os.path.join(out_dir, f"aavso_{safe}_multiband_submission_{date_label([r['hjd'] for r in rows])}.txt")
    b0 = next(iter(chosen))
    meta0 = chosen[b0]['bands'][b0]['meta']
    save_aavso_report(rows, fn, target, 'V', obs_code or 'na', trans="YES", software_version=version,
                      comments=f"RefCat: {meta0.get('reference_catalogue', 'na')} | two-band transformation: "
                               + "; ".join(comments) + " | GROUP = night",
                      chart=chart)
    return fn, len(rows), used
