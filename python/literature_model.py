"""Literature light-curve models and given ephemerides for the Period Analysis tab (v5.31).

A *model file* is a CSV with '#' header lines and one row per Fourier term:

    # Calibra literature model
    # star: AE UMa
    # source: Hintz, Hintz & Joner 1997, PASP 109, 1073, Table 2
    # convention: sin_minus_rad          (how the published phases are defined, see CONVENTIONS)
    # t0: 2450458.8459                   (epoch of the phases, HJD)
    # a0: -0.480                         (published zero point; Calibra always fits its own)
    # base: f1=11.6270, f2=15.0369       (independent frequencies, c/d)
    # ephemeris: Niu 2017 eq. 3: T0=2442062.5818, P=0.086017078   (optional, several lines possible;
    #            times of maximum light; Q = quadratic term in T = T0 + P E + Q E^2)
    term,n_f1,n_f2,frequency,amplitude,phase
    f1,1,0,11.6270,0.248,0.20
    2f1,2,0,,0.075,4.29
    ...

- n_<base> columns: the term's frequency is sum(n_k * base_k) (combination frequency). 'frequency' is the
  printed value (may be empty, or a 1 c/d alias in single-site data); the combination is used by default.
- amplitude in magnitudes; phase empty when the paper does not publish phases.

Comparison with data (fit_model):
- 'published'     : amplitudes and phases as published, only the zero point is fitted
                    (meaningful only near the epoch t0: a frequency error df shifts the phase by df * (t - t0)).
- 'shape'         : published amplitude ratios and phase relations; one phase shift per base frequency (applied
                    to each term as sum n_k * shift_k, i.e. what a small change of the base frequencies does), one
                    common amplitude factor and the zero point are fitted (non-linear least squares).
- 'free'          : frequencies from the table, amplitudes and phases fitted (linear least squares) - works also
                    without published phases (e.g. Niu et al. 2017, Table 4).

Ephemeris phase (ephemeris_phase): E from T(E) = T0 + P E + Q E^2 (Q = P dP/dE / 2), phase = E - round-down(E);
phase 0 = predicted maximum. References: Sterken 2005, ASP Conf. Ser. 335, 3 (O-C); Breger et al. 1993, A&A 271, 482
(S/N 4); Montgomery & O'Donoghue 1999, DSSN 13, 28 (uncertainties).
"""
import csv
import os
import re

import numpy as np

# phase convention -> function(published phase) -> Calibra phase in cycles for y = A sin(2 pi (f (t - t0) + phi))
CONVENTIONS = {
    'sin_rad': ("m = a0 + sum a sin(2 pi f (t - t0) + phi), phi in rad", lambda p: p / (2 * np.pi)),
    'sin_minus_rad': ("m = a0 + sum a sin(2 pi f (t - t0) - phi), phi in rad", lambda p: -p / (2 * np.pi)),
    'cos_rad': ("m = a0 + sum a cos(2 pi f (t - t0) + phi), phi in rad", lambda p: p / (2 * np.pi) + 0.25),
    'sin_cycles': ("m = m0 + sum A sin(2 pi (f (t - t0) + phi)), phi in cycles", lambda p: p),
}


def _num(s):
    try:
        v = float(str(s).strip())
        return v if np.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def parse_base(text):
    """'f1=11.6270, f2=15.0369' -> [('f1', 11.627), ('f2', 15.0369)]."""
    out = []
    for name, val in re.findall(r'([A-Za-z_]\w*)\s*=\s*([-+0-9.eE]+)', text or ''):
        v = _num(val)
        if v is not None:
            out.append((name, v))
    return out


def parse_ephemeris(text):
    """'T0=2442062.5818, P=0.086017078, Q=...' -> dict (T0, P, Q) or None."""
    d = {k.upper(): _num(v) for k, v in re.findall(r'\b(T0|P|Q)\s*=\s*([-+0-9.eE]+)', text or '', re.I)}
    if d.get('T0') is None or not d.get('P'):
        return None
    return {'T0': d['T0'], 'P': d['P'], 'Q': d.get('Q') or 0.0}


def load_model(path):
    """Read a model file. Returns dict: path, name, meta (header key -> text), base [(name, f)], terms
    [{'term', 'n' (list per base), 'listed' (printed frequency or None), 'amp', 'phase' (or None)}],
    convention, t0, a0, ephemerides [(label, {'T0','P','Q'})], has_phases."""
    meta, lines, ephs = {}, [], []
    with open(path, encoding='utf-8-sig') as fh:
        for line in fh:
            if line.startswith('#'):
                m = re.match(r'#\s*([A-Za-z0-9_ ]+?)\s*:\s*(.*)$', line.rstrip('\n'))
                if m:
                    key, val = m.group(1).strip().lower(), m.group(2).strip()
                    meta.setdefault(key, val)
                    if key == 'ephemeris':
                        eph = parse_ephemeris(val)
                        if eph:
                            lab = re.split(r'\bT0\s*=', val, flags=re.I)[0].strip(' :;,') or f"ephemeris {len(ephs) + 1}"
                            ephs.append((lab, eph))
            elif line.strip():
                lines.append(line)
    rows = list(csv.DictReader(lines))
    base = parse_base(meta.get('base', ''))
    if not base:
        raise ValueError(f"{os.path.basename(path)}: no '# base: f1=...' line")
    conv = meta.get('convention', 'sin_rad').split()[0]
    if conv not in CONVENTIONS:
        raise ValueError(f"{os.path.basename(path)}: unknown convention '{conv}' (known: {', '.join(CONVENTIONS)})")
    terms = []
    for r in rows:
        r = {k.strip().lower(): v for k, v in r.items() if k}
        amp = _num(r.get('amplitude'))
        if amp is None:
            continue
        n = [int(round(_num(r.get(f"n_{b.lower()}")) or 0)) for b, _ in base]
        if not any(n):
            raise ValueError(f"{os.path.basename(path)}: term '{r.get('term')}' has no n_<base> coefficients")
        terms.append({'term': (r.get('term') or '').strip(), 'n': n, 'listed': _num(r.get('frequency')),
                      'amp': amp, 'phase': _num(r.get('phase'))})
    if not terms:
        raise ValueError(f"{os.path.basename(path)}: no terms")
    return {'path': path, 'name': meta.get('name') or os.path.splitext(os.path.basename(path))[0], 'meta': meta,
            'base': base, 'terms': terms, 'convention': conv, 't0': _num(meta.get('t0')) or 0.0,
            'a0': _num(meta.get('a0')), 'ephemerides': ephs,
            'has_phases': all(t['phase'] is not None for t in terms)}


def term_frequencies(model, base_override=None, use_listed=False):
    """Frequency of every term: combination of the base frequencies (override: list of values, None = table),
    or the printed value when use_listed (and printed). Also returns the base values used."""
    bv = [f for _, f in model['base']]
    if base_override:
        bv = [o if o else b for o, b in zip(list(base_override) + [None] * len(bv), bv)]
    out = []
    for t in model['terms']:
        fc = float(np.dot(t['n'], bv))
        out.append(t['listed'] if (use_listed and t['listed']) else fc)
    return np.array(out), bv


def alias_notes(model):
    """Terms whose printed frequency differs from the combination of the base frequencies by > 0.02 c/d."""
    fc, _ = term_frequencies(model)
    out = []
    for t, f in zip(model['terms'], fc):
        if t['listed'] is not None and abs(t['listed'] - f) > 0.02:
            d = t['listed'] - f
            out.append(f"{t['term']}: printed {t['listed']:.5f}, combination {f:.5f} c/d (difference {d:+.3f}"
                       + (", a 1 c/d alias" if abs(abs(d) - round(abs(d))) < 0.1 and round(abs(d)) >= 1 else "") + ")")
    return out


def _phases_cycles(model):
    conv = CONVENTIONS[model['convention']][1]
    return np.array([conv(t['phase']) if t['phase'] is not None else np.nan for t in model['terms']])


def _design(t, freqs, t0):
    cols = [np.ones_like(t)]
    for f in freqs:
        x = 2 * np.pi * f * (t - t0)
        cols += [np.sin(x), np.cos(x)]
    return np.column_stack(cols)


def select_terms(freqs, amps, t, max_terms=None):
    """Terms that the data can separate (mode 'free'): in order of the table amplitude, a term is left out when
    its frequency is within the resolution 1/T of a term already taken - or of its +-1, +-2 c/d aliases when the
    spectral window there exceeds 0.5 (single-site data) - or when more than (N - 1) / 12 terms would be fitted
    (at least 6 points per parameter). Returns (boolean mask, list of reasons for the terms left out)."""
    t = np.asarray(t, float)
    T = max(float(np.ptp(t)), 1e-3)
    R = 1.0 / T
    aliases = [0.0]
    for d in (1.0, 2.0):
        if abs(np.mean(np.exp(2j * np.pi * d * t))) > 0.5:
            aliases += [d, -d]
    cap = max(1, (t.size - 1) // 12) if max_terms is None else int(max_terms)
    take = np.zeros(len(freqs), bool)
    why = []
    for i in np.argsort(-np.asarray(amps, float), kind='stable'):
        f = float(freqs[i])
        if f <= 0:
            why.append((int(i), "frequency <= 0")); continue
        clash = [j for j in np.where(take)[0] if any(abs(f - freqs[j] - a) < R for a in aliases)]
        if clash:
            j = clash[0]
            why.append((int(i), f"within 1/T = {R:.3f} c/d of a stronger term" + (" or of its 1-2 c/d alias" if len(aliases) > 1 else "")
                        + f" ({freqs[j]:.4f} c/d)"))
            continue
        if take.sum() >= cap:
            why.append((int(i), f"more than {cap} terms for {t.size} points")); continue
        take[i] = True
    return take, why


def fit_model(model, t, y, e=None, mode='shape', base_override=None, use_listed=False, max_terms=None):
    """Compare a model with data (t in HJD, y in mag). Returns dict: mode, freqs, amps, phases (cycles,
    Calibra convention, epoch t0), t0, offset, shifts (per base, cycles; mode 'shape'), scale (common amplitude
    factor; 1 for 'published', None for 'free'), model (at t),
    residuals, rms, terms (per term: term, freq, amp_table, amp, phase, used), base (values used), n,
    left_out [(term, reason)] (mode 'free': terms the data cannot separate, see select_terms)."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    e = None if e is None else np.asarray(e, float)[ok]
    w = (1.0 / np.where(np.isfinite(e) & (e > 0), e, np.nanmedian(e[e > 0]) if np.any(e > 0) else 1.0)
         if e is not None else np.ones_like(t))
    freqs, bv = term_frequencies(model, base_override, use_listed)
    amp_tab = np.array([x['amp'] for x in model['terms']])
    t0 = model['t0'] if model['t0'] else float(np.round(np.mean(t), 1))
    if mode in ('published', 'shape') and not model['has_phases']:
        raise ValueError("The table has no phases - only 'free' (amplitudes and phases fitted) is possible.")
    shifts = None
    use = np.ones(len(freqs), bool)
    left_out = []
    if mode == 'free':
        use, why = select_terms(freqs, amp_tab, t, max_terms)
        left_out = [(model['terms'][i]['term'], r) for i, r in why]
        t0 = float(np.round(np.mean(t), 1))           # phases at an epoch inside the data (well defined)
        A = _design(t, freqs[use], t0)
        coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        amps, phases = np.zeros(len(freqs)), np.zeros(len(freqs))
        a, b = coef[1::2], coef[2::2]
        amps[use] = np.hypot(a, b)
        phases[use] = (np.arctan2(b, a) / (2 * np.pi)) % 1.0
        offset = float(coef[0])
    else:
        ph0 = _phases_cycles(model)
        amps = amp_tab.copy()
        N = np.array([x['n'] for x in model['terms']], float)        # terms x bases

        def curve(sh):
            ph = ph0 + N @ sh
            return np.sum(amps[:, None] * np.sin(2 * np.pi * (freqs[:, None] * (t - t0)[None, :] + ph[:, None])), axis=0)
        scale = 1.0
        if mode == 'published':
            sh = np.zeros(len(bv))
        else:
            from scipy.optimize import least_squares
            w2 = w ** 2

            def lin(c):
                """weighted y = zp + s c: (s, zp, chi2)"""
                cm, ym = np.average(c, weights=w2), np.average(y, weights=w2)
                s_ = float(np.sum(w2 * (c - cm) * (y - ym)) / max(np.sum(w2 * (c - cm) ** 2), 1e-30))
                r_ = (y - ym - s_ * (c - cm)) * w
                return s_, ym - s_ * cm, float(r_ @ r_)
            # start: best of a coarse grid of shifts (the fit is periodic in each shift), scale > 0
            best, sh = np.inf, np.zeros(len(bv))
            grid = np.linspace(0, 1, 12, endpoint=False)
            for g in np.array(np.meshgrid(*[grid] * len(bv))).reshape(len(bv), -1).T:
                s_, _, c_ = lin(curve(g))
                if s_ > 0 and c_ < best:
                    best, sh = c_, g
            s0, z0, _ = lin(curve(sh))

            def resid(p):
                return (y - p[-1] - p[-2] * curve(p[:-2])) * w
            sol = least_squares(resid, np.concatenate([sh, [max(s0, 0.1), z0]]), x_scale='jac')
            sh = sol.x[:-2] % 1.0
            scale = float(sol.x[-2])
            shifts = [float(v) for v in sh]
            amps = amps * scale
        phases = (ph0 + N @ sh) % 1.0
        r_ = y - scale * curve(sh)
        offset = float(np.average(r_, weights=w ** 2))
    mod = offset + np.sum(amps[:, None] * np.sin(2 * np.pi * (freqs[:, None] * (t - t0)[None, :] + phases[:, None])), axis=0)
    res = y - mod
    npar = {'free': 1 + 2 * int(use.sum()), 'shape': 2 + len(bv), 'published': 1}[mode]
    rms = float(np.sqrt(np.sum(res ** 2) / max(t.size - npar, 1)))
    terms = [{'term': x['term'], 'freq': float(f), 'amp_table': float(at), 'amp': float(a), 'phase': float(p),
              'used': bool(u)} for x, f, at, a, p, u in zip(model['terms'], freqs, amp_tab, amps, phases, use)]
    return {'mode': mode, 'freqs': freqs, 'amps': amps, 'phases': phases, 't0': t0, 'offset': offset,
            'shifts': shifts, 'scale': (scale if mode != 'free' else None), 'model': mod, 'residuals': res, 'rms': rms, 'terms': terms, 'base': bv,
            'n': int(t.size), 't': t, 'y': y, 'left_out': left_out}


def evaluate(fit, t, select=None):
    """Model of fit_model at times t (select: boolean mask of the terms to include; zero point always)."""
    t = np.asarray(t, float)
    m = np.ones(len(fit['freqs']), bool) if select is None else np.asarray(select, bool)
    f, a, p = fit['freqs'][m], fit['amps'][m], fit['phases'][m]
    return fit['offset'] + np.sum(a[:, None] * np.sin(2 * np.pi * (f[:, None] * (t - fit['t0'])[None, :] + p[:, None])), axis=0)


def ephemeris_cycles(t, T0, P, Q=0.0):
    """Real cycle number E of times t for T(E) = T0 + P E + Q E^2 (Q = 0: linear ephemeris)."""
    t = np.asarray(t, float)
    E = (t - T0) / P
    if Q:
        for _ in range(5):                       # Newton: T(E) - t = 0
            E = E - (T0 + P * E + Q * E * E - t) / (P + 2 * Q * E)
    return E


def ephemeris_phase(t, T0, P, Q=0.0):
    """Phase 0..1 of times t (0 = predicted maximum) and the integer cycle numbers."""
    E = ephemeris_cycles(t, T0, P, Q)
    k = np.floor(E)
    return E - k, k.astype(np.int64)


def phase_of_maximum(phase, y, magnitudes=True, nbins=None):
    """Phase of maximum light from the folded data: Fourier series with up to 6 harmonics fitted to the folded
    points (number of harmonics limited by the points); returns (phase in -0.5..0.5, curve x, curve y) or None."""
    phase = np.asarray(phase, float); y = np.asarray(y, float)
    ok = np.isfinite(phase) & np.isfinite(y)
    phase, y = phase[ok], y[ok]
    if phase.size < 8:
        return None
    nh = int(max(1, min(6, (phase.size - 1) // 6)))
    cols = [np.ones_like(phase)]
    for k in range(1, nh + 1):
        cols += [np.sin(2 * np.pi * k * phase), np.cos(2 * np.pi * k * phase)]
    c, *_ = np.linalg.lstsq(np.column_stack(cols), y, rcond=None)
    x = np.linspace(0, 1, 2001)
    cv = [np.ones_like(x)]
    for k in range(1, nh + 1):
        cv += [np.sin(2 * np.pi * k * x), np.cos(2 * np.pi * k * x)]
    yy = np.column_stack(cv) @ c
    i = int(np.argmin(yy) if magnitudes else np.argmax(yy))
    pm = float(x[i]) if x[i] <= 0.5 else float(x[i] - 1.0)
    return pm, x, yy


def list_models(folders):
    """Model files (*.csv with a '# base:' line) in the folders; [(label, path)]."""
    out = []
    for d in folders:
        if not d or not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if not fn.lower().endswith('.csv'):
                continue
            try:
                with open(p, encoding='utf-8-sig') as fh:
                    head = fh.read(4000)
            except OSError:
                continue
            if re.search(r'^#\s*base\s*:', head, re.M | re.I):
                out.append((os.path.splitext(fn)[0], p))
    return out
