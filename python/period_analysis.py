"""
Period analysis of light curves (v4.21).

Methods for unevenly sampled data:
  * Lomb-Scargle periodogram (astropy; Lomb 1976, Ap&SS 39, 447; Scargle 1982, ApJ 263, 835;
    VanderPlas 2018, ApJS 236, 16), optionally multi-harmonic (nterms > 1)
  * Phase Dispersion Minimisation (PDM, Stellingwerf 1978, ApJ 224, 953; 1 - theta is plotted)
  * Box Least Squares (BLS, astropy; Kovacs, Zucker & Mazeh 2002, A&A 391, 369) for eclipses / transits
  * times of minimum of eclipsing binaries (v5.32; Kwee & van Woerden 1956, BAN 12, 327)
  * spectral window (periodogram of the sampling times alone): shows the aliases
    that the gaps in the data produce
  * prewhitening: fit the strongest frequency (with harmonics), subtract all
    fitted frequencies, search the residuals again; a final non-linear
    least-squares fit of all frequencies together (as in Period04)

Units: time in days (HJD), frequency in cycles/day (c/d). The model is
    y(t) = c + sum_k sum_h [ a_kh sin(2 pi h f_k (t - t0)) + b_kh cos(2 pi h f_k (t - t0)) ]
amplitude A_kh = sqrt(a^2 + b^2) (semi-amplitude, in the unit of the data).
Uncertainties of a single sinusoid follow Montgomery & O'Donoghue (1999, DSSN 13, 28):
    sigma_f = sqrt(6/N) * sigma / (pi * T * A),  sigma_A = sqrt(2/N) * sigma,
    sigma_phi = sigma_A / A  (phase in rad)
(they assume uncorrelated noise and are therefore lower limits).
"""
import csv
import os
import numpy as np

TIME_COLS = ('hjd', 'bjd', 'jd', 'time', 'date', 'mjd', 'hjd_utc', 'bjd_tdb', 't')


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def read_light_curve(path):
    """
    Read a light-curve CSV (Calibra output or any CSV with a time column).
    Returns dict: name, path, columns (numeric column names), rows (list of dicts),
    time_col, default value column ('mag' for calibrated Calibra curves, 'flux'
    otherwise), lc_mode.
    """
    with open(path, newline='', encoding='utf-8-sig', errors='replace') as f:
        lines = [l for l in f if l.strip() and not l.lstrip().startswith('#')]   # v4.24: comment lines
    sample = "".join(lines[:40])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t ")
    except csv.Error:
        dialect = csv.excel
    rows = list(csv.DictReader(lines, dialect=dialect))
    if not rows:
        raise ValueError("file contains no data rows")
    cols = [c for c in rows[0].keys() if c is not None]
    low = {c.strip().lower(): c for c in cols}
    time_col = next((low[c] for c in TIME_COLS if c in low), None)
    if time_col is None:
        raise ValueError(f"no time column found (expected one of {', '.join(TIME_COLS)})")

    def numeric(c):
        n = ok = 0
        for r in rows[:50]:
            v = str(r.get(c, '')).strip()
            if v == '':
                continue
            n += 1
            try:
                float(v)
                ok += 1
            except ValueError:
                pass
        return n > 0 and ok >= 0.8 * n
    num_cols = [c for c in cols if c != time_col and numeric(c)]
    mode = str(rows[0].get('lc_mode', '') or '').strip().lower() or None
    if mode == 'calibrated' or (mode is None and 'mag' in num_cols):
        default = 'mag'
    elif 'flux' in num_cols:
        default = 'flux'
    else:
        default = next((c for c in num_cols if 'mag' in c.lower()), num_cols[0] if num_cols else None)
    return {'name': os.path.splitext(os.path.basename(path))[0], 'path': path, 'rows': rows,
            'columns': num_cols, 'time_col': time_col, 'value_col': default, 'lc_mode': mode}


def error_column(columns, value_col):
    """Best guess of the uncertainty column belonging to value_col."""
    cand = [value_col + '_err', value_col + 'err', value_col + '_error', 'e_' + value_col, 'err_' + value_col]
    for c in cand:
        if c in columns:
            return c
    lowmap = {c.lower(): c for c in columns}
    for c in cand:
        if c.lower() in lowmap:
            return lowmap[c.lower()]
    return None


def extract_series(lc, value_col=None, err_col='auto', only_ok=True):
    """(t, y, e) arrays of one light curve; rows with non-finite values or (if
    only_ok) flag != OK are dropped. e is None if there is no error column."""
    value_col = value_col or lc['value_col']
    if err_col == 'auto':
        err_col = error_column(lc['columns'], value_col)
    t, y, e = [], [], []
    for r in lc['rows']:
        if only_ok and str(r.get('flag', 'OK') or 'OK').strip().upper() not in ('OK', ''):
            continue
        try:
            tv, yv = float(r[lc['time_col']]), float(r[value_col])
        except (TypeError, ValueError, KeyError):
            continue
        ev = np.nan
        if err_col:
            try:
                ev = float(r.get(err_col, 'nan'))
            except (TypeError, ValueError):
                ev = np.nan
        if np.isfinite(tv) and np.isfinite(yv):
            t.append(tv); y.append(yv); e.append(ev)
    t, y, e = np.array(t), np.array(y), np.array(e)
    if not np.any(np.isfinite(e) & (e > 0)):
        e = None
    else:
        med = np.nanmedian(e[np.isfinite(e) & (e > 0)])
        e = np.where(np.isfinite(e) & (e > 0), e, med)
    order = np.argsort(t)
    return t[order], y[order], (e[order] if e is not None else None)


def combine_series(series, subtract_mean=False):
    """Concatenate several (t, y, e) series; optionally remove each series' mean
    (data sets with different zero points, e.g. different comparison stars or
    relative flux from different nights). Returns t, y, e, set_index."""
    ts, ys, es, idx = [], [], [], []
    any_err = any(s[2] is not None for s in series)
    for k, (t, y, e) in enumerate(series):
        if t.size == 0:
            continue
        yy = y - np.mean(y) if subtract_mean else y
        ts.append(t); ys.append(yy)
        if any_err:
            es.append(e if e is not None else np.full(t.size, np.nan))
        idx.append(np.full(t.size, k))
    if not ts:
        return np.array([]), np.array([]), None, np.array([], int)
    t, y, idx = np.concatenate(ts), np.concatenate(ys), np.concatenate(idx)
    e = None
    if any_err:
        e = np.concatenate(es)
        good = np.isfinite(e) & (e > 0)
        e = np.where(good, e, np.median(e[good]) if np.any(good) else 1.0)
    o = np.argsort(t)
    return t[o], y[o], (e[o] if e is not None else None), idx[o]


def data_summary(t):
    """N, time span T, number of nights, median spacing within nights,
    frequency resolution 1/T and pseudo-Nyquist frequency 0.5/median spacing."""
    t = np.sort(np.asarray(t, float))
    if t.size < 2:
        return {'n': int(t.size), 'span': 0.0, 'nights': int(t.size), 'dt_med': np.nan, 'resolution': np.nan, 'nyquist': np.nan}
    d = np.diff(t)
    within = d[d < 0.3]
    dt_med = float(np.median(within)) if within.size else float(np.median(d))
    span = float(t[-1] - t[0])
    return {'n': int(t.size), 'span': span, 'nights': int(1 + np.sum(d > 0.3)), 'dt_med': dt_med,
            'resolution': 1.0 / span if span > 0 else np.nan,
            'nyquist': 0.5 / dt_med if dt_med > 0 else np.nan}


# --------------------------------------------------------------------------
# Frequency grid and periodograms
# --------------------------------------------------------------------------
def frequency_grid(t, fmin=None, fmax=None, oversample=10, max_points=2_000_000):
    """Evenly spaced frequency grid [c/d]. Default fmax = pseudo-Nyquist (max 100 c/d),
    fmin = 0.5/T (at least 1/(10 T)); step = 1/(oversample*T)."""
    s = data_summary(t)
    T = s['span'] if s['span'] > 0 else 1.0
    if fmax is None or not np.isfinite(fmax) or fmax <= 0:
        fmax = min(s['nyquist'] if np.isfinite(s['nyquist']) else 50.0, 100.0)
    if fmin is None or not np.isfinite(fmin) or fmin <= 0:
        fmin = 0.5 / T
    fmin = max(fmin, 0.1 / T)
    if fmax <= fmin:
        raise ValueError(f"maximum frequency ({fmax:.4g} c/d) must be larger than minimum ({fmin:.4g} c/d)")
    df = 1.0 / (oversample * T)
    n = int(np.ceil((fmax - fmin) / df)) + 1
    if n > max_points:
        df = (fmax - fmin) / (max_points - 1)
        n = max_points
    return fmin + df * np.arange(n)


def amplitude_spectrum(t, y, freq, nterms=1):
    """Lomb-Scargle as an amplitude spectrum [unit of y]: the semi-amplitude of the best-fitting
    sinusoid at each frequency, A = sqrt(4 P / N) with the 'psd' power P (exact for nterms = 1).
    For nterms > 1 the multi-harmonic power is converted with the same single-sine relation, so the
    value is the amplitude of an equivalent single sinusoid, not that of the fundamental.
    (v5.29: docstring was garbled.)"""
    from astropy.timeseries import LombScargle
    ls = LombScargle(t, y, dy=None, nterms=nterms, normalization='psd', center_data=True, fit_mean=True)
    p = ls.power(freq, method='fast' if nterms == 1 else 'auto')
    return np.sqrt(4.0 * np.maximum(p, 0) / len(t))


def lomb_scargle(t, y, freq, e=None, nterms=1):
    """Normalised Lomb-Scargle power (0..1, 'standard') and the LombScargle object."""
    from astropy.timeseries import LombScargle
    ls = LombScargle(t, y, dy=e, nterms=nterms, normalization='standard')
    method = 'fast' if nterms == 1 else 'auto'
    try:
        p = ls.power(freq, method=method)
    except Exception:
        p = ls.power(freq)
    return p, ls


def false_alarm_probability(ls, power_max, freq):
    """FAP of the highest peak (Baluev 2008 approximation; only for nterms = 1)."""
    try:
        return float(ls.false_alarm_probability(power_max, minimum_frequency=freq[0],
                                                maximum_frequency=freq[-1], method='baluev'))
    except Exception:
        return np.nan


def phase_binned(ph, y, nb=None):
    """Model-free mean phase curve: median of y in nb equal phase bins (bins with < 2 points left
    out); nb default 1.5 sqrt(N) between 8 and 50. Returns (bin centres, medians, nb) - empty
    arrays if no bin has 2 points. (v5.27: shared by the phase-plot window and the Period Analysis
    tab, was written out in both.)"""
    ph = np.asarray(ph, float); y = np.asarray(y, float)
    if not nb or nb <= 0:
        nb = int(max(8, min(50, round(np.sqrt(len(ph)) * 1.5))))
    edges = np.linspace(0, 1, nb + 1)
    cen, med = [], []
    for a_, b_ in zip(edges[:-1], edges[1:]):
        m_ = (ph >= a_) & (ph < b_)
        if m_.sum() >= 2:
            cen.append(0.5 * (a_ + b_)); med.append(np.median(y[m_]))
    return np.array(cen), np.array(med), nb


def spectral_window(t, freq):
    """Spectral window |sum exp(2 pi i f t)| / N (1 at f = 0). Peaks show the
    aliases produced by the sampling (e.g. 1 c/d for single-site nightly data; Deeming 1975,
    Ap&SS 36, 137)."""
    t = np.asarray(t, float) - np.mean(t)
    freq = np.asarray(freq, float)
    # v5.26: on a regular grid with many points the sums come from astropy's trig_sum (Press &
    # Rybicki 1989 extirpolation + FFT): 3.5 s -> 0.03 s for 7000 points x 30000 frequencies, equal
    # to 1e-12. The start frequency goes into complex weights, because trig_sum's FFT path is only
    # right for f0 = 0 (the GUI grid starts at a negative frequency).
    if freq.size > 16 and t.size * freq.size > 2e6:
        df = (freq[-1] - freq[0]) / (freq.size - 1)
        if df > 0 and np.allclose(np.diff(freq), df, rtol=1e-6, atol=0):
            from astropy.timeseries.periodograms.lombscargle.implementations.utils import trig_sum
            c = np.cos(2 * np.pi * freq[0] * t)
            s = np.sin(2 * np.pi * freq[0] * t)
            kw = dict(df=df, N=freq.size, f0=0.0, use_fft=True, oversampling=20, Mfft=10)
            s_c, c_c = trig_sum(t, c, **kw)
            s_s, c_s = trig_sum(t, s, **kw)
            return np.hypot(c_c - s_s, s_c + c_s) / t.size
    out = np.empty(freq.size)
    step = max(1, int(2e7 // max(t.size, 1)))
    for i in range(0, freq.size, step):
        ph = 2 * np.pi * np.outer(freq[i:i + step], t)
        out[i:i + step] = np.hypot(np.cos(ph).sum(1), np.sin(ph).sum(1)) / t.size
    return out


def pdm(t, y, freq, nbins=10, progress=None, cancel=None):
    """Phase Dispersion Minimisation. Returns theta (pooled bin variance / total
    variance; deep minima = good periods). Bins with < 2 points are ignored."""
    t = np.asarray(t, float); y = np.asarray(y, float)
    var = np.var(y, ddof=1)
    n = y.size
    theta = np.ones(freq.size)
    t0 = t.min()
    y2 = y * y
    dt = t - t0
    # v5.24: many frequencies per numpy step - one bincount over (frequency, bin) pairs
    # (before: three bincounts per frequency in a Python loop; same theta, about 20 % faster)
    chunk = max(1, int(2e6 // max(n, 1)))
    for i0 in range(0, freq.size, chunk):
        if cancel is not None and cancel.is_set():
            break
        f = freq[i0:i0 + chunk]
        m = f.size
        b = ((np.outer(f, dt) % 1.0) * nbins).astype(np.int64)
        np.clip(b, 0, nbins - 1, out=b)
        idx = (b + (np.arange(m) * nbins)[:, None]).ravel()
        cnt = np.bincount(idx, minlength=m * nbins).reshape(m, nbins)
        s1 = np.bincount(idx, weights=np.tile(y, m), minlength=m * nbins).reshape(m, nbins)
        s2 = np.bincount(idx, weights=np.tile(y2, m), minlength=m * nbins).reshape(m, nbins)
        ok = cnt > 1
        with np.errstate(invalid='ignore', divide='ignore'):
            ss = np.where(ok, s2 - s1 ** 2 / np.where(ok, cnt, 1), 0.0).sum(1)
        dof = np.where(ok, cnt, 0).sum(1) - ok.sum(1)
        good = (dof > 0) & (var > 0)
        th = np.ones(m)
        th[good] = (ss[good] / dof[good]) / var
        theta[i0:i0 + m] = th
        if progress is not None and (i0 // chunk) % max(1, 2000 // chunk) == 0:
            progress(100.0 * i0 / freq.size)
    return theta


def bls(t, y, freq, e=None, durations=None, magnitudes=False):
    """Box Least Squares power (astropy) - searches for periodic DIPS in flux.
    magnitudes=True: y are magnitudes (an eclipse is an increase), the sign is
    reversed internally. durations in days (default 1-10 % of the shortest
    period, at most 0.3 d). Returns (power, result)."""
    from astropy.timeseries import BoxLeastSquares
    if magnitudes:
        y = -np.asarray(y, float)
    periods = 1.0 / freq[::-1]
    if durations is None:
        pmin = periods.min()
        durations = np.unique(np.clip(np.array([0.01, 0.02, 0.04, 0.07, 0.1]) * pmin, 0.005, 0.3))
    model = BoxLeastSquares(t, y, dy=e)
    res = model.power(periods, durations, objective='snr')
    return np.asarray(res.power)[::-1], res


# --------------------------------------------------------------------------
# Multi-frequency fit and prewhitening
# --------------------------------------------------------------------------
def _design(t, freqs, nharm, t0):
    cols = [np.ones_like(t)]
    for f, h in zip(freqs, nharm):
        for k in range(1, int(h) + 1):
            ph = 2 * np.pi * k * f * (t - t0)
            cols += [np.sin(ph), np.cos(ph)]
    return np.column_stack(cols)


def fit_frequencies(t, y, freqs, nharm=None, e=None, t0=None, refine=True):
    """
    Least-squares fit of several frequencies (each with nharm harmonics).
    refine=True also optimises the frequencies (non-linear fit, scipy).
    Returns dict: freqs, freq_err, nharm, components (per frequency: list of
    (harmonic, amplitude, amplitude_err, phase [cycles], phase_err)), offset,
    model (at t), residuals, rms, t0.
    """
    t = np.asarray(t, float); y = np.asarray(y, float)
    freqs = [float(f) for f in freqs]
    nharm = list(nharm) if nharm is not None else [1] * len(freqs)
    if t0 is None:
        t0 = float(np.round(np.mean(t), 1))
    w = 1.0 / e if e is not None else np.ones_like(t)

    def linfit(fr):
        A = _design(t, fr, nharm, t0)
        coef, *_ = np.linalg.lstsq(A * w[:, None], y * w, rcond=None)
        return coef, A @ coef

    coef, model = linfit(freqs)
    if refine and freqs:
        from scipy.optimize import least_squares
        def resid(p):
            fr = p[:len(freqs)]
            A = _design(t, fr, nharm, t0)
            return (A @ p[len(freqs):] - y) * w
        p0 = np.concatenate([freqs, coef])
        T = max(t.max() - t.min(), 1e-3)
        lo = np.concatenate([np.array(freqs) - 0.5 / T, np.full(coef.size, -np.inf)])
        hi = np.concatenate([np.array(freqs) + 0.5 / T, np.full(coef.size, np.inf)])
        try:
            sol = least_squares(resid, p0, bounds=(lo, hi), x_scale='jac')
            freqs = list(sol.x[:len(freqs)])
            coef, model = linfit(freqs)
        except Exception:
            pass
    resid = y - model
    n = t.size
    npar = 1 + 2 * sum(nharm) + len(freqs)
    rms = float(np.sqrt(np.sum(resid ** 2) / max(n - npar, 1)))
    T = float(t.max() - t.min()) if n > 1 else np.nan
    comps, ferr = [], []
    j = 1
    for f, h in zip(freqs, nharm):
        lst = []
        for k in range(1, int(h) + 1):
            a, b = coef[j], coef[j + 1]; j += 2
            amp = float(np.hypot(a, b))
            phase = float((np.arctan2(b, a) / (2 * np.pi)) % 1.0)    # y ~ A sin(2pi(k f (t-t0) + phase))
            s_amp = float(np.sqrt(2.0 / n) * rms)
            lst.append((k, amp, s_amp, phase, float(s_amp / amp / (2 * np.pi)) if amp > 0 else np.nan))
        comps.append(lst)
        a1 = lst[0][1]
        ferr.append(float(np.sqrt(6.0 / n) * rms / (np.pi * T * a1)) if a1 > 0 and T > 0 else np.nan)
    return {'freqs': [float(f) for f in freqs], 'freq_err': ferr, 'nharm': nharm, 'components': comps,
            'offset': float(coef[0]), 'model': model, 'residuals': resid, 'rms': rms, 't0': t0}


def model_curve(fit, t):
    """Evaluate a fit (from fit_frequencies) at times t."""
    t = np.asarray(t, float)
    y = np.full(t.shape, fit['offset'])
    for f, comps in zip(fit['freqs'], fit['components']):
        for k, amp, _, phase, _ in comps:
            y = y + amp * np.sin(2 * np.pi * (k * f * (t - fit['t0']) + phase))
    return y


def find_peak(freq, power, exclude=(), resolution=None):
    """Frequency of the highest peak, ignoring +/- resolution around excluded ones."""
    p = np.array(power, float)
    if resolution:
        for f in exclude:
            p[np.abs(freq - f) < resolution] = -np.inf
    i = int(np.nanargmax(p))
    # parabolic interpolation of the maximum
    if 0 < i < len(freq) - 1 and np.isfinite(p[i - 1]) and np.isfinite(p[i + 1]):
        d = p[i - 1] - 2 * p[i] + p[i + 1]
        if d < 0:
            return float(freq[i] + 0.5 * (p[i - 1] - p[i + 1]) / d * (freq[1] - freq[0]))
    return float(freq[i])


def identify(f, known, resolution, tol_factor=1.0, max_order=6):
    """Notes on a frequency: harmonic/combination of known frequencies, or a
    1 c/d (daily) or 1/yr alias of one; for an independent frequency the period
    ratio with f1 if it is typical of radial double-mode pulsation. Returns a string.
    Combinations are only formed from independent known frequencies (not from
    frequencies that are themselves harmonics)."""
    tol = tol_factor * resolution
    known = list(known)
    # which known frequencies are harmonics of an earlier one?
    indep = []
    for j, fj in enumerate(known):
        if not any(abs(fj - n * known[i]) < tol for i in range(j) for n in range(2, max_order + 1)):
            indep.append(j)
    notes = []
    for i in indep:
        fk = known[i]
        for n in range(2, max_order + 1):
            if abs(f - n * fk) < tol:
                notes.append(f"{n}f{i + 1}")
    for i in indep:
        fk = known[i]
        for d in (1.0, 2.0):
            if abs(abs(f - fk) - d) < tol:
                notes.append(f"f{i + 1}{'+' if f > fk else '-'}{d:g} c/d alias?")
        if abs(abs(f - fk) - 1 / 365.25) < tol and abs(f - fk) > 1e-9:
            notes.append(f"f{i + 1} 1/yr alias?")
    if not any(n_[0].isdigit() for n_ in notes):
        for a_i, i in enumerate(indep):
            for j in indep[a_i + 1:]:
                for a, b in ((1, 1), (1, -1), (-1, 1), (2, -1), (-1, 2), (2, 1), (1, 2)):
                    c = a * known[i] + b * known[j]
                    if c > 0 and abs(f - c) < tol:
                        notes.append(f"{'' if a == 1 else ('-' if a == -1 else a)}f{i + 1}{'+' if b > 0 else '-'}"
                                     f"{'' if abs(b) == 1 else abs(b)}f{j + 1}")
    if f < 2 * resolution:
        notes.append("< 2/T: trend or night offsets?")
    if not notes and known:
        r = period_ratio_note(f, known[0])
        if r:
            notes.append(f"with f1: {r}")
    return ", ".join(dict.fromkeys(notes))


def phase_fold(t, f, t0):
    return ((np.asarray(t) - t0) * f) % 1.0


def save_results(path, fit, info):
    """Frequency table as CSV (+ header lines with the data description)."""
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        for k, v in info.items():
            fh.write(f"# {k}: {v}\n")
        w = csv.writer(fh)
        w.writerow(['id', 'harmonic', 'frequency_c_per_d', 'freq_err', 'period_d', 'period_err',
                    'amplitude', 'amp_err', 'phase_cycles', 'phase_err', 'snr', 'note'])
        for i, (f, fe, comps) in enumerate(zip(fit['freqs'], fit['freq_err'], fit['components'])):
            snr = fit.get('snr', [np.nan] * len(fit['freqs']))[i]
            note = fit.get('notes', [''] * len(fit['freqs']))[i]
            for k, amp, sa, ph, sph in comps:
                fk = k * f
                w.writerow([f"f{i + 1}", k, f"{fk:.7f}", f"{k * fe:.7f}", f"{1 / fk:.7f}",
                            f"{k * fe / fk ** 2:.7f}", f"{amp:.5f}", f"{sa:.5f}", f"{ph:.4f}", f"{sph:.4f}",
                            f"{snr:.1f}" if k == 1 and np.isfinite(snr) else "", note if k == 1 else ""])
        fh.write(f"# zero point (offset): {fit['offset']:.5f}\n# residual rms: {fit['rms']:.5f}\n# t0 (HJD): {fit['t0']}\n")


def snr_all(t, fit, freq, half_width=None):
    """S/N of every fitted frequency: amplitude / mean amplitude spectrum of the
    RESIDUALS (after subtracting all fitted frequencies) within +/- half_width
    (default 1 c/d) - the usual criterion S/N >= 4 (Breger et al. 1993)."""
    res_spec = amplitude_spectrum(t, fit['residuals'], freq)
    if half_width is None:
        half_width = min(1.0, 0.1 * (freq[-1] - freq[0]))
    out = []
    for f, comps in zip(fit['freqs'], fit['components']):
        m = np.abs(freq - f) <= half_width
        noise = float(np.mean(res_spec[m])) if np.any(m) else float(np.mean(res_spec))
        out.append(comps[0][1] / noise if noise > 0 else np.nan)
    return out, res_spec


# --------------------------------------------------------------------------
# v4.24: quality of a fit, night-to-night residuals, period ratios,
# times of maximum and O-C diagram
# --------------------------------------------------------------------------
def nights_of(t, gap_days=0.3):
    """Index of the observing night for every time (new night after a gap > gap_days)."""
    t = np.asarray(t, float)
    o = np.argsort(t)
    idx = np.empty(t.size, int)
    idx[o] = np.concatenate([[0], np.cumsum(np.diff(t[o]) > gap_days)]) if t.size else []
    return idx


def fit_quality(fit, t, e=None):
    """
    How well do the fitted frequencies describe the data?
      rms        residual standard deviation (unit of the data)
      med_err    median photometric error (None without errors)
      ratio      rms / med_err  (~1: fully described; >1.3: more signal or errors underestimated)
      chi2_red   sum((res/e)^2) / (N - n_par)
      nights     per night: (night index, N, first time, mean residual, rms)
      night_scatter  standard deviation of the night means (zero-point problems or slow variations)
    """
    res = np.asarray(fit['residuals'], float)
    n = res.size
    npar = 1 + 2 * sum(fit['nharm']) + len(fit['freqs'])
    out = {'rms': float(fit['rms']), 'n': n, 'n_par': npar, 'med_err': None, 'ratio': np.nan, 'chi2_red': np.nan}
    if e is not None:
        e = np.asarray(e, float)
        out['med_err'] = float(np.median(e))
        out['ratio'] = out['rms'] / out['med_err'] if out['med_err'] > 0 else np.nan
        out['chi2_red'] = float(np.sum((res / e) ** 2) / max(n - npar, 1))
    ni = nights_of(t)
    nights = []
    for k in np.unique(ni):
        m = ni == k
        nights.append((int(k), int(m.sum()), float(np.min(np.asarray(t)[m])), float(np.mean(res[m])),
                       float(np.std(res[m], ddof=1)) if m.sum() > 1 else np.nan))
    out['nights'] = nights
    means = np.array([x[3] for x in nights if x[1] >= 5])
    out['night_scatter'] = float(np.std(means, ddof=1)) if means.size > 1 else np.nan
    return out


# Typical period ratios of radial double-mode pulsators (shorter / longer period).
PERIOD_RATIOS = [
    (0.740, 0.750, "RRd: F + 1O (RR Lyrae)"),
    (0.756, 0.790, "F + 1O of delta Sct / HADS"),
    (0.695, 0.725, "F + 1O of a Cepheid"),
    (0.795, 0.815, "1O + 2O (delta Sct / Cepheid)"),
]


def period_ratio_note(f_a, f_b):
    """Note on the period ratio of two independent frequencies, e.g. 'P2/P1 = 0.773: F + 1O ...'."""
    lo, hi = sorted((f_a, f_b))
    r = lo / hi           # = P(short)/P(long)
    for a, b, txt in PERIOD_RATIOS:
        if a <= r <= b:
            return f"period ratio {r:.4f}: typical of {txt}"
    return ""


def _phase_of_max(fit, i, magnitudes=True, n=2000):
    """Phase (0..1, relative to fit['t0']) of maximum brightness of frequency i,
    including its own harmonics and harmonic frequencies of it."""
    f = fit['freqs'][i]
    keep = harmonic_family(fit, i)
    sub = dict(fit, freqs=[fit['freqs'][j] for j in keep], components=[fit['components'][j] for j in keep],
               nharm=[fit['nharm'][j] for j in keep], offset=0.0)
    ph = np.linspace(0, 1, n, endpoint=False)
    y = model_curve(sub, fit['t0'] + ph / f)
    k = int(np.argmin(y) if magnitudes else np.argmax(y))
    return float(ph[k]), sub


def harmonic_family(fit, i, resolution=None):
    """Indices of frequency i and of fitted frequencies that are its harmonics (2f, 3f ...)."""
    f = fit['freqs'][i]
    if resolution is None:
        # v5.29: default 1.0 also when all fitted frequencies are equal (min() of nothing raised ValueError)
        resolution = 0.5 * min((abs(a - b) for a in fit['freqs'] for b in fit['freqs'] if a != b), default=2.0)
        resolution = min(resolution, 0.05 * f)
    out = [i]
    for j, fj in enumerate(fit['freqs']):
        if j != i and fj > f:
            n = round(fj / f)
            if n >= 2 and abs(fj - n * f) < resolution:
                out.append(j)
    return out


def ephemeris(fit, i, magnitudes=True):
    """Ephemeris of maximum light for frequency i: (T0 [HJD], P [d], sigma_P). T0 is the
    maximum closest to the middle of the data (from the fitted light-curve shape)."""
    f = fit['freqs'][i]
    ph_max, _ = _phase_of_max(fit, i, magnitudes)
    T0 = fit['t0'] + ph_max / f
    sP = fit['freq_err'][i] / f ** 2 if np.isfinite(fit['freq_err'][i]) else np.nan
    return float(T0), float(1.0 / f), float(sP)


def times_of_maximum(t, y, fit, i, e=None, magnitudes=True, method='template', window=0.3,
                     min_points=8, subtract_others=True):
    """
    Times of maximum light, one per covered cycle of frequency i.
    The other (non-harmonic) frequencies of the fit are subtracted first.
      method 'template': the fitted light-curve shape of frequency i (with its harmonics) is
             shifted in time (and in brightness) to the points of one cycle within +/- window
             (in phase) of the expected maximum - robust for any shape and partial coverage;
      method 'poly':     parabola fitted to the points within +/- window/2 of the brightest
             point of the cycle (classical method; needs a well-covered, sharp maximum).
    A maximum is only accepted if there are >= min_points points and the expected maximum
    lies inside the observed part of the cycle (points before AND after it).
    Returns list of dicts: E (cycle number), tmax, err, n, method, rms.
    """
    t = np.asarray(t, float); y = np.asarray(y, float)
    f = fit['freqs'][i]
    P = 1.0 / f
    T0, _, _ = ephemeris(fit, i, magnitudes)
    _, sub = _phase_of_max(fit, i, magnitudes)
    if subtract_others:
        fam = harmonic_family(fit, i)
        others = [j for j in range(len(fit['freqs'])) if j not in fam]
        if others:
            oth = dict(fit, freqs=[fit['freqs'][j] for j in others], components=[fit['components'][j] for j in others],
                       nharm=[fit['nharm'][j] for j in others], offset=0.0)
            y = y - model_curve(oth, t)
    w = 1.0 / e ** 2 if e is not None else np.ones_like(t)
    E_all = np.round((t - T0) / P).astype(int)
    out = []
    for E in np.unique(E_all):
        tc = T0 + E * P
        m = np.abs(t - tc) <= window * P
        if m.sum() < min_points or not (np.any(t[m] < tc) and np.any(t[m] > tc)):
            continue
        tt, yy, ww = t[m], y[m], w[m]
        if method == 'poly':
            k = int(np.argmin(yy) if magnitudes else np.argmax(yy))
            mm = np.abs(tt - tt[k]) <= 0.5 * window * P
            if mm.sum() < max(5, min_points // 2):
                continue
            x = tt[mm] - tt[k]
            try:
                c, cov = np.polyfit(x, yy[mm], 2, w=np.sqrt(ww[mm]), cov='unscaled' if e is not None else True)
            except Exception:
                continue
            a, b = c[0], c[1]
            if (magnitudes and a <= 0) or (not magnitudes and a >= 0):
                continue
            dx = -b / (2 * a)
            if abs(dx) > 0.5 * window * P:
                continue
            g = np.array([b / (2 * a * a), -1 / (2 * a), 0.0])     # d(dx)/d(a,b,c)
            err = float(np.sqrt(max(g @ cov @ g, 0.0)))
            resid = yy[mm] - np.polyval(c, x)
            out.append({'E': int(E), 'tmax': float(tt[k] + dx), 'err': err, 'n': int(mm.sum()), 'method': 'poly',
                        'rms': float(np.std(resid))})
        else:
            # template fit: y = s(t - dt) + c ; Gauss-Newton on dt, linear in c
            dt = 0.0
            ok = True
            for _ in range(20):
                s0 = model_curve(sub, tt - dt)
                ds = (model_curve(sub, tt - dt + 1e-5 * P) - model_curve(sub, tt - dt - 1e-5 * P)) / (2e-5 * P)
                A = np.column_stack([-ds, np.ones_like(tt)])
                r = yy - s0
                try:
                    sol, *_ = np.linalg.lstsq(A * np.sqrt(ww)[:, None], r * np.sqrt(ww), rcond=None)
                except Exception:
                    ok = False
                    break
                dt += sol[0]
                if abs(dt) > window * P:
                    ok = False
                    break
                if abs(sol[0]) < 1e-7 * P:
                    break
            if not ok:
                continue
            s0 = model_curve(sub, tt - dt)
            ds = (model_curve(sub, tt - dt + 1e-5 * P) - model_curve(sub, tt - dt - 1e-5 * P)) / (2e-5 * P)
            A = np.column_stack([-ds, np.ones_like(tt)])
            c_ = np.sum(ww * (yy - s0)) / np.sum(ww)
            resid = yy - s0 - c_
            s2 = np.sum(ww * resid ** 2) / max(tt.size - 2, 1)
            try:
                cov = np.linalg.inv((A * ww[:, None]).T @ A) * (s2 if e is None else max(s2, 1.0))
                err = float(np.sqrt(cov[0, 0]))
            except np.linalg.LinAlgError:
                continue
            out.append({'E': int(E), 'tmax': float(tc + dt), 'err': err, 'n': int(tt.size), 'method': 'template',
                        'rms': float(np.sqrt(np.mean(resid ** 2)))})
    return out


def kwee_van_woerden(t, y, tc=None, half_width=None, ngrid=201, n_boot=200, seed=1):
    """
    v5.32: time of an extremum (eclipse minimum) by the method of Kwee & van Woerden (1956, BAN 12,
    327): the light curve is reflected about a trial time T and the sum of squared differences of
    the branches S(T) is minimised. Here S(T) uses all points within +/- half_width of T and the
    linearly interpolated light curve at the reflected times (2T - t_i); S is scaled to a fixed
    number of points so that points entering/leaving the window do not make it jump. A parabola
    S = A (T - T0)^2 + S_min through the lowest part of S(T) gives T0 and the KvW error
        sigma^2 = S_min / (A (Z - 1)),  Z = n / 4  (number of independent pairs, KvW 1956).
    The KvW error is known to be optimistic for correlated noise (Deeg 2021, Galaxies 9, 1); a bootstrap error (points resampled with replacement) is given as well.
    Works for minima and maxima alike (only symmetry is used).
    Returns dict tmin, err_kvw, err_boot, err (the larger), n, n_left, n_right, s_min, half_width,
    or None if the window is not covered on both sides.
    """
    t = np.asarray(t, float); y = np.asarray(y, float)
    o = np.argsort(t); t, y = t[o], y[o]
    if tc is None:
        tc = t[int(np.argmax(y))]
    if half_width is None:
        half_width = 0.25 * np.ptp(t)
    h = float(half_width)

    def _S(T, tt, yy, n_ref):
        m = (np.abs(tt - T) <= h)
        tr = 2 * T - tt[m]
        ok = (tr >= tt[0]) & (tr <= tt[-1])
        if ok.sum() < 4:
            return np.nan, 0
        d = yy[m][ok] - np.interp(tr[ok], tt, yy)
        return 0.5 * np.sum(d ** 2) * n_ref / ok.sum(), int(ok.sum())

    def _solve(tt, yy, centre):
        n_ref = max(int(np.sum(np.abs(tt - centre) <= h)), 4)
        Tg = np.linspace(centre - 0.5 * h, centre + 0.5 * h, ngrid)
        S = np.array([_S(T, tt, yy, n_ref)[0] for T in Tg])
        if not np.any(np.isfinite(S)):
            return None
        k = int(np.nanargmin(S))
        if k < 2 or k > ngrid - 3:
            return None                          # minimum of S at the edge of the search range
        sel = slice(max(k - 8, 0), min(k + 9, ngrid))
        x, yS = Tg[sel], S[sel]
        good = np.isfinite(yS)
        if good.sum() < 5:
            return None
        a, b, c = np.polyfit(x[good] - Tg[k], yS[good], 2)
        if a <= 0:
            return None
        T0 = Tg[k] - b / (2 * a)
        s_min = c - b * b / (4 * a)
        return float(T0), float(a), float(max(s_min, 0.0)), n_ref

    m0 = np.abs(t - tc) <= 1.5 * h
    tt, yy = t[m0], y[m0]
    if tt.size < 8:
        return None
    sol = _solve(tt, yy, tc)
    if sol is None:
        return None
    sol = _solve(tt, yy, sol[0]) or sol          # once more, centred on the first estimate
    T0, A, s_min, n = sol
    left = int(np.sum((tt >= T0 - h) & (tt < T0)))
    right = int(np.sum((tt > T0) & (tt <= T0 + h)))
    # both branches must be observed over most of the window
    if left < 3 or right < 3 or tt[0] > T0 - 0.6 * h or tt[-1] < T0 + 0.6 * h:
        return None
    Z = n / 4.0
    err_kvw = float(np.sqrt(s_min / (A * (Z - 1)))) if Z > 1 else np.nan
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(int(n_boot)):
        idx = np.sort(rng.integers(0, tt.size, tt.size))
        tb, yb = tt[idx], yy[idx]
        tb, ui = np.unique(tb, return_index=True)
        r = _solve(tb, yb[ui], T0) if tb.size >= 8 else None
        if r is not None:
            boots.append(r[0])
    err_boot = float(np.std(boots)) if len(boots) >= 20 else np.nan
    err = np.nanmax([err_kvw, err_boot]) if np.any(np.isfinite([err_kvw, err_boot])) else np.nan
    return {'tmin': T0, 'err_kvw': err_kvw, 'err_boot': err_boot, 'err': float(err), 'n': n,
            'n_left': left, 'n_right': right, 's_min': s_min, 'half_width': h}


def times_of_minimum(t, y, magnitudes=True, half_width=None, T0=None, P=None, min_points=8,
                     depth_sigma=3.0, e=None, gap_days=0.3):
    """
    v5.32: times of minimum light of an eclipsing binary (Kwee-van Woerden, kwee_van_woerden).
    Candidates: with an ephemeris (T0 = a primary minimum, P) the predicted primary and secondary
    minima inside the data; otherwise every point of the smoothed light curve (running median of
    5) that is the faintest within +/- half_width, has points on both sides and is deeper than
    depth_sigma x the typical error relative to both ends of the window.
    half_width (d): default 0.1 P if P is given, else 0.03 d.
    Returns (minima, rejected): minima = list of dicts as kwee_van_woerden plus 'E' (cycle number;
    .5 = secondary, only with an ephemeris), 'type' ('I', 'II' or ''), 'depth', 'tmax' (= tmin,
    for oc_analysis), 'method' 'KvW'; rejected = list of (time, reason).
    """
    t = np.asarray(t, float); y = np.asarray(y, float)
    o = np.argsort(t); t, y = t[o], y[o]
    if e is not None:
        e = np.asarray(e, float)[o]
    yf = y if magnitudes else -y                 # faint = large
    if half_width is None:
        half_width = 0.1 * P if (P and P > 0) else 0.03
    h = float(half_width)
    sig = float(np.nanmedian(e)) if e is not None and np.any(np.isfinite(e)) else \
        float(1.4826 * np.nanmedian(np.abs(np.diff(yf))) / np.sqrt(2)) if t.size > 2 else 0.01
    cands, rejected = [], []
    if T0 is not None and P:
        for k in np.arange(np.floor((t[0] - T0) / P) - 1, np.ceil((t[-1] - T0) / P) + 2):
            for half in (0.0, 0.5):
                tc = T0 + (k + half) * P
                if t[0] - h <= tc <= t[-1] + h:
                    cands.append(tc)
    else:
        nights = nights_of(t, gap_days)
        for n_ in np.unique(nights):
            m = nights == n_
            tn, yn = t[m], yf[m]
            if tn.size < min_points:
                continue
            k5 = min(5, tn.size)
            ys = np.array([np.median(yn[max(0, i - k5 // 2): i + k5 // 2 + 1]) for i in range(tn.size)])
            # v5.32: the faintest point of the night close to its start/end -> one branch only
            i_f = int(np.argmax(ys))
            if ys[i_f] - np.min(ys) >= depth_sigma * sig:
                if tn[i_f] - tn[0] < 0.6 * h or tn[-1] - tn[i_f] < 0.6 * h:
                    side = 'start' if tn[i_f] - tn[0] < 0.6 * h else 'end'
                    rejected.append((float(tn[i_f]), f"faintest point of the night at its {side} - "
                                                     f"minimum only partly observed"))
            for i in range(tn.size):
                w = np.abs(tn - tn[i]) <= h
                if ys[i] < np.max(ys[w]) or not (np.any(tn[w] < tn[i]) and np.any(tn[w] > tn[i])):
                    continue
                lo, hi = ys[w][0], ys[w][-1]
                if ys[i] - lo < depth_sigma * sig or ys[i] - hi < depth_sigma * sig:
                    continue
                if not cands or abs(tn[i] - cands[-1]) > h:
                    cands.append(float(tn[i]))
    minima = []
    for tc in cands:
        m = np.abs(t - tc) <= 1.5 * h
        if m.sum() == 0:
            continue                             # predicted minimum not observed (daytime gap)
        if m.sum() < min_points:
            rejected.append((tc, f"only {int(m.sum())} points near the expected minimum"))
            continue
        r = kwee_van_woerden(t[m], yf[m], tc=tc, half_width=h)
        if r is None:
            rejected.append((tc, "not covered on both branches (partial minimum)"))
            continue
        if abs(r['tmin'] - tc) > (0.5 * h if T0 is not None else h):
            rejected.append((tc, f"KvW time {r['tmin']:.5f} too far from the expected minimum"))
            continue
        if any(abs(r['tmin'] - q['tmin']) < 0.5 * h for q in minima):
            continue
        near = np.abs(t - r['tmin']) <= 0.15 * h
        edge = (np.abs(np.abs(t - r['tmin']) - h) <= 0.15 * h)
        depth = float(np.median(yf[near]) - np.median(yf[edge])) if near.any() and edge.any() else np.nan
        r.update(depth=depth, method='KvW', tmax=r['tmin'])
        if T0 is not None and P:
            E = np.round(2 * (r['tmin'] - T0) / P) / 2.0
            r['E'] = float(E); r['type'] = 'I' if float(E).is_integer() else 'II'
        else:
            r['E'] = np.nan; r['type'] = ''
        minima.append(r)
    minima.sort(key=lambda q: q['tmin'])
    return minima, rejected


def fit_extremum(t, y, kind='min', magnitudes=True, method='poly', degree=4, e=None, n_boot=200, seed=2):
    """
    v5.33: time and value of the minimum or maximum light of any light curve or part of it.
      kind 'min' = minimum light (faintest: largest magnitude), 'max' = maximum light.
      method 'poly': polynomial of the given degree (time scaled to -1..1); the extremum is the root
             of the derivative inside the data. Works for any shape, also for asymmetric extrema.
      method 'sym':  symmetric polynomial y = c0 + sum_k c_k (t - T)^(2k), k = 1..degree//2, T
             fitted (least squares on a grid of T, refined by a parabola) - for symmetric extrema
             (eclipses, also when one branch is only partly covered).
      method 'kvw':  Kwee & van Woerden (1956), see kwee_van_woerden; the value from the symmetric
             polynomial at T.
    Errors: from the fit (covariance; for 'poly' sigma_T = sigma(p'(T)) / |p''(T)|, scaled with the
    reduced chi^2 if > 1) and from a bootstrap (points drawn with replacement); err = the larger.
    Returns dict t_ext, err, err_fit, err_boot, value, value_err, n, rms, chi2_red, method, degree,
    kind, edge (True if one side of the extremum covers < 25 % of the other side), t_range, model
    (callable for plotting) - or {'error': text}.
    """
    t = np.asarray(t, float); y = np.asarray(y, float)
    o = np.argsort(t); t, y = t[o], y[o]
    if e is not None:
        e = np.asarray(e, float)[o]
    ok = np.isfinite(t) & np.isfinite(y)
    t, y = t[ok], y[ok]
    e = e[ok] if e is not None else None
    degree = int(degree)
    need = {'poly': degree + 2, 'sym': degree // 2 + 3, 'kvw': 8}.get(method, 8)
    if t.size < max(need, 5) or np.ptp(t) <= 0:
        return {'error': f"only {t.size} points - at least {max(need, 5)} needed"}
    s = 1.0 if (kind == 'min') == bool(magnitudes) else -1.0       # s*y has a MAXIMUM at the extremum
    yf = s * y
    tm, hr = 0.5 * (t[0] + t[-1]), 0.5 * np.ptp(t)
    w = (1.0 / e ** 2) if e is not None and np.all(np.isfinite(e) & (e > 0)) else np.ones_like(t)

    def poly_solve(tt, yy, ww, want_cov=False):
        x = (tt - tm) / hr
        A = np.vander(x, degree + 1)
        sw = np.sqrt(ww)
        c, *_ = np.linalg.lstsq(A * sw[:, None], yy * sw, rcond=None)
        d1, d2 = np.polyder(c), np.polyder(c, 2)
        r = np.roots(d1) if degree >= 2 else np.array([])
        r = np.real(r[np.isreal(r)])
        r = r[(r >= x.min()) & (r <= x.max())]
        r = r[np.polyval(d2, r) < 0] if r.size else r
        if not r.size:
            return None
        xr = r[int(np.argmax(np.polyval(c, r)))]
        out = {'x': float(xr), 'c': c}
        if want_cov:
            res = yy - A @ c
            dof = max(tt.size - degree - 1, 1)
            chi2 = float(np.sum(ww * res ** 2) / dof)
            cov = np.linalg.pinv((A * ww[:, None]).T @ A)
            cov *= chi2 if e is None else max(chi2, 1.0)
            # sigma of p'(xr): gradient of p' w.r.t. the coefficients
            g1 = np.array([(degree - k) * xr ** (degree - k - 1) if degree - k >= 1 else 0.0 for k in range(degree + 1)])
            g0 = np.array([xr ** (degree - k) for k in range(degree + 1)])
            sd1 = float(np.sqrt(max(g1 @ cov @ g1, 0.0)))
            out.update(err_x=sd1 / abs(np.polyval(d2, xr)), val_err=float(np.sqrt(max(g0 @ cov @ g0, 0.0))),
                       chi2=chi2, rms=float(np.sqrt(np.mean(res ** 2))))
        return out

    K = max(degree // 2, 1)

    def sym_design(tt, T):
        return np.column_stack([np.ones_like(tt)] + [((tt - T) / hr) ** (2 * k) for k in range(1, K + 1)])

    def sym_chi(tt, yy, ww, T):
        A = sym_design(tt, T)
        sw = np.sqrt(ww)
        c, *_ = np.linalg.lstsq(A * sw[:, None], yy * sw, rcond=None)
        return float(np.sum(ww * (yy - A @ c) ** 2)), c

    def sym_solve(tt, yy, ww):
        Tg = np.linspace(tt[0], tt[-1], 301)
        fits = [sym_chi(tt, yy, ww, T) for T in Tg]
        # only trial times with the right curvature (T a maximum of s*y); otherwise a monotonic
        # branch is "fitted" by an extremum at the edge of the data
        chi = np.array([f_[0] if f_[1][1] < 0 else np.inf for f_ in fits])
        if not np.any(np.isfinite(chi)):
            return None
        k = int(np.argmin(chi))
        lo, hi = max(k - 3, 0), min(k + 4, Tg.size)
        while lo < k and not np.isfinite(chi[lo]):
            lo += 1
        while hi - 1 > k and not np.isfinite(chi[hi - 1]):
            hi -= 1
        if hi - lo >= 3:
            a, b, _c = np.polyfit(Tg[lo:hi] - Tg[k], chi[lo:hi], 2)
            T = Tg[k] - b / (2 * a) if a > 0 else Tg[k]
            if not (Tg[lo] <= T <= Tg[hi - 1]):
                T = Tg[k]
        else:
            a, T = np.nan, Tg[k]
        chi2, c = sym_chi(tt, yy, ww, T)
        if c[1] >= 0:                          # the curvature must make T a maximum of s*y
            return None
        return {'T': float(T), 'c': c, 'chi2': chi2, 'a': a}

    rng = np.random.default_rng(seed)
    res = {'kind': kind, 'method': method, 'degree': degree, 'n': int(t.size), 't_range': (float(t[0]), float(t[-1]))}
    if method == 'poly':
        sol = poly_solve(t, yf, w, want_cov=True)
        if sol is None:
            return {'error': "no turning point inside the selected data (the light curve only rises or falls) - "
                             "select a range that contains the extremum, or lower the degree"}
        T = tm + sol['x'] * hr
        err_fit = sol['err_x'] * hr
        value = s * float(np.polyval(sol['c'], sol['x']))
        value_err = sol['val_err']
        rms, chi2 = sol['rms'], sol['chi2']
        c_ = sol['c']
        model = lambda tt: s * np.polyval(c_, (np.asarray(tt, float) - tm) / hr)
        boot_fn = lambda tb, yb, wb: (lambda r: None if r is None else tm + r['x'] * hr)(poly_solve(tb, yb, wb))
    elif method in ('sym', 'kvw'):
        sol = sym_solve(t, yf, w)
        if method == 'kvw':
            kv = kwee_van_woerden(t, yf, tc=t[int(np.argmax(yf))], half_width=0.45 * np.ptp(t), n_boot=n_boot)
            if kv is None:
                return {'error': "Kwee-van Woerden needs both branches of the extremum in the selected data "
                                 "(try 'symmetric polynomial' for a partly covered one)"}
            T = kv['tmin']
            _chi, c_ = sym_chi(t, yf, w, T)
            res.update(t_ext=T, err=kv['err'], err_fit=kv['err_kvw'], err_boot=kv['err_boot'])
        else:
            if sol is None:
                return {'error': "no symmetric extremum found in the selected data"}
            T, c_ = sol['T'], sol['c']
        A = sym_design(t, T)
        resid = yf - A @ c_
        dof = max(t.size - K - 2, 1)
        chi2 = float(np.sum(w * resid ** 2) / dof)
        rms = float(np.sqrt(np.mean(resid ** 2)))
        value = s * float(c_[0])
        cov = np.linalg.pinv((A * w[:, None]).T @ A) * (chi2 if e is None else max(chi2, 1.0))
        value_err = float(np.sqrt(max(cov[0, 0], 0.0)))
        if method == 'sym':
            # error of T from the curvature of chi^2(T): delta chi^2 = 1 (x reduced chi^2 if > 1)
            a = sol['a']
            err_fit = float(np.sqrt((chi2 if e is None else max(chi2, 1.0)) / a)) if np.isfinite(a) and a > 0 else np.nan
        cc = c_.copy()
        model = lambda tt: s * (sym_design(np.asarray(tt, float), T) @ cc)
        boot_fn = (lambda tb, yb, wb: (lambda r: None if r is None else r['T'])(sym_solve(tb, yb, wb))) \
            if method == 'sym' else None
    else:
        return {'error': f"unknown method {method}"}
    if method != 'kvw':
        boots = []
        for _ in range(int(n_boot)):
            idx = np.sort(rng.integers(0, t.size, t.size))
            if np.unique(t[idx]).size < need:
                continue
            r_ = boot_fn(t[idx], yf[idx], w[idx])
            if r_ is not None and np.isfinite(r_):
                boots.append(r_)
        err_boot = float(np.std(boots)) if len(boots) >= 20 else np.nan
        finite = [v for v in (err_fit, err_boot) if np.isfinite(v)]
        res.update(t_ext=float(T), err=float(max(finite)) if finite else np.nan, err_fit=float(err_fit),
                   err_boot=err_boot)
    res.update(value=float(value), value_err=float(value_err), rms=rms, chi2_red=chi2, model=model,
               edge=bool(min(res['t_ext'] - t[0], t[-1] - res['t_ext'])
                         < 0.25 * max(res['t_ext'] - t[0], t[-1] - res['t_ext'])))
    # edge: one branch covers less than a quarter of the other - the time depends on the model
    return res


def oc_analysis(maxima, T0, P, quadratic=False):
    """
    O-C of times of maximum against the ephemeris T0 + E*P. A weighted straight line
    O-C = a + b*E gives corrected T0' = T0 + a and P' = P + b; a parabola
    (quadratic=True) O-C = a + b*E + c*E^2 gives the period change dP/dE = 2c
    (dP/dt = 2c/P). Returns dict with E, oc, err, coefficients and errors.
    """
    E = np.array([m['E'] for m in maxima], float)
    T = np.array([m['tmax'] for m in maxima], float)
    s = np.array([m['err'] for m in maxima], float)
    s = np.where(np.isfinite(s) & (s > 0), s, np.nanmedian(s[np.isfinite(s) & (s > 0)]) if np.any(s > 0) else 1e-3)
    oc = T - (T0 + E * P)
    res = {'E': E, 'oc': oc, 'err': s, 'T0': T0, 'P': P, 'n': int(E.size)}
    deg = 2 if quadratic else 1
    if E.size < deg + 2 or np.ptp(E) == 0:
        return res
    A = np.vander(E, deg + 1, increasing=True)              # 1, E, E^2
    W = 1.0 / s ** 2
    cov = np.linalg.inv((A * W[:, None]).T @ A)
    coef = cov @ (A * W[:, None]).T @ oc
    r = oc - A @ coef
    chi2 = float(np.sum(W * r ** 2) / max(E.size - deg - 1, 1))
    cov = cov * max(chi2, 1.0)            # scale errors if the scatter is larger than the error bars
    err = np.sqrt(np.diag(cov))
    res.update(coef=coef, coef_err=err, chi2_red=chi2, rms=float(np.std(r)),
               T0_new=T0 + coef[0], T0_new_err=err[0], P_new=P + coef[1], P_new_err=err[1])
    if quadratic:
        res['dP_dE'] = 2 * coef[2]; res['dP_dE_err'] = 2 * err[2]
        res['dP_dt'] = 2 * coef[2] / P; res['dP_dt_err'] = 2 * err[2] / P   # days per day
    return res
