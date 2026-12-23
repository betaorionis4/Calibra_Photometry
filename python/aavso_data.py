"""
Observations downloaded from the AAVSO International Database (v5.2).

Two download formats are understood:
  - the current AID download (aavso.org 'Download data'):
      #,target,auid,jd,mag,uncertainty,fainterthan,band,type,observer,airmass,transformed
  - the classic light-curve-generator / WebObs CSV:
      JD,Magnitude,Uncertainty,HQuncertainty,Band,Observer Code,...,Star Name,...,Transfomed,...
    ('<14.5' in Magnitude or 'Fainter Than' = 1 marks an upper limit).

Times: the AID stores JD (UTC); jd_to_hjd() gives HJD for a sky position (geocentric -
the observer's site is not in the file; difference < 0.02 s), as used by Calibra's own
light curves. Upper limits ('fainter than') are kept but not used for analysis.
"""
import csv
import os
import re

import numpy as np

# AAVSO band names -> short codes (AAVSO filter abbreviations)
BAND_CODES = {
    'johnson u': 'U', 'johnson b': 'B', 'johnson v': 'V', 'johnson r': 'RJ', 'johnson i': 'IJ',
    'cousins r': 'R', 'cousins i': 'I', 'visual': 'Vis.',
    'unfiltered with v zeropoint': 'CV', 'unfiltered with r zeropoint': 'CR', 'unfiltered': 'CV',
    'tri-color blue': 'TB', 'tri-color green': 'TG', 'tri-color red': 'TR',
    'sloan u': 'SU', 'sloan g': 'SG', 'sloan r': 'SR', 'sloan i': 'SI', 'sloan z': 'SZ',
    'clear (unfiltered), v zeropoint': 'CV', 'clear (unfiltered), r zeropoint': 'CR',
    'h nir 1.6micron': 'H', 'j nir 1.2micron': 'J', 'k nir 2.2micron': 'K',
}

_ALIASES = {
    'jd': ('jd', 'julian date'),
    'mag': ('mag', 'magnitude'),
    'err': ('uncertainty', 'uncert', 'mag_err', 'err'),
    'fainter': ('fainterthan', 'fainter than', 'fainter_than'),
    'band': ('band', 'filter'),
    'type': ('type', 'obstype', 'observation type'),
    'observer': ('observer', 'observer code', 'obscode', 'obs code'),
    'target': ('target', 'star name', 'starname', 'name'),
    'auid': ('auid',),
    'airmass': ('airmass',),
    'transformed': ('transformed', 'transfomed'),
}


def band_code(band):
    """'Johnson V' -> 'V', 'Unfiltered with V Zeropoint' -> 'CV'; codes ('V', 'CV') stay."""
    b = str(band or '').strip()
    return BAND_CODES.get(b.lower(), b)


def target_key(name):
    """Name for grouping: case and spaces do not matter ('V1090 PER' = 'V1090 Per')."""
    return re.sub(r'\s+', ' ', str(name or '').strip()).upper()


def _num(v):
    try:
        x = float(str(v).strip())
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def _truthy(v):
    return str(v or '').strip().lower() in ('true', '1', 'yes', 'y', 't')


def is_aavso_file(path):
    """True if the file looks like an AAVSO download (header with jd/mag/band/observer)."""
    try:
        with open(path, encoding='utf-8-sig', errors='replace') as f:
            head = f.readline().lower()
    except OSError:
        return False
    cols = [c.strip().strip('"').strip() for c in head.split(',')]    # v5.29: quoted header ("JD","Magnitude",...)
    have = lambda key: any(a in cols for a in _ALIASES[key])
    return have('jd') and have('mag') and have('band') and have('observer')


def read_aavso(path):
    """
    Observations of one AAVSO download file. Returns a list of dicts:
    target (as in the file), key (target_key), auid, jd, mag, err (nan if none), upper
    (fainter-than flag), band (as in the file), code (band_code), type, observer, airmass,
    transformed, file. Rows without a valid JD or magnitude are skipped.
    Raises ValueError if the file is not in an AAVSO format.
    """
    with open(path, newline='', encoding='utf-8-sig', errors='replace') as f:
        reader = csv.reader(f)
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("empty file")
        low = [h.strip().lower() for h in header]
        idx = {}
        for key, names in _ALIASES.items():
            idx[key] = next((low.index(n) for n in names if n in low), None)
        if idx['jd'] is None or idx['mag'] is None or idx['band'] is None or idx['observer'] is None:
            raise ValueError("not an AAVSO download (columns jd/JD, mag/Magnitude, band, observer expected)")
        def get(row, key):
            i = idx[key]
            return row[i].strip() if i is not None and i < len(row) else ''
        out = []
        for row in reader:
            if not row or not any(c.strip() for c in row):
                continue
            jd = _num(get(row, 'jd'))
            mtxt = get(row, 'mag')
            upper = _truthy(get(row, 'fainter'))
            if mtxt.startswith('<'):       # classic format: '<14.5' = fainter than
                upper, mtxt = True, mtxt[1:]
            mag = _num(mtxt)
            if not np.isfinite(jd) or not np.isfinite(mag):
                continue
            tgt = get(row, 'target')
            out.append({'target': tgt, 'key': target_key(tgt), 'auid': get(row, 'auid'), 'jd': jd, 'mag': mag,
                        'err': _num(get(row, 'err')), 'upper': upper, 'band': get(row, 'band'),
                        'code': band_code(get(row, 'band')), 'type': get(row, 'type'),
                        'observer': get(row, 'observer').upper(), 'airmass': _num(get(row, 'airmass')),
                        'transformed': _truthy(get(row, 'transformed')), 'file': path})
    return out


def read_files(paths):
    """Observations of several files; the same observation (target, JD, mag, band, observer)
    in more than one file is kept once. Returns (observations, errors)."""
    obs, errors, seen = [], [], set()
    for p in paths:
        try:
            rows = read_aavso(p)
        except (OSError, ValueError) as e:
            errors.append(f"{os.path.basename(p)}: {e}")
            continue
        for r in rows:
            k = (r['key'], round(r['jd'], 6), round(r['mag'], 4), r['code'], r['observer'])
            if k not in seen:
                seen.add(k)
                obs.append(r)
    obs.sort(key=lambda r: r['jd'])
    return obs, errors


def summary(obs):
    """{target key: {'name', 'n', 'bands': {code: n}, 'observers': {code: n}, 'jd0', 'jd1',
    'n_upper'}} - the most frequent spelling of the name is used as 'name'."""
    out = {}
    for r in obs:
        s = out.setdefault(r['key'], {'names': {}, 'n': 0, 'bands': {}, 'observers': {}, 'jd0': r['jd'],
                                      'jd1': r['jd'], 'n_upper': 0})
        s['n'] += 1
        s['names'][r['target']] = s['names'].get(r['target'], 0) + 1
        s['bands'][r['code']] = s['bands'].get(r['code'], 0) + 1
        s['observers'][r['observer']] = s['observers'].get(r['observer'], 0) + 1
        s['jd0'] = min(s['jd0'], r['jd']); s['jd1'] = max(s['jd1'], r['jd'])
        s['n_upper'] += r['upper']
    for s in out.values():
        s['name'] = max(s['names'].items(), key=lambda kv: kv[1])[0] if s['names'] else ''
    return out


def select(obs, key=None, bands=None, observers=None, jd_min=None, jd_max=None, upper=False):
    """Observations of one target (key), the given band codes / observer codes (None = all),
    JD range; upper limits only if upper=True."""
    bands = set(bands) if bands is not None else None
    observers = {o.upper() for o in observers} if observers is not None else None
    out = []
    for r in obs:
        if key is not None and r['key'] != key:
            continue
        if bands is not None and r['code'] not in bands:
            continue
        if observers is not None and r['observer'] not in observers:
            continue
        if jd_min is not None and r['jd'] < jd_min:
            continue
        if jd_max is not None and r['jd'] > jd_max:
            continue
        if r['upper'] and not upper:
            continue
        out.append(r)
    return out


def jd_to_hjd(jd, ra_deg, dec_deg):
    """HJD (UTC) for JD (UTC) and a sky position, geocentric (array in, array out)."""
    from astropy.time import Time
    from astropy.coordinates import SkyCoord, EarthLocation
    import astropy.units as u
    jd = np.atleast_1d(np.asarray(jd, float))
    if jd.size == 0:
        return jd
    t = Time(jd, format='jd', scale='utc', location=EarthLocation.from_geocentric(0, 0, 0, unit=u.m))
    ltt = t.light_travel_time(SkyCoord(ra_deg * u.deg, dec_deg * u.deg), kind='heliocentric')
    return jd + ltt.to(u.day).value


def times(rows, ra_deg=None, dec_deg=None):
    """(t, kind): HJD if a position is given, else JD."""
    jd = np.array([r['jd'] for r in rows], float)
    if ra_deg is None or dec_deg is None:
        return jd, 'JD'
    # v5.29: the HJD is kept in each row for this position - a redraw of the tab (new observer
    # selection, colours, phase) no longer converts all rows again (50 000 rows: 5 s)
    key = (float(ra_deg), float(dec_deg))
    need = [i for i, r in enumerate(rows) if r.get('_hjd_pos') != key]
    if need:
        h = np.atleast_1d(jd_to_hjd(jd[need], ra_deg, dec_deg))
        for i, v in zip(need, h):
            rows[i]['_hjd'] = float(v)
            rows[i]['_hjd_pos'] = key
    return np.array([r['_hjd'] for r in rows], float), 'HJD'


def to_light_curve_sets(rows, split='observer_band', ra_deg=None, dec_deg=None, name=None):
    """
    Data sets in the format of period_analysis.read_light_curve (for the Period Analysis
    tab): split 'observer_band' (one set per observer and band - different zero points
    are then removed with 'subtract the mean of each file'), 'band' or 'none'.
    Time column 'hjd' if a position is given, else 'jd'. Upper limits are left out.
    """
    rows = [r for r in rows if not r['upper']]
    if not rows:
        return []
    t, kind = times(rows, ra_deg, dec_deg)
    tcol = kind.lower()
    groups = {}
    for r, tv in zip(rows, t):
        g = {'observer_band': (r['observer'], r['code']), 'band': ('', r['code'])}.get(split, ('', ''))
        groups.setdefault(g, []).append({tcol: repr(float(tv)), 'mag': repr(r['mag']),
                                         'mag_err': repr(r['err']) if np.isfinite(r['err']) else '',
                                         'observer': r['observer'], 'band': r['code'], 'flag': 'OK'})
    base = name or (rows[0]['target'] or 'AAVSO')
    out = []
    for (obsv, code), rr in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        label = " ".join(x for x in (base, code, obsv) if x)
        out.append({'name': f"AAVSO {label}", 'path': rows[0]['file'], 'rows': rr,
                    'columns': ['mag', 'mag_err'], 'time_col': tcol, 'value_col': 'mag', 'lc_mode': 'calibrated',
                    'source': 'AAVSO', 'observer': obsv, 'band': code})
    return out


def write_csv(rows, path, ra_deg=None, dec_deg=None):
    """Selected observations as CSV (time column HJD if a position is given, plus JD)."""
    t, kind = times(rows, ra_deg, dec_deg)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        cols = (['hjd'] if kind == 'HJD' else []) + ['jd', 'mag', 'mag_err', 'fainter_than', 'band', 'band_code',
                                                     'observer', 'type', 'airmass', 'transformed', 'target', 'auid']
        w.writerow(cols)
        for r, tv in zip(rows, t):
            vals = ([f"{tv:.6f}"] if kind == 'HJD' else []) + [
                f"{r['jd']:.6f}", f"{r['mag']:.4f}", (f"{r['err']:.4f}" if np.isfinite(r['err']) else ''),
                r['upper'], r['band'], r['code'], r['observer'], r['type'],
                (f"{r['airmass']:.3f}" if np.isfinite(r['airmass']) else ''), r['transformed'], r['target'], r['auid']]
            w.writerow(vals)
    return len(rows)
