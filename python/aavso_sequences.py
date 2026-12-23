"""
Stored AAVSO comparison-star sequences (v4.35).

Every sequence fetched from the AAVSO VSP (python.calibration.fetch_aavso_chart_stars)
is kept as one JSON file per variable in <user folder>/cache/aavso_sequences/, together
with the field size, the download date and the cross-match with the reference catalogue.
'Get AAVSO Ref Stars' uses the stored file instead of asking AAVSO again; 'Refresh from
AAVSO' fetches it anew. Names are matched loosely ('HU Aqr' = 'hu aqr' = 'HU_Aqr').
"""
import json
import os
from python import paths
import re
import time

OLD_DAYS = 365


def _key(target):
    from python.local_catalogs import name_key
    return name_key(target)


def path_for(target):
    k = re.sub(r'[^a-z0-9+\-.]+', '_', _key(target)) or 'unnamed'
    return os.path.join(paths.AAVSO_SEQUENCES_DIR, f"{k}.json")


def _old_path(target):
    """v5.29: file name before 5.29 (name_key kept the zero padding: 'v0533cas.json')."""
    s = re.sub(r'[\s_]+', '', str(target or '')).lower()
    s = s[4:] if s.startswith('gcvs') and len(s) > 4 else s
    k = re.sub(r'[^a-z0-9+\-.]+', '_', s) or 'unnamed'
    return os.path.join(paths.AAVSO_SEQUENCES_DIR, f"{k}.json")


def load(target):
    """Stored sequence {'target', 'fetched', 'fov_arcmin', 'catalog', 'stars', ...} or None."""
    p = path_for(target)
    if not os.path.exists(p) and os.path.exists(_old_path(target)):
        p = _old_path(target)
    try:
        with open(p, encoding='utf-8') as f:
            d = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or not d.get('stars') or _key(d.get('target', '')) != _key(target):
        return None
    # v5.28: only files without the format stamp (written before 5.28) are repaired; before, every load
    # did it, so a real chart star with B = V (B-V = 0.000, no B error) lost its B each time
    if int(d.get('format', 1) or 1) < _FORMAT:
        for s_ in d['stars']:
            _fix_missing_mags(s_)
    return d


_FORMAT = 2          # v5.28: 2 = written by 5.28 or later (no pre-5.23 fill-ins)


def _fix_missing_mags(star):
    """v5.23: sequences stored before 5.23 hold V = 0.0 for a missing V and B = V for a missing B
    (the old parser's fill-ins). Turn those back into NaN: a chart B without an error that equals
    V exactly is such a fill-in."""
    try:
        v_, b_ = float(star.get('V_mag')), float(star.get('B_mag'))
    except (TypeError, ValueError):
        return star
    if v_ == 0.0:
        star['V_mag'] = float('nan')
        if b_ == 0.0:
            star['B_mag'] = float('nan')
    elif b_ == v_ and star.get('B_err') is None:
        star['B_mag'] = float('nan')
    return star


def save(target, stars, fov_arcmin, catalog=None):
    """Store a sequence (stars incl. catalogue cross-match). Returns the file path."""
    os.makedirs(paths.AAVSO_SEQUENCES_DIR, exist_ok=True)
    p = path_for(target)
    d = {'target': target, 'fetched': time.strftime('%Y-%m-%d %H:%M:%S'), 'format': _FORMAT,
         'fov_arcmin': float(fov_arcmin), 'catalog': catalog or '', 'n': len(stars), 'stars': stars}
    paths.write_json_atomic(p, d, indent=1, default=float)    # v5.29: unique temporary name (was a fixed '.tmp')
    return p


def update_crossmatch(target, stars, catalog):
    """Store a new catalogue cross-match for an existing sequence (keeps the fetch date)."""
    d = load(target)
    if not d:
        return None
    d['stars'] = stars
    d['catalog'] = catalog
    d['format'] = _FORMAT                   # the stars were repaired by load()
    paths.write_json_atomic(path_for(target), d, indent=1, default=float)     # v5.23: atomic (as save())
    return path_for(target)


def age_days(d):
    try:
        t = time.mktime(time.strptime(d['fetched'], '%Y-%m-%d %H:%M:%S'))
        return (time.time() - t) / 86400.0
    except Exception:
        return None


def list_stored():
    """[(target, fetched, n_stars, path)] of all stored sequences."""
    out = []
    if not os.path.isdir(paths.AAVSO_SEQUENCES_DIR):
        return out
    for f in sorted(os.listdir(paths.AAVSO_SEQUENCES_DIR)):
        if f.endswith('.json'):
            try:
                with open(os.path.join(paths.AAVSO_SEQUENCES_DIR, f), encoding='utf-8') as fh:
                    d = json.load(fh)
                out.append((d.get('target', f[:-5]), d.get('fetched', ''), len(d.get('stars', [])), os.path.join(paths.AAVSO_SEQUENCES_DIR, f)))
            except (OSError, ValueError):
                continue
    return out
