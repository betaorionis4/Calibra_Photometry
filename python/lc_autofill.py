"""
Light Curves: target and comparison stars from the loaded frames (v5.20).

When frames of a variable that was observed before are loaded, the Light Curves tab takes
- the variable's name from the FITS header (OBJECT, without a trailing band letter) or from
  the file name (NINA/MWT pattern '<name>-<site>-<yyyymmdd>@...', optionally 'RAW-'), and
- the comparison stars of the most recent AAVSO submission file of that variable: the
  ensemble AUIDs from NOTES ('Ensemble of n- AUID AUID ...'), or CNAME for a single
  comparison star, and the check star KNAME.
Magnitudes and positions then come from the locally stored AAVSO sequence of the variable
(python.aavso_sequences), so no query to AAVSO is needed.
"""
import collections
import glob
import os
import re

_FILE_RE = re.compile(r'^(?:RAW-)?(.+?)-\d{3,5}-\d{8}@', re.I)
_BANDS = {'U', 'B', 'V', 'R', 'I', 'L', 'RC', 'IC', 'LUM', 'CV', 'TG', 'TB', 'TR', 'SG', 'SR', 'SI'}
_AUID_RE = re.compile(r'^[0-9A-Z]{3}-[0-9A-Z]{3}-[0-9A-Z]{3}$', re.I)


def var_key(name):
    """Loose key for variable names: case and spaces do not matter, and GCVS zero padding
    neither ('V0530 Cep' = 'V530 Cep' = 'v530cep')."""
    s = re.sub(r'[\s_]+', '', str(name or '')).lower()
    if s.startswith('gcvs') and len(s) > 4:
        s = s[4:]
    return re.sub(r'^v0+(\d)', r'v\1', s)


def name_from_object(obj, filt=''):
    """OBJECT value without a trailing band ('AW Cep B' -> 'AW Cep'); '' if empty."""
    s = str(obj or '').strip()
    if not s:
        return ''
    parts = s.split()
    if len(parts) > 1 and (parts[-1].upper() in _BANDS or (filt and parts[-1].upper() == str(filt).strip().upper())):
        parts = parts[:-1]
    return ' '.join(parts).strip()


def name_from_filename(path):
    """'RAW-V0530 Cep-1402-20261127@195911-030S-B4-B.fts' -> 'V0530 Cep'; '' if no match."""
    m = _FILE_RE.match(os.path.basename(str(path)))
    return m.group(1).strip() if m else ''


def target_from_files(files):
    """files: list of dicts with 'path', 'object', 'filter' (as the File Manager keeps them).
    Returns the most frequent name (header first, then file name) or ''."""
    cnt = collections.Counter()
    for f in files:
        n = name_from_object(f.get('object'), f.get('filter')) or name_from_filename(f.get('path', ''))
        if n:
            cnt[n] += 1
    if not cnt:
        return ''
    # merge spellings of the same star; keep the most frequent spelling
    by_key = collections.defaultdict(collections.Counter)
    for n, k in cnt.items():
        by_key[var_key(n)][n] += k
    best = max(by_key.values(), key=lambda c: sum(c.values()))
    return best.most_common(1)[0][0]


def parse_submission(path, target=None):
    """AAVSO extended file -> {'path', 'mtime', 'name', 'rows': [{'filt', 'ensemble', 'comp', 'check'}]}
    for the rows of `target` (all rows if None). None if not an AAVSO file or no matching row."""
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    if not any(l.upper().startswith('#TYPE=EXTENDED') for l in lines[:5]):
        return None
    delim = ','
    for l in lines[:12]:
        if l.upper().startswith('#DELIM='):
            d_ = l.split('=', 1)[1].strip()
            delim = {'comma': ',', 'tab': '\t', 'semicolon': ';'}.get(d_.lower(), d_ or ',')
    rows = []
    name = None
    tk_ = var_key(target) if target else None
    for l in lines:
        if not l.strip() or l.startswith('#'):
            continue
        c = l.split(delim)
        if len(c) < 15:
            continue
        if tk_ and var_key(c[0]) != tk_:
            continue
        name = name or c[0].strip()
        notes = delim.join(c[14:])
        m = re.search(r'Ensemble of \d+-\s*([^|]*)', notes)
        ens = [a for a in m.group(1).split() if _AUID_RE.match(a)] if m else []
        cname = c[7].strip()
        rows.append({'filt': c[4].strip().upper(), 'ensemble': ens,
                     'comp': cname if cname.upper() not in ('ENSEMBLE', 'NA', '') else '',
                     'check': c[9].strip() if c[9].strip().upper() not in ('NA', '') else ''})
    if not rows:
        return None
    return {'path': path, 'mtime': os.path.getmtime(path), 'name': name, 'rows': rows}


def is_offline(path):
    """True for OneDrive placeholders whose content is not on the disk (opening them downloads)."""
    try:
        return bool(os.stat(path).st_file_attributes & (0x400000 | 0x1000 | 0x40000))
    except (OSError, AttributeError):
        return False


def find_last_submission(target, folders, max_files=3000):
    """Newest AAVSO submission file (aavso_*.txt, searched recursively in `folders`) with
    observations of `target`. Multiband submission files are preferred when they are as new as
    the single-band ones of the same night. Cloud-only files are skipped. Returns the
    parse_submission() dict or None."""
    k = var_key(target)
    if not k:
        return None
    cands = []
    seen = set()
    for d in folders:
        if not d or not os.path.isdir(d):
            continue
        for p in glob.glob(os.path.join(d, '**', 'aavso_*.txt'), recursive=True):
            ap = os.path.normcase(os.path.abspath(p))
            if ap in seen:
                continue
            seen.add(ap)
            # quick name filter on the file name (aavso_V0530_Cep_...); multiband/transformed files too
            stem = re.sub(r'^aavso_', '', os.path.basename(p))
            if var_key(stem.replace('_', ' ')).find(k) != 0:
                continue
            if is_offline(p):
                continue
            cands.append(p)
            if len(cands) >= max_files:
                break
    best = None
    for p in sorted(cands, key=lambda p: (os.path.getmtime(p), 'submission' in os.path.basename(p)), reverse=True):
        d = parse_submission(p, target)
        if d and any(r['ensemble'] or r['comp'] for r in d['rows']):
            best = d
            break
    return best


def comparison_stars(sub, band=None):
    """(ensemble AUIDs, check AUID) of a parsed submission, preferring the rows of `band`."""
    rows = [r for r in sub['rows'] if band and r['filt'] == str(band).upper()] or sub['rows']
    ens = []
    for r in rows:
        for a in (r['ensemble'] or ([r['comp']] if r['comp'] else [])):
            if a not in ens:
                ens.append(a)
    checks = collections.Counter(r['check'] for r in rows if r['check'])
    chk = checks.most_common(1)[0][0] if checks else ''
    return [a for a in ens if a != chk], chk


# ---- own record of the stars used (independent of where the report files are moved later) ----

def record_use(history_file, target, band, ensemble, check, report_path=None, when=None):
    """Store the comparison stars (names/AUIDs) and the check star of a light curve of `target`
    in `band`. Kept per variable and band, the newest entry wins."""
    import json
    import time
    if not target or not ensemble:
        return
    try:
        with open(history_file, encoding='utf-8') as f:
            hist = json.load(f)
    except (OSError, ValueError):
        hist = {}
    k = var_key(target)
    e = hist.setdefault(k, {'name': target, 'bands': {}})
    e['name'] = target
    e['bands'][str(band or '').upper()] = {'ensemble': [a for a in ensemble if a and a != check],
                                           'check': check or '', 'report': report_path or '',
                                           'time': float(when if when is not None else time.time())}
    os.makedirs(os.path.dirname(os.path.abspath(history_file)), exist_ok=True)
    tmp = history_file + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(hist, f, indent=1)
    os.replace(tmp, history_file)


def last_use(history_file, target):
    """The recorded stars of `target` in the same form as parse_submission() (path = report file,
    mtime = time of the newest band), or None."""
    import json
    try:
        with open(history_file, encoding='utf-8') as f:
            e = json.load(f).get(var_key(target))
    except (OSError, ValueError, AttributeError):
        return None
    if not e or not e.get('bands'):
        return None
    rows = [{'filt': b, 'ensemble': list(d.get('ensemble') or []), 'comp': '', 'check': d.get('check', '')}
            for b, d in e['bands'].items() if d.get('ensemble')]
    if not rows:
        return None
    newest = max(e['bands'].values(), key=lambda d: d.get('time', 0))
    return {'path': newest.get('report') or 'Calibra record', 'mtime': newest.get('time', 0),
            'name': e.get('name') or target, 'rows': rows, 'source': 'record'}
