"""
Central filter classification for Calibra (v4.15).

Before v4.15 the B/V decision was made in five different ways across the code
(e.g. ``'B' in FILTER``), so a filter called "Bessell V" or "Baader V" was
treated as B, and a file could be counted as B in one tab and as V in another.
All code should now call :func:`classify_filter`.
"""
import re

_SPLIT = re.compile(r'[^A-Z0-9]+')

# v5.32: AAVSO filter codes of the green, blue and red channels of a colour (OSC/DSLR) camera and the
# Johnson-Cousins band whose comparison magnitudes are used for them (AAVSO DSLR Observing Manual)
TRICOLOUR = {'TG': 'V', 'TB': 'B', 'TR': 'R'}


def photometric_band(code):
    """v5.32: band of the comparison magnitudes for a Light Curves filter code: TG -> V, TB -> B, TR -> R,
    anything else upper-cased unchanged (L stays L; it is handled as V where needed)."""
    c = str(code or '').strip().upper()
    return TRICOLOUR.get(c, c)


def classify_filter(filt, v_key="Vmag", b_key="Bmag"):
    """
    Map a FITS FILTER value to 'V', 'B' or None (unknown / other band).

    Rules, in order (case-insensitive):
      1. Exact match with the user's V / B keyword (Settings -> Filter mapping).
      2. The filter is just 'V' or 'B'.
      3. The keyword (>= 2 characters) is contained in the filter string,
         e.g. keyword 'Vmag' matches 'Vmag_2'.
      4. A separate word 'V' or 'B' in the filter string, e.g. 'Bessell V',
         'Baader V', 'Johnson-B'. (A lone letter 'B' inside 'Bessell' does NOT count.)
      5. Names starting with 'JOHNSON'/'BESSELL' followed by V or B (e.g. 'JohnsonV').
    """
    f = str(filt or '').strip().upper()
    if not f:
        return None
    # v5.32: AAVSO tri-colour codes of one-shot-colour cameras (osc_splitter): green -> V, blue -> B
    # (calibrated against catalogue V / B; reported as TG / TB, see TRICOLOUR)
    if f in TRICOLOUR and TRICOLOUR[f] in ('V', 'B'):
        return TRICOLOUR[f]
    v = str(v_key or '').strip().upper()
    b = str(b_key or '').strip().upper()

    # 1. exact keyword
    if v and f == v:
        return 'V'
    if b and f == b:
        return 'B'
    # 2. single letter; v5.22.1: also 'Vmag' / 'Bmag' (NINA, ED102) whatever the keywords of the active setup are
    if f in ('V', 'B'):
        return f
    m = re.fullmatch(r'([VB])[_\- ]?MAG', f)
    if m:
        return m.group(1)
    # 3. keyword contained (only meaningful for keywords of >= 2 characters)
    v_in = bool(v) and len(v) >= 2 and v in f
    b_in = bool(b) and len(b) >= 2 and b in f
    if v_in and not b_in:
        return 'V'
    if b_in and not v_in:
        return 'B'
    if v_in and b_in:  # both contained: prefer the longer (more specific) keyword
        return 'V' if len(v) >= len(b) else 'B'
    # 4. separate word V / B
    tokens = [t for t in _SPLIT.split(f) if t]
    has_v, has_b = 'V' in tokens, 'B' in tokens
    if has_v and not has_b:
        return 'V'
    if has_b and not has_v:
        return 'B'
    # 5. JohnsonV / BessellB style
    for prefix in ('JOHNSON', 'BESSELL', 'BESSEL'):
        if f.startswith(prefix) and f[len(prefix):] in ('V', 'B'):
            return f[len(prefix):]
    return None


def filter_band(filt, v_key="Vmag", b_key="Bmag", default='V'):
    """Like classify_filter but returns *default* for unknown filters."""
    band = classify_filter(filt, v_key, b_key)
    return band if band else default


_L_NAMES = ('L', 'LMAG', 'L_MAG', 'LUM', 'LUMINANCE', 'LUMINANCEFILTER', 'LRGB_L', 'IR-CUT', 'UVIR', 'UV-IR', 'UVIRCUT',
            'UVIR-CUT', 'UV-IR-CUT', 'UVIRCUTFILTER')


BANDS = ('U', 'B', 'V', 'R', 'I')       # v5.3: Johnson-Cousins bands Calibra calibrates
# names that are NOT Johnson-Cousins although they contain a band letter
_NOT_JC = re.compile(r"SLOAN|SDSS|PAN-?STARRS|\bPS1\b|'|\bRED\b|\bGREEN\b|\bBLUE\b|H-?ALPHA|\bHA\b|OIII|SII|"
                     r"\bRP\b|\bGP\b|\bIP\b|\bUP\b|\bZP\b|\bSR\b|\bSI\b|\bSU\b|\bSG\b|\bSZ\b")


def _classify_uri(f, u_key, r_key, i_key):
    """v5.3: 'U', 'R', 'I' or None for an upper-case filter name (Johnson-Cousins only;
    MWT 'Red' is the RGB red filter, 'Sloan r' / "r'" are Sloan filters)."""
    keys = {'U': str(u_key or '').strip().upper(), 'R': str(r_key or '').strip().upper(),
            'I': str(i_key or '').strip().upper()}
    for b, k in keys.items():                   # 1. exact keyword
        if k and f == k:
            return b
    if _NOT_JC.search(f):
        return None
    if f in ('U', 'R', 'I', 'RC', 'IC', 'RJ', 'IJ'):  # 2. single letter / Cousins Rc, Ic
        return f[0]
    m = re.fullmatch(r'([URI])[_\- ]?MAG', f)          # v5.22.1: 'Umag', 'Rmag', 'Imag'
    if m:
        return m.group(1)
    hits = [b for b, k in keys.items() if k and len(k) >= 2 and k in f]   # 3. keyword contained
    if len(hits) == 1:
        return hits[0]
    tokens = [t for t in _SPLIT.split(f) if t]  # 4. separate word: 'Baader R', 'Johnson-U', 'Cousins Ic'
    found = {t[0] for t in tokens if t in ('U', 'R', 'I', 'RC', 'IC')}
    if len(found) == 1:
        return found.pop()
    for prefix in ('JOHNSON', 'BESSELL', 'BESSEL', 'COUSINS'):   # 5. JohnsonU / BessellR / CousinsI
        if f.startswith(prefix) and f[len(prefix):] in ('U', 'R', 'I', 'RC', 'IC'):
            return f[len(prefix)]
    return None


def classify_band(filt, v_key="Vmag", b_key="Bmag", l_key="L", u_key="U", r_key="R", i_key="I"):
    """
    v4.23: like classify_filter, but also recognises the luminance (L) filter.
    v5.3: also the Johnson-Cousins U, R, I filters. Returns 'U', 'B', 'V', 'R', 'I', 'L' or None.
    L = the user's L keyword (Settings), or names such as 'L', 'Lum', 'Luminance',
    'UV/IR-cut' (also as a separate word, e.g. 'Baader L'). RGB filters ('Red', 'Green',
    'Blue') and Sloan filters ('Sloan r', "r'") are not Johnson-Cousins bands (None).
    classify_filter itself is unchanged (it is used where only B/V make sense).
    """
    f = str(filt or '').strip().upper()
    if not f:
        return None
    if f in TRICOLOUR:                          # v5.32: TG / TB / TR of colour cameras
        return TRICOLOUR[f]
    uri = _classify_uri(f, u_key, r_key, i_key)
    if uri and any(str(k or '').strip().upper() == f for k in (u_key, r_key, i_key)):
        return uri                             # the user's own U/R/I keyword wins
    if not _NOT_JC.search(f) or f in (str(v_key or '').upper(), str(b_key or '').upper()):
        band = classify_filter(filt, v_key, b_key)
        if band:
            return band
    if uri:
        return uri
    lk = str(l_key or '').strip().upper()
    if lk and (f == lk or (len(lk) >= 2 and lk in f)):
        return 'L'
    compact = re.sub(r'[^A-Z0-9_-]', '', f)
    if compact in _L_NAMES or f in _L_NAMES:
        return 'L'
    tokens = [t for t in _SPLIT.split(f) if t]
    if any(t in ('L', 'LUM', 'LUMINANCE') for t in tokens):
        return 'L'
    return None
