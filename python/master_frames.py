"""
Calibration frames: building master bias / dark / flat frames and calibrating
light frames - in files or on the fly (v4.27).

Building masters (build_masters):
    v4.29: the user gives one folder per type - a bias folder, a flat folder and
    (optionally) a dark folder. Every FITS file in such a folder is taken as a frame
    of that type (file names do not matter; a file whose header clearly says it is
    something else, e.g. IMAGETYP = 'Light Frame', is still used - the folder decides -
    and a warning is printed (v4.33; v4.29 left such files out). The
    masters are written into the same folder. Alternatively (v4.27) one mixed
    folder can be given, where the type comes from the FITS header (IMAGETYP /
    FRAME) or from the file/folder names (bias/offset, dark, flat, flat-dark).
    Frames are grouped by image size, binning, gain, offset, and
    filter (flats) or exposure time and temperature (darks). For every group a
    master is written as 32-bit float FITS into the folder of its raw frames:

        master_bias_<nx>x<ny>_bin1_g100_o50.fits
        master_dark_120s_m10C_<nx>x<ny>_bin1_g100_o50.fits
        master_darkflat_2.5s_<...>.fits
        master_flat_L_<nx>x<ny>_bin1_g100_o50.fits      (normalised, median = 1)

    Combination: per-pixel sigma-clipped mean (default; robust median/MAD clipping)
    or median, computed in horizontal strips so that memory stays small. Flats are
    corrected with the matching master flat-dark / dark (same exposure) or the
    master bias, each flat is normalised to its median before combining - so a
    Calibra master flat contains no bias any more and the bias is subtracted only
    once from every light. Masters are built in the order bias -> darks -> flats.
    The header of a master records the number of frames, the combination method
    and a hash of the input files (CALHASH; for flats it includes the hash of the
    subtracted bias/dark master); if a master with the same hash exists it is
    reused, if frames were added/changed (or the bias was rebuilt) it is rebuilt.

Calibrating (Calibrator):
    light_cal = (light - D) / F
    D = master bias, or - only if darks are switched on (option 'use_darks') - the
        master dark of the same exposure (+-5 %) and temperature (+-3 C) (it contains
        the bias), else master bias + (dark - bias) * t_light/t_dark (scaled dark).
    F = master flat of the light's filter (normalised). A master flat made by other
        software is assumed to be bias-subtracted already (option
        'flat_already_sub'); if that option is off and the flat is not normalised,
        the master bias is subtracted from it before normalising.
    Masters must match the light in image size and binning; gain/offset mismatches
    are reported. Pixels saturated in the raw frame keep a value >= the saturation
    limit so that photometry still recognises them.

Library and dates (v5.22):
    A master LIBRARY folder (per instrument setup, searched to any depth) can hold the masters of all
    nights, e.g. <library>/bin2_g100/flats/2026-11-05/master_flat_L_....fits. Masters get DATE-OBS
    (mean of their input frames); without it the date is taken from the path (2026-11-05 / 20261105).
    From all matching masters (size, binning, filter; gain/offset if possible) the one NEAREST IN TIME
    to the light frame is chosen - flats more than FLAT_WARN_DAYS away and lights without any matching
    bias/flat are reported (describe(), pop-up before light curves, line in the light-curve CSV).
    'Build / Update Masters' copies the masters into the library (<library>/bin<b>_g<gain>/<type>/<date>/).

On the fly (apply_on_the_fly): measuring functions (Light Curves, Field
Variables, Data Mining, pipeline) call it after reading a frame; with the option
switched on the frame is calibrated in memory (masters are loaded once and kept),
no calibrated files are written. Frames that were already calibrated (Calibra
'cal_' files, BIASFILE/FLATFILE/CALSTAT keywords, HISTORY entries of calibration
software) are left unchanged.

References (v5.29): Howell, S. B., Handbook of CCD Astronomy, 2nd ed. (2006), ch. 4 (bias, dark, flat
calibration and flat normalisation); Berry, R. & Burnell, J., The Handbook of Astronomical Image
Processing, 2nd ed. (2005) (master frames, median / sigma-clipped combination).
"""
import datetime as _dt
import hashlib
import json
import os
from python import paths
import re
import shutil
import time
import numpy as np
from astropy.io import fits

FRAME_TYPES = ('BIAS', 'DARK', 'DARKFLAT', 'FLAT')
FITS_EXT = ('.fits', '.fit', '.fts')

_KEYS = ('on_the_fly', 'folder', 'bias_folder', 'flat_folder', 'dark_folder', 'mode', 'manual', 'flat_already_sub',
         'sat_limit', 'write_files', 'use_darks', 'library')
FLAT_WARN_DAYS = 3.0          # v5.22: flats further away from the light frame are reported
BIAS_WARN_DAYS = 365.0
LIBRARY_DEPTH = 8
_STATE = {'loaded': False, 'on_the_fly': False, 'folder': '', 'mode': 'auto',
          'bias_folder': '', 'flat_folder': '', 'dark_folder': '',
          'manual': {'bias': '', 'dark': '', 'flat_V': '', 'flat_B': '', 'flat_L': ''},
          'flat_already_sub': True, 'sat_limit': 63000.0, 'write_files': False, 'use_darks': False,
          'library': ''}


def _write_fits_atomic(hdu, path):
    """v5.29: masters and calibrated frames are written to a temporary file and then renamed - an
    interrupted write left a truncated FITS file that was later found and used (or failed to open)."""
    import threading
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    try:
        hdu.writeto(tmp, overwrite=True)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


# ------------------------------------------------------------------ configuration

def _load():
    if _STATE['loaded']:
        return
    _STATE['loaded'] = True
    try:
        with open(paths.CALIBRATION_CONFIG_FILE, encoding='utf-8') as f:
            cfg = json.load(f)
        for k in _KEYS:
            if k in cfg and k != 'manual':
                _STATE[k] = cfg[k]
        _STATE['manual'].update(cfg.get('manual', {}))
    except (OSError, ValueError):
        pass


def configure(save=True, **kw):
    """Set options: on_the_fly, folder (mixed), bias_folder, flat_folder, dark_folder, mode ('auto'|'manual'), manual (dict), flat_already_sub,
    sat_limit. Stored in calibration_config.json (also used by the pipeline without GUI)."""
    _load()
    for k, v in kw.items():
        if k == 'manual' and isinstance(v, dict):
            _STATE['manual'].update({kk: (vv or '') for kk, vv in v.items()})
        elif k in _STATE:
            _STATE[k] = v
    _CAL.reset()
    if save:
        try:
            paths.write_json_atomic(paths.CALIBRATION_CONFIG_FILE, {k: _STATE[k] for k in _KEYS}, indent=2)   # v5.23: atomic
        except OSError as e:
            print(f"Calibration settings could not be saved: {e}")


def get_config():
    _load()
    return {k: (dict(v) if isinstance(v, dict) else v) for k, v in _STATE.items()}


# ------------------------------------------------------------------ frame scanning
_TYPE_WORDS = [('DARKFLAT', ('darkflat', 'dark_flat', 'dark-flat', 'flatdark', 'flat_dark', 'flat-dark', 'flatdarks')),
               ('BIAS', ('bias', 'offset', 'zero')),
               ('DARK', ('dark',)),
               ('FLAT', ('flat', 'skyflat', 'domeflat', 'twilight'))]


def frame_type(header, path='', use_names=True):
    """'BIAS', 'DARK', 'DARKFLAT', 'FLAT', 'LIGHT', 'MASTER' or None.
    use_names=False: only the FITS header (and 'master' in the file name) counts."""
    t = str(header.get('IMAGETYP', header.get('FRAME', header.get('IMAGETYPE', header.get('OBSTYPE', ''))))).strip().lower()
    if 'master' in t or os.path.basename(path).lower().startswith('master'):
        return 'MASTER'
    for typ, words in _TYPE_WORDS:
        if any(w in t.replace(' ', '') for w in words):
            return typ
    if 'light' in t or 'object' in t or 'science' in t:
        return 'LIGHT'
    if not use_names:
        return None
    name = (os.path.basename(os.path.dirname(path)) + '/' + os.path.basename(path)).lower()
    for typ, words in _TYPE_WORDS:
        if any(w in name for w in words):
            return typ
    return None


def _num(header, keys, default=None):
    for k in keys:
        v = header.get(k)
        try:
            if v is not None and str(v).strip() != '':
                return float(v)
        except (TypeError, ValueError):
            continue
    return default


_DATE_IN_PATH = re.compile(r'(?<!\d)(20\d\d)-?(0[1-9]|1[0-2])-?(0[1-9]|[12]\d|3[01])(?!\d)')


def _jd_of(dt_):
    return (dt_ - _dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0 + 2451545.0


def jd_to_date(jd):
    """'YYYY-MM-DD' (UT) of a Julian date."""
    return (_dt.datetime(2000, 1, 1, 12) + _dt.timedelta(days=float(jd) - 2451545.0)).strftime('%Y-%m-%d')


def frame_jd(header, path=''):
    """v5.22: (JD, source) of a frame - DATE-AVG / DATE-OBS / MJD-OBS / JD from the header, else a date
    in the path (2026-11-05 or 20261105, taken at 12 UT); (None, '') if unknown."""
    for k in ('DATE-AVG', 'DATE-OBS', 'DATE_OBS'):
        v = str(header.get(k, '') or '').strip()
        if len(v) >= 10:
            try:
                d_ = _dt.datetime.fromisoformat(v.replace('Z', ''))
                if d_.tzinfo is not None:            # v5.23: '...+00:00' -> naive UT (was a TypeError)
                    d_ = d_.astimezone(_dt.timezone.utc).replace(tzinfo=None)
                return _jd_of(d_), 'header'
            except ValueError:
                pass
    for k, off in (('MJD-OBS', 2400000.5), ('JD', 0.0), ('JD-OBS', 0.0)):
        try:
            v = float(header.get(k))
            if v > 0:
                return v + off, 'header'
        except (TypeError, ValueError):
            pass
    if path:
        for m in reversed(list(_DATE_IN_PATH.finditer(path))):        # the innermost date
            try:
                return _jd_of(_dt.datetime(int(m.group(1)), int(m.group(2)), int(m.group(3)), 12)), 'path'
            except ValueError:
                continue
    return None, ''


def frame_info(path, header=None):
    if header is None:
        header = fits.getheader(path)
        if header.get('NAXIS', 0) < 2:
            try:
                header = fits.getheader(path, 1)
            except Exception:
                pass
    from python.filters import classify_band
    filt = str(header.get('FILTER', header.get('FILTER1', '')) or '').strip() or _filter_from_name(path)
    return {
        'path': path, 'type': frame_type(header, path),
        'shape': (int(header.get('NAXIS2', 0)), int(header.get('NAXIS1', 0))),
        'xbin': int(_num(header, ('XBINNING', 'BINNING'), 1) or 1), 'ybin': int(_num(header, ('YBINNING', 'BINNING'), 1) or 1),
        'gain': _num(header, ('GAIN', 'EGAIN_SET', 'ISOSPEED')), 'offset': _num(header, ('OFFSET', 'BLKLEVEL', 'PEDESTAL')),
        'exptime': _num(header, ('EXPTIME', 'EXPOSURE'), 0.0), 'temp': _num(header, ('CCD-TEMP', 'SET-TEMP', 'CCDTEMP')),
        'filter': filt, 'band': classify_band(filt) or (filt.upper() if filt else ''),
        'mtime': os.path.getmtime(path), 'size': os.path.getsize(path),
        'jd': frame_jd(header, path)[0],
    }


# v5.23: a single letter must be followed by a separator ('flat_V_001', 'Flat-B.fits'); before, a digit
# was enough, so 'V1405Cas_Light_001' gave filter V. Words (Lum, Ha, ...) may still be followed by digits.
_FILT_NAME = re.compile(r'(?:^|[_\-\s.])(?:(lum|luminance|clear|Ha|OIII|SII)(?:mag)?(?=[_\-\s.]|\d|$)'
                        r'|([LVBRGI])(?:mag)?(?=[_\-\s.]|$))', re.IGNORECASE)


def _filter_from_name(path):
    """Filter from the file name when the header has none, e.g. 'flat_V_001.fits' -> 'V',
    'Flat-Lum-003.fit' -> 'L'. The folder name (e.g. .../flats/B/) is tried as well."""
    if not path:
        return ''
    stem = os.path.splitext(os.path.basename(path))[0]
    for cand in (stem, os.path.basename(os.path.dirname(path))):
        for m in _FILT_NAME.finditer(cand):
            f = m.group(1) or m.group(2)
            if f.lower() in ('lum', 'luminance', 'clear'):
                return 'L'
            if len(f) == 1 and not f.isupper():
                continue                      # single letters only as capitals
            return f if len(f) > 1 else f.upper()
    return ''


def scan_folder(folder, max_depth=3, force_type=None, log=None, masters_only=False):
    """Calibration frames (and existing masters) below folder.
    masters_only (v5.29, master list): cloud-only OneDrive files are not opened unless their name looks
    like a master (reading the header of every raw frame downloaded the whole folder).
    force_type ('BIAS', 'FLAT', 'DARK'): v4.29 - every FITS file in the folder is a frame of that
    type, whatever its name; files whose header names another type (e.g. a light frame) are used
    as well, with a warning (v4.33: the folder chosen by the user decides). Masters and Calibra 'cal_' files are recognised as before."""
    out = []
    base = os.path.abspath(folder).rstrip(os.sep).count(os.sep)
    for dp, dn, fn in os.walk(os.path.abspath(folder)):     # v5.23: abspath - 'C:/..' from the folder dialog made the depth limit grow
        if dp.count(os.sep) - base >= max_depth:
            dn[:] = []
        dn[:] = [d for d in dn if not d.startswith('.') and d.lower() not in ('calibrated',)]
        for f in sorted(fn):
            if not f.lower().endswith(FITS_EXT):
                continue
            p = os.path.join(dp, f)
            try:
                if masters_only and 'master' not in f.lower() and _file_key(p) not in _MASTER_SCAN \
                        and paths.is_cloud_only(p):
                    continue                # v5.29: see masters_only
                fi = _frame_info_cached(p)
            except Exception as e:
                (log or print)(f"  (skipped {f}: {e})")
                continue
            if force_type and fi['type'] != 'MASTER':
                if f.lower().startswith('cal_'):
                    continue
                try:
                    ht = frame_type(fits.getheader(p), p, use_names=False)
                except Exception:
                    ht = None
                ok = ht is None or ht == force_type or (force_type == 'DARK' and ht == 'DARKFLAT')
                if not ok:
                    (log or print)(f"  WARNING {f}: header says {ht}, but it is in the {force_type.lower()} folder - "
                                   f"used as {force_type.lower()}")
                fi['type'] = ht if (force_type == 'DARK' and ht == 'DARKFLAT') else force_type
            out.append(fi)
    return out


def _fmt(v, nd=0):
    if v is None:
        return 'x'
    s = f"{v:.{nd}f}" if nd else f"{v:g}"
    return s.replace('-', 'm').replace('.', 'p') if nd else s.replace('-', 'm')


def group_key(fi):
    """Frames that may be combined into one master."""
    base = (fi['type'], fi['shape'], fi['xbin'], fi['ybin'], fi['gain'], fi['offset'])
    if fi['type'] in ('DARK', 'DARKFLAT'):
        t = None if fi['temp'] is None else int(round(fi['temp'] / 2.0) * 2)
        return base + (round(fi['exptime'], 1), t)
    if fi['type'] == 'FLAT':
        # v5.22.1: the filter NAME, not the band - 'B' (RGB) and 'Bmag' (Johnson) on one wheel are different filters
        return base + ((fi['filter'] or '').strip() or fi['band'],)
    return base


def master_name(key):
    typ, shape, xb, yb, gain, off = key[:6]
    tail = f"{shape[1]}x{shape[0]}_bin{xb}" + (f"x{yb}" if yb != xb else "") + f"_g{_fmt(gain)}_o{_fmt(off)}"
    if typ in ('DARK', 'DARKFLAT'):
        exp, t = key[6], key[7]
        return f"master_{typ.lower()}_{exp:g}s_{'' if t is None else _fmt(t) + 'C_'}{tail}.fits"
    if typ == 'FLAT':
        filt = re.sub(r'[^A-Za-z0-9]+', '', str(key[6])) or 'nofilter'
        return f"master_flat_{filt}_{tail}.fits"
    return f"master_bias_{tail}.fits"


def _input_hash(frames):
    h = hashlib.sha1()
    for fi in sorted(frames, key=lambda x: os.path.basename(x['path'])):
        h.update(f"{os.path.basename(fi['path'])}|{fi['size']}|{int(fi['mtime'])}".encode())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ combining
def _read_rows(path, y0, y1, step=1):
    """Rows y0:y1 (every step-th row/column) of a frame as float32, memory-mapped; integer
    data with BZERO/BSCALE are scaled here (astropy cannot memory-map scaled data)."""
    with fits.open(path, memmap=True, do_not_scale_image_data=True) as h:
        hdu = h[0] if h[0].header.get('NAXIS', 0) >= 2 else h[1]
        d = hdu.data
        if d.ndim == 3:
            d = d[0]
        out = np.asarray(d[y0:y1:step, ::step], dtype=np.float32)
        bscale = float(hdu.header.get('BSCALE', 1.0)); bzero = float(hdu.header.get('BZERO', 0.0))
    if bscale != 1.0:
        out *= bscale
    if bzero != 0.0:
        out += bzero
    return out


def combine_frames(paths, method='sigma', sigma=3.0, subtract=None, normalize=False, max_bytes=200e6,
                   progress=None):
    """
    Per-pixel combination of frames (same size) in horizontal strips.
    subtract: 2-D array subtracted from every frame first (bias / flat-dark).
    normalize: divide every frame by its median (flats).
    method: 'sigma' (mean after clipping at sigma * 1.4826*MAD around the median) or 'median'.
    Returns float32 array.
    """
    n = len(paths)
    with fits.open(paths[0], memmap=True, do_not_scale_image_data=True) as h:
        hdu = h[0] if h[0].header.get('NAXIS', 0) >= 2 else h[1]
        ny, nx = int(hdu.header['NAXIS2']), int(hdu.header['NAXIS1'])
    scale = np.ones(n, np.float32)
    if normalize:
        for k, p in enumerate(paths):         # median of each (bias-corrected) frame, from a subsample
            d = _read_rows(p, 0, ny, step=4)
            if subtract is not None:
                d = d - subtract[::4, ::4]
            m = float(np.median(d))
            scale[k] = m if m > 0 else np.nan
        # v5.23: a frame with median <= 0 (an empty frame, a dark in the flat folder) used to make
        # every pixel of the master NaN (np.median of a stack with one NaN frame); calibrate() then
        # replaced NaN by 1, so lights were silently not flat-fielded. Such frames are now left out.
        bad = ~np.isfinite(scale)
        if bad.any():
            for p in [p for p, b in zip(paths, bad) if b]:
                print(f"Left out of the master: {os.path.basename(p)} (median <= 0 after bias subtraction - not a usable flat)")
            paths = [p for p, b in zip(paths, bad) if not b]
            scale = scale[~bad]
            n = len(paths)
            if n == 0:
                raise ValueError("No usable frames (all have median <= 0).")
    rows = int(max(8, min(ny, max_bytes / (4.0 * n * nx))))
    out = np.empty((ny, nx), np.float32)
    for y0 in range(0, ny, rows):
        y1 = min(ny, y0 + rows)
        stack = np.empty((n, y1 - y0, nx), np.float32)
        for k, p in enumerate(paths):
            s = _read_rows(p, y0, y1)
            if subtract is not None:
                s = s - subtract[y0:y1]
            if normalize:
                s = s / scale[k]
            stack[k] = s
        med = np.median(stack, axis=0)
        if method == 'median' or n < 3:
            out[y0:y1] = med if n >= 3 or method == 'median' else stack.mean(axis=0)
        else:
            mad = np.median(np.abs(stack - med), axis=0) * 1.4826
            mad = np.where(mad > 0, mad, np.inf)
            good = np.abs(stack - med) <= sigma * mad
            cnt = good.sum(axis=0)
            s_ = np.where(good, stack, 0).sum(axis=0)
            out[y0:y1] = np.where(cnt > 0, s_ / np.maximum(cnt, 1), med)
        if progress:
            progress(y1 / ny)
    return out


def _write_master(path, data, key, frames, method, extra=None, calhash=None):
    typ = key[0]
    h = fits.Header()
    h['IMAGETYP'] = (f"MASTER {typ}", 'Calibra master frame')
    h['NCOMBINE'] = (len(frames), 'number of combined frames')
    h['COMBMETH'] = ('sigma-clipped mean' if method == 'sigma' else 'median', 'combination')
    h['XBINNING'] = key[2]; h['YBINNING'] = key[3]
    if key[4] is not None:
        h['GAIN'] = key[4]
    if key[5] is not None:
        h['OFFSET'] = key[5]
    if typ in ('DARK', 'DARKFLAT'):
        h['EXPTIME'] = (float(np.median([f['exptime'] for f in frames])), '[s]')
        temps = [f['temp'] for f in frames if f['temp'] is not None]
        if temps:
            h['CCD-TEMP'] = (round(float(np.mean(temps)), 2), '[C] mean of the frames')
    if typ == 'FLAT':
        h['FILTER'] = frames[0]['filter'] or str(key[6])
        h['FLATNORM'] = (True, 'median 1, bias/flat-dark subtracted')
    jds = [f.get('jd') for f in frames if f.get('jd')]
    if jds:                                                  # v5.22: date of the master
        d0 = _dt.datetime(2000, 1, 1, 12) + _dt.timedelta(days=float(np.mean(jds)) - 2451545.0)
        h['DATE-OBS'] = (d0.strftime('%Y-%m-%dT%H:%M:%S'), 'mean time of the input frames (UT)')
    h['CALHASH'] = (calhash or _input_hash(frames), 'hash of the input frames')
    h['CREATOR'] = 'Calibra'
    for k, v in (extra or {}).items():
        h[k] = v
    for f in sorted(frames, key=lambda x: x['path'])[:200]:
        h.add_history(os.path.basename(f['path'])[:70])
    _write_fits_atomic(fits.PrimaryHDU(data=np.asarray(data, np.float32), header=h), path)


def _sources(folder=None, bias_folder=None, flat_folder=None, dark_folder=None):
    """[(folder, forced type or None, max_depth)] of the existing folders, duplicates removed."""
    out, seen = [], set()
    for d, t, depth in ((bias_folder, 'BIAS', 2), (dark_folder, 'DARK', 2), (flat_folder, 'FLAT', 2), (folder, None, 3)):
        if d and os.path.isdir(d):
            key = (os.path.abspath(d), t)
            if key not in seen:
                seen.add(key)
                out.append((d, t, depth))
    return out


def library_path(library, master_path, header=None):
    """v5.22: where a master belongs in the library: <library>/bin<b>_g<gain>/<bias|flats|darks>/<date>/<name>."""
    h = header if header is not None else fits.getheader(master_path)
    t = str(h.get('IMAGETYP', '')).upper() + ' ' + os.path.basename(master_path).upper()
    sub = 'flats' if 'FLAT' in t and 'DARKFLAT' not in t.replace(' ', '') else ('darks' if 'DARK' in t else 'bias')
    try:
        b = int(float(h.get('XBINNING', 1) or 1))
    except (TypeError, ValueError):
        b = 1
    g = h.get('GAIN')
    gtxt = 'gx' if g is None else 'g' + _fmt(float(g))
    jd, _ = frame_jd(h, master_path)
    date = jd_to_date(jd) if jd else 'undated'
    return os.path.join(library, f"bin{b}_{gtxt}", sub, date, os.path.basename(master_path))


def copy_to_library(master_path, library, log=print):
    """v5.22: copy a master into the library (never overwrites a different file of the same name; never deletes).
    Returns the library path or None."""
    if not (library and master_path and os.path.exists(master_path)):
        return None
    dst = library_path(library, master_path)
    if os.path.abspath(dst) == os.path.abspath(master_path):
        return dst
    if os.path.exists(dst):
        try:
            same = fits.getheader(dst).get('CALHASH') == fits.getheader(master_path).get('CALHASH') and \
                fits.getheader(dst).get('CALHASH') is not None
        except Exception:
            same = False
        if same or os.path.getsize(dst) == os.path.getsize(master_path) and \
                os.path.getmtime(dst) >= os.path.getmtime(master_path):
            return dst
        root, ext = os.path.splitext(dst)
        dst = f"{root}_{time.strftime('%Y%m%d%H%M%S')}{ext}"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(master_path, dst)
    log(f"  copied to the library: {os.path.relpath(dst, library)}")
    return dst


def build_masters(folder=None, method='sigma', sigma=3.0, min_frames=3, progress=None, log=print, force=False,
                  bias_folder=None, flat_folder=None, dark_folder=None, library=None):
    """
    Create (or reuse) master frames for all groups of raw calibration frames - in the bias / flat /
    dark folders (v4.29: every FITS file there is of that type) and/or in a mixed folder (type from
    header / names). Every master is written into the folder of its raw frames.
    Returns list of dicts {path, type, key, status ('built'|'reused'|'skipped'), n, note}.
    """
    frames, seen = [], set()
    for d, t, depth in _sources(folder, bias_folder, flat_folder, dark_folder):
        for fi in scan_folder(d, max_depth=depth, force_type=t, log=log):
            ap = os.path.abspath(fi['path'])
            if ap not in seen:
                seen.add(ap)
                frames.append(fi)
    raw = [f for f in frames if f['type'] in FRAME_TYPES]
    groups = {}
    for f in raw:
        groups.setdefault(group_key(f), []).append(f)
    order = {'BIAS': 0, 'DARKFLAT': 1, 'DARK': 2, 'FLAT': 3}
    results = []
    built = {}                    # key -> (path, data) for bias / darkflat (needed for flats)
    keys = sorted(groups, key=lambda k: (order[k[0]], str(k)))
    for gi, key in enumerate(keys):
        fr = sorted(groups[key], key=lambda f: f['path'])
        typ = key[0]
        out_dir = os.path.dirname(fr[0]['path'])
        name = master_name(key)
        out = os.path.join(out_dir, name)
        res = {'path': out, 'type': typ, 'key': key, 'n': len(fr), 'note': ''}
        if len(fr) < min_frames:
            res.update(status='skipped', note=f"only {len(fr)} frame(s) (minimum {min_frames})")
            results.append(res); log(f"{name}: skipped - {res['note']}")
            continue
        sub_path = None
        if typ == 'FLAT':
            sub_path = _find_for_flat(key, fr, built)
        h = _input_hash(fr)
        if sub_path:                  # flats depend on the subtracted master as well
            try:
                h = hashlib.sha1((h + '|' + str(fits.getheader(sub_path).get('CALHASH', os.path.basename(sub_path))))
                                 .encode()).hexdigest()[:16]
            except Exception:
                pass
        if typ == 'FLAT' and not os.path.exists(out) and fr[0].get('band') and fr[0]['band'] != key[6]:
            legacy = os.path.join(out_dir, master_name(key[:6] + (fr[0]['band'],)))   # before v5.22.1: named by band
            try:
                if os.path.exists(legacy) and str(fits.getheader(legacy).get('FILTER', '')).strip() == key[6]:
                    out, name = legacy, os.path.basename(legacy)
                    res['path'] = out
            except Exception:
                pass
        if not force and os.path.exists(out):
            try:
                if fits.getheader(out).get('CALHASH') == h:
                    res['status'] = 'reused'
                    results.append(res); log(f"{name}: up to date ({len(fr)} frames) - reused")
                    if typ in ('BIAS', 'DARKFLAT', 'DARK'):
                        built[key] = out
                    continue
            except Exception:
                pass
        t0 = time.time()
        sub, extra = None, {}
        if typ == 'FLAT':
            if sub_path:
                sub = fits.getdata(sub_path).astype(np.float32)
                extra['FLATCORR'] = (os.path.basename(sub_path)[:60], 'subtracted')
                res['note'] = f"corrected with {os.path.basename(sub_path)}"
            else:
                res['note'] = "WARNING: no master bias or flat-dark found - flats not bias-corrected"
                extra['FLATCORR'] = ('none', 'no bias/flat-dark available')
        log(f"{name}: combining {len(fr)} frames ...")
        data = combine_frames([f['path'] for f in fr], method=method, sigma=sigma, subtract=sub,
                              normalize=(typ == 'FLAT'),
                              progress=(lambda x, gi=gi: progress((gi + x) / len(keys), name)) if progress else None)
        if typ == 'FLAT':
            med = float(np.median(data[::4, ::4]))
            data = data / med if med > 0 else data
        _write_master(out, data, key, fr, method, extra, calhash=h)
        res['status'] = 'built'
        if typ in ('BIAS', 'DARKFLAT', 'DARK'):
            built[key] = out
        log(f"{name}: written ({time.time() - t0:.1f} s){' - ' + res['note'] if res['note'] else ''}")
        results.append(res)
    if library:                                   # v5.22: masters also into the library
        for res in results:
            if res.get('status') in ('built', 'reused'):
                try:
                    res['library'] = copy_to_library(res['path'], library, log=log)
                except Exception as e:
                    log(f"  {os.path.basename(res['path'])}: not copied to the library ({e})")
    if not raw:
        log("No raw bias/dark/flat frames found (bias/flat/dark folders: every FITS file; mixed folder: "
            "type from IMAGETYP or from file/folder names).")
    return results


def _find_for_flat(flat_key, flats, built):          # v5.29: unused results parameter removed
    """Master flat-dark (or dark) with the flats' exposure, else master bias - matching size/bin/gain/offset."""
    shape, xb, yb, gain, off = flat_key[1:6]
    exp = float(np.median([f['exptime'] for f in flats]))
    best = None
    for key, path in built.items():
        if key[1:4] != (shape, xb, yb):
            continue
        same_go = (key[4] == gain or key[4] is None or gain is None) and (key[5] == off or key[5] is None or off is None)
        if not same_go:
            continue
        if key[0] in ('DARKFLAT', 'DARK') and abs(key[6] - exp) <= max(0.05 * exp, 0.05):
            return path
        if key[0] == 'BIAS':
            best = path
    return best


# ------------------------------------------------------------------ master library and selection
def all_folders():
    """Configured calibration folders (bias, flat, dark, mixed) - where masters are looked for
    (v5.22: plus the library, see library_folder())."""
    _load()
    return tuple(d for d in (_STATE['bias_folder'], _STATE['flat_folder'], _STATE['dark_folder'], _STATE['folder']) if d)


def library_folder():
    _load()
    return (_STATE.get('library') or '').strip()


_MASTER_SCAN = {}
_MTYPE_CACHE = {}


def _file_key(p):
    st = os.stat(p)
    return (os.path.abspath(p), st.st_size, int(st.st_mtime))


def _frame_info_cached(p):
    """v5.24: frame_info of a file, remembered for the session by (path, size, mtime) - every
    rebuild of the master list read the headers of all frames in the folders again.
    Returns a copy (callers change 'type')."""
    key = _file_key(p)
    if key not in _MASTER_SCAN:
        _MASTER_SCAN[key] = frame_info(p)
    return dict(_MASTER_SCAN[key])


def _scan_masters_only(folder, max_depth):
    """Like scan_folder, but only files that look like masters by name or IMAGETYP are opened fully
    (a library may also hold raw frames); cached per folder and modification state."""
    out = []
    base = os.path.abspath(folder).rstrip(os.sep).count(os.sep)
    for dp, dn, fn in os.walk(os.path.abspath(folder)):     # v5.23: abspath - 'C:/..' from the folder dialog made the depth limit grow
        if dp.count(os.sep) - base >= max_depth:
            dn[:] = []
        dn[:] = [d for d in dn if not d.startswith('.') and d.lower() not in ('calibrated',)]
        for f in sorted(fn):
            if not f.lower().endswith(FITS_EXT):
                continue
            p = os.path.join(dp, f)
            try:
                st = os.stat(p)
                key = (p, st.st_size, int(st.st_mtime))
                if key not in _MASTER_SCAN and getattr(st, 'st_file_attributes', 0) & 0x441000:
                    continue            # v5.29: cloud-only OneDrive file - not read (would download it)
                if key not in _MASTER_SCAN:
                    _MASTER_SCAN[key] = frame_info(p)
                out.append(_MASTER_SCAN[key])
            except Exception:
                continue
    return out


def find_masters(folder=None, *more, library=None):
    """All master frames (Calibra's, or other software's with IMAGETYP 'Master ...' / name 'master*').
    v5.22: library = folder searched to LIBRARY_DEPTH levels (masters of many nights)."""
    out, seen = [], set()
    infos = []
    for d in (folder,) + more:
        if d and os.path.isdir(d):
            infos += scan_folder(d, masters_only=True)
    if library and os.path.isdir(library):
        infos += _scan_masters_only(library, LIBRARY_DEPTH)
    for fi in infos:
        if fi['type'] != 'MASTER' or os.path.abspath(fi['path']) in seen:
            continue
        seen.add(os.path.abspath(fi['path']))
        try:
            mkey = _file_key(fi['path'])
            imtyp = _MTYPE_CACHE.get(mkey)
            if imtyp is None:                       # v5.24: header read once per file and session
                imtyp = _MTYPE_CACHE[mkey] = str(fits.getheader(fi['path']).get('IMAGETYP', ''))
        except Exception:
            continue
        t = imtyp.upper() + ' ' + os.path.basename(fi['path']).upper()
        if 'DARKFLAT' in t.replace(' ', '').replace('_', '').replace('-', '') or 'FLATDARK' in t.replace('_', '').replace('-', ''):
            mt = 'DARKFLAT'
        elif 'FLAT' in t:
            mt = 'FLAT'
        elif 'DARK' in t:
            mt = 'DARK'
        elif 'BIAS' in t or 'OFFSET' in t:
            mt = 'BIAS'
        else:
            continue
        fi['mtype'] = mt
        out.append(fi)
    return out


def _matches(light, m, strict_go=False):
    if tuple(m['shape']) != tuple(light['shape']) or m['xbin'] != light['xbin'] or m['ybin'] != light['ybin']:
        return False
    if strict_go:
        for k in ('gain', 'offset'):
            if light[k] is not None and m[k] is not None and abs(light[k] - m[k]) > 1e-6:
                return False
    return True


def days_between(light, m):
    """v5.22: master time - light time in days (None if a date is unknown)."""
    a, b = (light or {}).get('jd'), (m or {}).get('jd')
    return None if (a is None or b is None) else float(b) - float(a)


def select_masters(light, masters):
    """Choose (bias, dark, flat, notes) for a light frame (frame_info dict) from find_masters().
    v5.22: of the matching masters the one nearest in time (masters without a date come last);
    a flat more than FLAT_WARN_DAYS away is noted."""
    notes = []
    def _dist(m):
        d = days_between(light, m)
        return (1e9 if d is None else abs(d), 0 if (d is not None and d <= 0) else 1, m['path'])
    def pick(mtype, extra=None):
        cands = [m for m in masters if m['mtype'] == mtype and _matches(light, m)]
        if extra:
            cands = [m for m in cands if extra(m)]
        cands = sorted(cands, key=_dist)
        strict = [m for m in cands if _matches(light, m, strict_go=True)]
        if cands and not strict:
            notes.append(f"{mtype.lower()}: no master with the light's gain/offset - using {os.path.basename(cands[0]['path'])}")
        return (strict or cands or [None])[0], cands
    bias, _ = pick('BIAS')
    exp, temp = light['exptime'] or 0.0, light['temp']
    def dark_ok(m):
        ok = abs((m['exptime'] or 0) - exp) <= max(0.05 * exp, 0.05)
        if ok and temp is not None and m['temp'] is not None:
            ok = abs(m['temp'] - temp) <= 3.0
        return ok
    dark = None
    if _STATE.get('use_darks'):
        dark, _ = pick('DARK', dark_ok)
    if dark is None and _STATE.get('use_darks'):
        _, all_darks = pick('DARK')
        if all_darks and bias is not None:
            # longest dark with a similar temperature for scaling
            cand = [m for m in all_darks if temp is None or m['temp'] is None or abs(m['temp'] - temp) <= 3.0]
            if cand:
                dark = max(cand, key=lambda m: m['exptime'] or 0)
                dark = dict(dark, scaled=True)
                notes.append(f"dark scaled from {dark['exptime']:g} s to {exp:g} s")
    band = light['band']
    # v5.22: a flat of exactly the light's filter NAME first (ED102: 'B' = RGB blue and 'Bmag' = Johnson B are both
    # band B); only if there is none, another filter name of the same band
    fname = str(light['filter'] or '').strip().upper()
    flat, _ = pick('FLAT', lambda m: fname != '' and str(m['filter'] or '').strip().upper() == fname)
    if flat is None:
        flat, _ = pick('FLAT', lambda m: (m['band'] or m['filter']).upper() == (band or light['filter']).upper())
        if flat is not None and fname and str(flat['filter'] or '').strip().upper() != fname:
            notes.append(f"flat of filter '{flat['filter']}' used for '{light['filter']}' (same band, no flat of this filter)")
    if flat is None:
        notes.append(f"no master flat for filter '{light['filter']}'")
    else:
        d = days_between(light, flat)
        if d is None:
            notes.append(f"flat {os.path.basename(flat['path'])}: date unknown")
        elif abs(d) > FLAT_WARN_DAYS:
            notes.append(f"flat {abs(d):.0f} days {'before' if d < 0 else 'after'} the frame")
    if bias is not None:
        d = days_between(light, bias)
        if d is not None and abs(d) > BIAS_WARN_DAYS:
            notes.append(f"bias {abs(d):.0f} days from the frame")
    if bias is None and dark is None:
        notes.append("no master bias" + (" or dark" if _STATE.get('use_darks') else ""))
    return bias, dark, flat, notes


# ------------------------------------------------------------------ calibrating
_CAL_HIST = re.compile(r'calibrat|bias|dark|flat|master', re.IGNORECASE)


def skip_reason(header, path=''):
    """Why a light frame must not be calibrated ('' = calibrate):
    already calibrated (Calibra 'cal_' file, BIASFILE/FLATFILE/DARKFILE/CALSTAT keywords,
    HISTORY of calibration software)."""
    if os.path.basename(path).lower().startswith('cal_'):
        return "already calibrated (cal_ file)"
    for k in ('BIASFILE', 'FLATFILE', 'DARKFILE', 'CALSTAT', 'FLATCORR', 'BIASCORR', 'DARKCORR'):
        if k in header and str(header.get(k)).strip() not in ('', 'F', 'False'):
            return f"already calibrated ({k})"
    try:
        for h in header.get('HISTORY', []):
            if _CAL_HIST.search(str(h)):
                return "already calibrated (HISTORY)"
    except Exception:
        pass
    return ''


def stack_note(header):
    """Warning text for stacks (calibrating after stacking is only an approximation:
    the registration shifts the flat-field pattern between the sub-frames)."""
    for k in ('STACKCNT', 'NCOMBINE', 'NSTACK', 'SNAPSHOT'):
        try:
            n = int(header.get(k, 0) or 0)
        except (TypeError, ValueError):
            n = 0
        if n > 1:
            return (f"stack of {n} frames: calibration after stacking is only approximate "
                    "(better: calibrate the sub-frames before stacking)")
    return ''


class Calibrator:
    """Keeps master frames in memory and calibrates light frames."""

    def __init__(self, max_cached=8):
        self.cache = {}
        self.fnorm = {}
        self.hdr = {}
        self.max_cached = max_cached
        self.masters = None
        self.warned = set()

    def _is_calibra_flat(self, path):
        """Calibra's own master flats are bias-corrected and normalised (FLATNORM)."""
        hdr = self.hdr                  # v5.29: local reference (see reset)
        if path not in hdr:
            try:
                h = fits.getheader(path)
                hdr[path] = bool(h.get('FLATNORM', False)) or str(h.get('CREATOR', '')) == 'Calibra'
            except Exception:
                hdr[path] = False
        return hdr[path]

    def reset(self):
        # v5.29: new objects instead of clear() - a worker in the middle of _load()/library() keeps the
        # old ones and finishes; it no longer gets a KeyError or None when the settings change meanwhile
        self.hdr = {}
        self.cache = {}
        self.fnorm = {}
        self.masters = None
        self.warned = set()

    def _flat_norm(self, flat_p, bias_p):
        """Normalised master flat (median 1, bad pixels 1). v5.29: kept per flat, bias and setting (was
        computed again for every frame, 0.1 s)."""
        fnorm = self.fnorm
        key = (flat_p, bias_p, bool(_STATE['flat_already_sub']))
        Fn = fnorm.get(key)
        if Fn is not None:
            return Fn
        F = self._load(flat_p)
        if not _STATE['flat_already_sub'] and bias_p and not self._is_calibra_flat(flat_p) \
                and float(np.median(F[::8, ::8])) > 1.1:
            F = F - self._load(bias_p)        # flat from other software, not yet bias-subtracted
        med = float(np.median(F[::4, ::4]))
        Fn = F / med if med > 0 else F
        Fn = np.where(np.isfinite(Fn) & (Fn > 0.05), Fn, 1.0)
        if len(fnorm) >= 4:
            try:
                fnorm.pop(next(iter(fnorm)))
            except (StopIteration, KeyError, RuntimeError):
                pass
        fnorm[key] = Fn
        return Fn

    def _load(self, path, adu_scale=True):
        cache = self.cache
        d = cache.get(path)
        if d is None:
            if len(cache) >= self.max_cached:
                try:
                    cache.pop(next(iter(cache)))
                except (StopIteration, KeyError, RuntimeError):
                    pass
            d = fits.getdata(path).astype(np.float32)
            if d.ndim == 3:
                d = d[0]
            # masters stored normalised to 0..1 (e.g. Siril 32-bit) -> ADU (bias/dark only)
            if adu_scale and np.nanmax(d) <= 1.1 and 'FLAT' not in str(fits.getheader(path).get('IMAGETYP', '')).upper() \
                    and 'flat' not in os.path.basename(path).lower():
                d = d * 65535.0
            cache[path] = d
        return d

    def library(self):
        m = self.masters
        if m is None:
            _load()
            m = find_masters(*all_folders(), library=library_folder()) if _STATE['mode'] == 'auto' else []
            self.masters = m
        return m

    def choose(self, light):
        """(bias_path, dark (path, scaled, t_dark), flat_path, notes) for a frame_info dict."""
        _load()
        if _STATE['mode'] == 'manual':
            m = _STATE['manual']
            flat = m.get(f"flat_{light['band']}") or ''
            notes = [] if flat else [f"no manual master flat for filter '{light['filter']}'"]
            dark = (m.get('dark'), False, None) if (m.get('dark') and _STATE.get('use_darks')) else None
            return (m.get('bias') or None), dark, (flat or None), notes
        bias, dark, flat, notes = select_masters(light, self.library())
        d = (dark['path'], bool(dark.get('scaled')), dark['exptime']) if dark else None
        return (bias['path'] if bias else None), d, (flat['path'] if flat else None), notes

    def calibrate(self, data, header, path=''):
        """Returns (calibrated float32 array or None, info dict)."""
        _load()
        light = frame_info(path, header) if path else None
        if light is None:
            return None, {'error': 'no path'}
        bias_p, dark, flat_p, notes = self.choose(light)
        info = {'bias': bias_p, 'dark': dark[0] if dark else None, 'flat': flat_p, 'notes': notes}
        if flat_p is None or (bias_p is None and dark is None):
            info['error'] = "; ".join(notes) or "masters missing"
            return None, info
        raw = np.asarray(data, dtype=np.float32)
        if bias_p and self._load(bias_p).shape != raw.shape:
            info['error'] = "master size differs from the frame"
            return None, info
        if dark is not None:
            dpath, scaled, t_dark = dark
            D = self._load(dpath)
            if scaled and bias_p:
                B = self._load(bias_p)
                f = (light['exptime'] or 0.0) / t_dark if t_dark else 0.0
                D = B + (D - B) * f
        else:
            D = self._load(bias_p)
        cal = (raw - D) / self._flat_norm(flat_p, bias_p)

        sat = float(_STATE['sat_limit'] or 0)
        if sat > 0:
            m = raw >= sat
            if np.any(m):
                cal[m] = np.maximum(cal[m], raw[m])     # saturated pixels stay recognisable
        return cal.astype(np.float32), info


_CAL = Calibrator()


def state_tag():
    """Short tag of the on-the-fly calibration state ('' if off) - part of measurement cache keys."""
    _load()
    if not _STATE['on_the_fly']:
        return ''
    if _STATE['mode'] == 'manual':
        parts = [v for v in _STATE['manual'].values() if v]
    else:
        parts = [m['path'] for m in _CAL.library()]
    sig = "|".join(f"{p}:{os.path.getmtime(p) if os.path.exists(p) else 0}" for p in sorted(parts))
    # v5.23: use_darks and flat_already_sub change the calibrated pixels too - without them a
    # switch of "Use darks" reused measurements made with the old calibration
    return "cal" + hashlib.sha1(f"{_STATE['mode']}|{sig}|{_STATE['sat_limit']}|{bool(_STATE.get('use_darks'))}|"
                                f"{bool(_STATE.get('flat_already_sub'))}".encode()).hexdigest()[:10]


def apply_on_the_fly(data, header, path):
    """Calibrate a frame in memory if the option is on. Returns (data, calibrated_flag)."""
    _load()
    if not _STATE['on_the_fly']:
        return data, False
    why = skip_reason(header, path)
    if why:
        key = (os.path.dirname(path), why.split(' (')[0][:20])
        if key not in _CAL.warned:
            _CAL.warned.add(key)
            print(f"Calibration on the fly not applied to {os.path.basename(path)}: {why}.")
        return data, False
    sn = stack_note(header)
    if sn and ('stack', os.path.dirname(path)) not in _CAL.warned:
        _CAL.warned.add(('stack', os.path.dirname(path)))
        print(f"Note ({os.path.basename(path)}): {sn}.")
    try:
        cal, info = _CAL.calibrate(data, header, path)
    except Exception as e:
        cal, info = None, {'error': str(e)}
    if cal is None:
        key = (os.path.dirname(path), info.get('error'))
        if key not in _CAL.warned:
            _CAL.warned.add(key)
            print(f"Calibration on the fly NOT applied to {os.path.basename(path)}: {info.get('error')}")
        return data, False
    return cal, True


_DESCRIBE = {}


def describe(paths, max_files=None):
    """v5.22: which masters the frames get with the current settings (on the fly), for the pop-up before a
    light curve and the line in its CSV. Returns a dict:
      on (bool), n, n_precal, n_missing (no bias or no flat), n_far (flat > FLAT_WARN_DAYS),
      combos [(bias, flat, n, max_days)], missing_notes [...], text (multi-line), short (one line, no commas).
    max_files: check at most this many frames, spread over the list."""
    _load()
    paths = list(paths or [])
    if max_files and len(paths) > max_files:
        paths = [paths[round(i * (len(paths) - 1) / (max_files - 1))] for i in range(max_files)]
        paths = list(dict.fromkeys(paths))
    key = (tuple(paths), state_tag(), _STATE['mode'])
    if key in _DESCRIBE:
        return _DESCRIBE[key]
    out = {'on': bool(_STATE['on_the_fly']), 'n': len(paths), 'n_precal': 0, 'n_missing': 0, 'n_far': 0,
           'combos': [], 'missing_notes': [], 'text': '', 'short': ''}
    if not out['on']:
        out['text'] = out['short'] = "calibration on the fly off (frames measured as loaded)"
        return out
    combos, miss = {}, {}
    for p in paths:
        try:
            h = fits.getheader(p)
            if h.get('NAXIS', 0) < 2:
                h = fits.getheader(p, 1)
        except Exception:
            continue
        if skip_reason(h, p):
            out['n_precal'] += 1
            continue
        light = frame_info(p, h)
        bias_p, dark, flat_p, notes = _CAL.choose(light)
        if flat_p is None or (bias_p is None and dark is None):
            out['n_missing'] += 1
            why = "; ".join(n for n in notes if n.startswith('no ')) or "masters missing"
            miss[why] = miss.get(why, 0) + 1
            continue
        fd = None
        if _STATE['mode'] != 'manual':
            fm = next((m for m in _CAL.library() if m['path'] == flat_p), None)
            fd = days_between(light, fm) if fm else None
        if fd is not None and abs(fd) > FLAT_WARN_DAYS:
            out['n_far'] += 1
        k = (bias_p, flat_p)
        c = combos.setdefault(k, [0, None])
        c[0] += 1
        if fd is not None:
            c[1] = fd if c[1] is None or abs(fd) > abs(c[1]) else c[1]
    out['combos'] = [(b, f, n, d) for (b, f), (n, d) in sorted(combos.items(), key=lambda x: -x[1][0])]
    out['missing_notes'] = [f"{n} frame(s): {w}" for w, n in miss.items()]

    def _lbl(p):
        if not p:
            return 'none'
        m = next((x for x in _CAL.library() if x['path'] == p), None) if _STATE['mode'] != 'manual' else None
        d = jd_to_date(m['jd']) if (m and m.get('jd')) else ''
        return os.path.basename(p) + (f" ({d})" if d else '')
    lines = []
    for b, f, n, d in out['combos']:
        lines.append(f"{n} frame(s): bias {_lbl(b)}; flat {_lbl(f)}"
                     + ("" if d is None else f" - flat {abs(d):.1f} d {'before' if d < 0 else 'after'}"))
    lines += [f"NOT calibrated - {x}" for x in out['missing_notes']]
    if out['n_precal']:
        lines.append(f"{out['n_precal']} frame(s) already calibrated (left as they are)")
    out['text'] = "\n".join(lines) or "no frames"
    sh = []
    for b, f, n, d in out['combos'][:3]:
        fm = next((x for x in _CAL.library() if x['path'] == f), None) if _STATE['mode'] != 'manual' else None
        fdate = jd_to_date(fm['jd']) if (fm and fm.get('jd')) else os.path.basename(f or '')
        sh.append(f"flat {fdate}" + ("" if d is None else f" ({abs(d):.0f} d)"))
    if out['n_missing']:
        sh.append(f"{out['n_missing']} of {out['n']} frames NOT calibrated")
    if out['n_precal']:
        sh.append(f"{out['n_precal']} pre-calibrated")
    out['short'] = ("calibrated on the fly: " + "; ".join(sh)) if sh else "calibrated on the fly"
    out['short'] = out['short'].replace(',', ';')
    _DESCRIBE[key] = out
    return out


def calibrate_to_file(path, out_dir=None, overwrite=False):
    """Calibrate one file and write cal_<name> (32-bit float) to out_dir (default: 'calibrated'
    next to the raw file). Existing results made with the same masters are reused.
    Returns (out_path or None, message)."""
    _load()
    with fits.open(path) as h:
        hdu = h[0] if h[0].data is not None else h[1]
        data, header = hdu.data, hdu.header.copy()
    if data.ndim == 3:
        data = data[0]
    why = skip_reason(header, path)
    if why:
        return None, why + " - skipped"
    out_dir = out_dir or os.path.join(os.path.dirname(path), 'calibrated')
    out = os.path.join(out_dir, "cal_" + os.path.basename(path))
    light = frame_info(path, header)
    bias_p, dark, flat_p, notes = _CAL.choose(light)
    tag = hashlib.sha1("|".join(str(x) for x in (bias_p, dark, flat_p, _STATE['sat_limit'])).encode()).hexdigest()[:12]
    if not overwrite and os.path.exists(out):
        try:
            if fits.getheader(out).get('CALTAG') == tag and os.path.getmtime(out) >= os.path.getmtime(path):
                return out, "up to date - reused"
        except Exception:
            pass
    cal, info = _CAL.calibrate(data, header, path)
    if cal is None:
        return None, info.get('error', 'not calibrated')
    sn = stack_note(header)
    if sn:
        info['notes'] = info['notes'] + [sn]
    for k in ('BZERO', 'BSCALE', 'BLANK'):
        if k in header:
            del header[k]
    header['HISTORY'] = "Calibrated with Calibra (32-bit float)"
    header['BIASFILE'] = os.path.basename(info['bias'] or 'none')[:68]
    if info['dark']:
        header['DARKFILE'] = os.path.basename(info['dark'])[:68]
    header['FLATFILE'] = os.path.basename(info['flat'])[:68]
    header['CALSRC'] = (os.path.basename(path)[:68], 'Uncalibrated source file')
    header['CALTAG'] = (tag, 'Calibra masters used')
    if _STATE['sat_limit']:
        header['SATURATE'] = (float(_STATE['sat_limit']), 'raw saturation level (kept in calibrated data)')
    os.makedirs(out_dir, exist_ok=True)
    _write_fits_atomic(fits.PrimaryHDU(data=cal, header=header), out)
    return out, "calibrated" + (" (" + "; ".join(info['notes']) + ")" if info['notes'] else "")
