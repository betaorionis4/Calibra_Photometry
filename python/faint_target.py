"""
Faint-target light curves (v4.44): forced photometry at a fixed sky position and
combining of frames.

Why
---
A target near the detection limit (S/N ~ 1-3 per frame) cannot be centroided: the
centroid wanders to noise peaks and the aperture "finds" flux that is not there.
Longer exposures would lose time resolution. Instead every frame is measured
at the SAME sky position with the SAME aperture, and frames are combined
afterwards:

1. Position: WCS position of the target, corrected by the mean offset
   (centroid - WCS) of the reference stars in that frame. The reference stars
   are bright, so this offset is precise; it also checks the WCS (offsets are
   reported per frame).
2. Aperture: one radius for ALL frames and all stars (target, reference and
   check stars) - by default 1.5 x the median FWHM of the selected frames
   (optimal S/N for faint stars). Because target and comparison stars use the
   same aperture in the same frame, the light outside the aperture cancels in
   the ratio.
3. Every frame gives net fluxes (ADU) of target, reference and check stars,
   kept even when the target flux is zero or negative (dropping them would
   bias the faint points).
4. Combining a group of frames = summing the fluxes of every star over the
   group. This is exactly what an aligned stack would give, without
   resampling. The magnitude is computed only after summing; below a chosen
   S/N the point becomes an upper limit ("fainter than").

Groups are chosen by the user: single frames, groups of X consecutive frames
(never across a gap in time, e.g. another night), or any set of frames marked
in the result table.
"""
import os
import numpy as np


# ------------------------------------------------------------------ measuring
_KEEP_BYTES = 1.0e9          # v5.24: frames kept in memory between the two passes (at most ~1 GB)
_FWHM_MEMO = {}              # v5.24: (file, mtime, ensemble, calibration state) -> FWHM


def _cal_state():
    """Bias/flat settings in effect (the FWHM is measured on the calibrated frame)."""
    try:
        from python import master_frames as mf
        return mf.state_tag()
    except Exception:
        return None


def _read_frame(fpath):
    from astropy.io import fits
    from astropy.wcs import WCS
    from python.fastphot import as_float_image
    with fits.open(fpath) as hdul:
        header, data = hdul[0].header, hdul[0].data
        if data is None and len(hdul) > 1:
            header, data = hdul[1].header, hdul[1].data
        if data is None:
            return None, None, None
        if data.ndim == 3:
            data = data[0]
        data = as_float_image(data)
        header = header.copy()
    try:
        from python.master_frames import apply_on_the_fly
        data, _ = apply_on_the_fly(data, header, fpath)
    except Exception:
        pass
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        wcs = WCS(header).celestial          # v5.29: 2-D part (FITS cubes)
    return data, header, wcs


def _jd_mid(header):
    """Mid-exposure JD and exposure time. v5.28: the start time from time_series.frame_start_time,
    as in normal Light Curves (JD / MJD-OBS / MJD / DATE-OBS, a date-only DATE-OBS with TIME-OBS).
    Before, a date-only DATE-OBS gave midnight and a header with only MJD-OBS gave NaN. NaN if the
    frame has no usable time (the frame is then skipped)."""
    from python.time_series import frame_start_time
    try:
        exptime = float(header.get('EXPTIME', 0.0) or 0.0)
    except (TypeError, ValueError):
        exptime = 0.0
    t0 = frame_start_time(header)
    return (float(t0.jd) + exptime / 2.0 / 86400.0) if t0 is not None else np.nan, exptime


def _pix(wcs, ra, dec):
    x, y = wcs.world_to_pixel_values(float(ra), float(dec))
    return float(x), float(y)


def _forced_flux(data, x, y, r_ap, r_in, r_out, g_eff, sky_factor=1.0):
    """Aperture flux at a FIXED position (no centroiding). None if not fully on the image."""
    from photutils.aperture import CircularAperture, CircularAnnulus
    from python.noise import sky_stats, flux_variance
    ny, nx = data.shape
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    if x - r_out < -0.5 or y - r_out < -0.5 or x + r_out > nx - 0.5 or y + r_out > ny - 0.5:
        return None
    ap = CircularAperture((x, y), r=r_ap)
    an = CircularAnnulus((x, y), r_in=r_in, r_out=r_out)
    raw = float(ap.do_photometry(data, method='exact')[0][0])     # v5.29: = aperture_photometry sum, no table
    sky_med, sky_std, n_sky = sky_stats(an.to_mask(method='center').get_values(data), sigma=3.0)
    if not n_sky:
        return None
    net = raw - sky_med * ap.area
    err = float(np.sqrt(flux_variance(net, ap.area, sky_std, n_sky, g_eff, sky_factor)))
    try:                     # v5.28: highest pixel in the aperture (saturation test of reference stars)
        peak = float(np.nanmax(ap.to_mask(method='center').get_values(data)))
    except Exception:
        peak = np.nan
    return {'flux': float(net), 'err': err, 'x': x, 'y': y, 'sky': float(sky_med), 'peak': peak}


def frame_fwhm(data, wcs, stars, box=15):
    """Median FWHM [px] from the (bright) reference stars of a frame (None if not measurable)."""
    try:
        from python.psf_fitting import refine_coordinates_psf
        lst = []
        for k, s in enumerate(stars):
            x, y = _pix(wcs, s['ra'], s['dec'])
            lst.append({'id': f"Ref_{k}", 'x': x + 1.0, 'y': y + 1.0})
        f = refine_coordinates_psf(data, lst, box, 5.0, 60000, 0)
        return float(f) if f and np.isfinite(f) and f > 0 else None
    except Exception:
        return None


def measure_frames(fits_files, target, ensemble, check=None,
                   aperture_radius=5.0, annulus_inner=8.0, annulus_outer=13.0,
                   fwhm_factor=1.5, annulus_inner_gap=2.0, annulus_width=5.0,
                   gain=1.0, stack_mode='average', sky_noise_factor=1.0,
                   max_shift=4.0, initial_radius=15.0,
                   site_lat=0.0, site_long=0.0,
                   cancel_event=None, update_progress=None, log=print,
                   neighbour_mode='none', field=None):
    """
    Forced photometry of `target` in every frame.

    target   : {'ra','dec'} (deg)
    ensemble : list of {'name','ra','dec', ...} - reference stars (needed for the
               position correction; may be empty -> pure WCS position)
    check    : optional {'name','ra','dec'} - measured like the target (forced)
    fwhm_factor > 0 : aperture radius = fwhm_factor x median FWHM of all frames,
                      annulus = radius + annulus_inner_gap ... + annulus_width;
    fwhm_factor <= 0: aperture_radius / annulus_inner / annulus_outer as given.

    Returns (frames, info). frames: list (time order) of dicts with
      file, jd, hjd, exptime, airmass, fwhm, dx, dy (ref offset px), n_off_refs,
      target {'flux','err',...} or None, refs {name: {...}}, check {...} or None
    info: {'r_ap','r_in','r_out','median_fwhm','n_files','n_used','offsets_rms'}
    neighbour_mode (v5.21): 'catalogue' or 'psf' - light of neighbouring stars removed from the fluxes of
    target, reference and check stars (python/neighbours.py; field = catalogue stars in the band).
    """
    from python.noise import effective_gain, stack_count
    from python.fastphot import track_centroid
    from python.time_series import get_hjd, saturation_rule, _header_airmass, unique_star_names
    # v5.29: unique names - the measurements are kept per name (two stars "120" overwrote each other)
    ens = [s for s in unique_star_names(ensemble) if s.get('ra') is not None and s.get('dec') is not None]
    n = len(fits_files)

    # pass 1: FWHM of every frame (only when the aperture follows the seeing)
    fwhms = {}
    # v5.24: frames read in pass 1 are kept for pass 2 up to _KEEP_BYTES (each frame used to be
    # read and calibrated twice), and the FWHM of a frame is remembered for the session.
    kept, kept_bytes = {}, 0
    ens_key = tuple((round(float(s['ra']), 5), round(float(s['dec']), 5)) for s in ens)
    if fwhm_factor and fwhm_factor > 0:
        for i, f in enumerate(fits_files):
            if cancel_event is not None and cancel_event.is_set():
                return [], {}
            if update_progress:
                update_progress(30.0 * i / max(n, 1))
            try:
                fkey = (os.path.abspath(f), os.path.getmtime(f), ens_key, _cal_state())
            except OSError:
                fkey = None
            if fkey is not None and fkey in _FWHM_MEMO:
                fwhms_val = _FWHM_MEMO[fkey]
                if fwhms_val:
                    fwhms[f] = fwhms_val
                continue
            data, hdr, wcs = _read_frame(f)
            if data is None:
                continue
            if kept_bytes + data.nbytes <= _KEEP_BYTES:
                kept[f] = (data, hdr, wcs)
                kept_bytes += data.nbytes
            fw = frame_fwhm(data, wcs, ens) if ens else None
            if fw is None:
                try:
                    fw = float(hdr.get('FWHM')) if hdr.get('FWHM') else None
                except (TypeError, ValueError):
                    fw = None
            if fw:
                fwhms[f] = fw
            if fkey is not None:
                _FWHM_MEMO[fkey] = fw
        med_fwhm = float(np.median(list(fwhms.values()))) if fwhms else None
        if med_fwhm:
            r_ap = fwhm_factor * med_fwhm
            r_in = r_ap + annulus_inner_gap
            r_out = r_in + annulus_width
        else:
            log("Faint target: FWHM not measurable - aperture from Settings used.")
            r_ap, r_in, r_out = aperture_radius, annulus_inner, annulus_outer
    else:
        med_fwhm = None
        r_ap, r_in, r_out = aperture_radius, annulus_inner, annulus_outer
    log(f"Faint target: forced photometry, aperture r = {r_ap:.2f} px, annulus {r_in:.2f}-{r_out:.2f} px"
        + (f" (median FWHM {med_fwhm:.2f} px x {fwhm_factor:g})" if med_fwhm else ""))

    frames = []
    n_sat = {}               # v5.28: reference star -> number of frames in which it is saturated
    flat_tops, rule_levels, rule_texts = [], [], []      # v5.34: saturation level of the run (python/saturation_level.py)
    ref_locked = {}          # name -> last good offset (for tracking)
    p0 = 30.0 if fwhms else 0.0
    for i, f in enumerate(fits_files):
        if cancel_event is not None and cancel_event.is_set():
            log("Operation cancelled by user.")
            break
        if update_progress:
            update_progress(p0 + (100.0 - p0) * i / max(n, 1))
        try:
            data, hdr, wcs = kept.pop(f, None) or _read_frame(f)
            if data is None:
                continue
            if not wcs.has_celestial:
                log(f"  - {os.path.basename(f)}: no WCS (plate-solve first) - skipped")
                continue
            jd, exptime = _jd_mid(hdr)
            if not np.isfinite(jd):
                log(f"  - {os.path.basename(f)}: no observation time in the header "
                    f"(JD, MJD-OBS or DATE-OBS with time of day) - skipped")
                continue
            sat_lev, _sat_txt, _sat_meas = saturation_rule(hdr, stack_mode)
            rule_levels.append(sat_lev)
            if _sat_txt not in rule_texts:
                rule_texts.append(_sat_txt)
                log(f"Faint target: reference stars count as saturated from a peak of {_sat_txt}")
            if not _sat_meas:
                from python.saturation_level import frame_plateaus
                try:
                    flat_tops.extend(v_ for v_, _x, _y in frame_plateaus(data))
                except Exception:
                    pass
            g_eff, _ = effective_gain(gain, {'STACKCNT': stack_count(hdr)}, stack_mode)
            sig_w = max((fwhms.get(f) or med_fwhm or 3.0) / 2.355, 1.0)
            half_box = max(5, int(np.ceil(3 * sig_w)) + 1)
            # reference stars: centroid, offset to WCS, flux at the centroid
            refs, offs, wts = {}, [], []
            for s in ens:
                xw, yw = _pix(wcs, s['ra'], s['dec'])
                ms = max_shift if s['name'] in ref_locked else initial_radius
                xp, yp = (xw + ref_locked[s['name']][0], yw + ref_locked[s['name']][1]) if s['name'] in ref_locked else (xw, yw)
                try:
                    xc, yc, ok = track_centroid(data, xp, yp, ms, sigma_w=sig_w, half_box=half_box)
                except Exception:
                    xc, yc, ok = xp, yp, False
                m = _forced_flux(data, xc, yc, r_ap, r_in, r_out, g_eff, sky_noise_factor)
                if m is None:
                    continue
                m['ok_centroid'] = bool(ok)
                m['dx'], m['dy'] = xc - xw, yc - yw
                # v5.28: a saturated reference star still gives the position offset, but its flux is
                # not used (combine() treats it as not measured in this frame)
                if sat_lev and np.isfinite(m.get('peak', np.nan)) and m['peak'] >= sat_lev:
                    m['saturated'] = True
                    n_sat[s['name']] = n_sat.get(s['name'], 0) + 1
                refs[s['name']] = m
                if ok and m['flux'] > 0 and np.hypot(m['dx'], m['dy']) < max(initial_radius, 1.0):
                    ref_locked[s['name']] = (m['dx'], m['dy'])
                    offs.append((m['dx'], m['dy']))
                    wts.append(max(m['flux'] / max(m['err'], 1e-9), 0.0) ** 2)
            if offs:
                # v5.21: robust - stars whose chart position is off (e.g. 3-4 px for two AAVSO comparison stars
                # of V0464 Cep) must not pull the offset: median, then the weighted mean of the stars that agree
                o_ = np.array(offs, float)
                w = np.asarray(wts, float) if np.sum(wts) > 0 else np.ones(len(offs))
                med_ = np.median(o_, axis=0)
                agree = np.hypot(*(o_ - med_).T) <= max(1.0, 0.3 * 2.355 * sig_w)
                if agree.sum() and w[agree].sum() > 0:
                    dx = float(np.sum(w[agree] * o_[agree, 0]) / np.sum(w[agree]))
                    dy = float(np.sum(w[agree] * o_[agree, 1]) / np.sum(w[agree]))
                else:
                    dx, dy = float(med_[0]), float(med_[1])
            else:
                dx = dy = 0.0
            xt, yt = _pix(wcs, target['ra'], target['dec'])
            tm = _forced_flux(data, xt + dx, yt + dy, r_ap, r_in, r_out, g_eff, sky_noise_factor)
            if tm is None:
                log(f"  - {os.path.basename(f)}: target (or its sky annulus) not on the image - skipped")
                continue
            cm = None
            if check and check.get('ra') is not None:
                xc_, yc_ = _pix(wcs, check['ra'], check['dec'])
                cm = _forced_flux(data, xc_ + dx, yc_ + dy, r_ap, r_in, r_out, g_eff, sky_noise_factor)
            if neighbour_mode in ('catalogue', 'psf'):
                _neighbour_correct(neighbour_mode, data, hdr, wcs, f, ens, refs, tm, cm, field, r_ap,
                                   fwhms.get(f) or med_fwhm or (frame_fwhm(data, wcs, ens) if ens else None),
                                   (dx, dy), g_eff, log, stack_mode=stack_mode)
            lat = hdr.get('SITELAT', site_lat)
            lon = hdr.get('SITELONG', site_long)
            hjd = get_hjd(target['ra'], target['dec'], hdr, lat, lon)
            airmass = _header_airmass(hdr)       # v5.28: NaN if missing or < 1 (as in Light Curves)
            frames.append({'file': os.path.basename(f), 'path': f, 'jd': jd, 'hjd': hjd if hjd else jd,
                           'exptime': exptime, 'airmass': airmass, 'fwhm': fwhms.get(f, med_fwhm or np.nan),
                           'dx': dx, 'dy': dy, 'n_off_refs': len(offs),
                           'target': tm, 'refs': refs, 'check': cm})
        except Exception as e:
            log(f"  - {os.path.basename(f)}: {e}")
    if update_progress:
        update_progress(100)
    frames.sort(key=lambda fr: fr['hjd'])
    # v5.34: frames that saturate below the setting (e.g. MWT frames calibrated by MaxIm on some nights):
    # reference stars at or above 0.95 x the lowest flat-topped star peak of the run count as saturated
    from python.saturation_level import auto_limit
    _auto, _auto_txt = auto_limit(flat_tops, rule_levels)
    if _auto:
        log(f"Faint target: reference stars count as saturated from a peak of {_auto_txt}")
        for fr in frames:
            for nm, m in fr['refs'].items():
                if not m.get('saturated') and np.isfinite(m.get('peak', np.nan)) and m['peak'] >= _auto:
                    m['saturated'] = True
                    n_sat[nm] = n_sat.get(nm, 0) + 1
    from python import time_series as _ts
    _ts.LAST_SAT_RULES['Target'] = rule_texts + ([_auto_txt] if _auto else [])
    for nm, k in sorted(n_sat.items()):
        log(f"Faint target: reference star {nm} saturated in {k} of {n} frames - not used in those frames.")
    if neighbour_mode in ('catalogue', 'psf'):
        # summed over all frames: how much light of neighbours was removed from the target
        f0 = sum(fr['target'].get('flux_ap0', fr['target']['flux']) for fr in frames)
        f1 = sum(fr['target']['flux'] for fr in frames)
        n_c = sum(1 for fr in frames if 'flux_ap0' in fr['target'])
        if f0 > 0 and f1 > 0 and n_c:
            log(f"Faint target: neighbour light ({neighbour_mode}) removed from the target in {n_c} of {len(frames)} "
                f"frames: {-2.5 * np.log10(f1 / f0):+.3f} mag (all frames summed)")
    offs = np.array([[fr['dx'], fr['dy']] for fr in frames if fr['n_off_refs']]) if frames else np.zeros((0, 2))
    info = {'r_ap': r_ap, 'r_in': r_in, 'r_out': r_out, 'median_fwhm': med_fwhm, 'n_files': n,
            'n_used': len(frames),
            'offset_mean': tuple(np.mean(offs, axis=0)) if len(offs) else (np.nan, np.nan),
            'offset_scatter': tuple(np.std(offs, axis=0)) if len(offs) > 1 else (np.nan, np.nan)}
    return frames, info


def _neighbour_correct(mode, data, hdr, wcs, fpath, ens, refs, tm, cm, field, r_ap, fwhm, offset, g_eff, log,
                       stack_mode='average'):
    """v5.21: replace flux/err of target, reference and check stars of one frame by the neighbour-corrected
    values (keeps the aperture values as flux_ap0/err_ap0; 'nb_sub' = subtracted light, 'contam' = PSF)."""
    from python import neighbours as nb
    names = [s['name'] for s in ens if s['name'] in refs]
    mstd = {s['name']: s.get('mag_std') for s in ens}
    items = [dict(refs[n], mag_std=mstd.get(n), fixed=False) for n in names]
    items.append(dict(tm, fixed=True))
    items.append(dict(cm, fixed=True) if cm else None)
    try:
        res, _info = nb.adjust(mode, data, wcs, items, list(range(len(names))), field or [], r_ap, fwhm,
                               offset=offset, gain=g_eff, saturation=nb.saturation_level(data, hdr, stack_mode),
                               key=(fpath, round(float(fwhm), 2)) if fwhm else None, log=log)
    except Exception as e:
        log(f"  - {os.path.basename(fpath)}: neighbour correction failed ({e}) - aperture values kept")
        return
    targets = [refs[n] for n in names] + [tm, cm]
    for m, r in zip(targets, res):
        if m is None or r is None:
            continue
        m['flux_ap0'], m['err_ap0'] = m['flux'], m['err']
        m['flux'], m['err'] = r['flux'], r['err']
        m['nb_sub'] = r.get('sub', m['flux_ap0'] - r['flux'])
        if 'contam' in r:
            m['contam'] = r['contam']


# ------------------------------------------------------------------ grouping
def groups_single(frames):
    return [[i] for i in range(len(frames))]


def groups_consecutive(frames, size, max_gap_factor=5.0):
    """Groups of `size` consecutive frames (time order). A group is closed early at a gap in
    time larger than max_gap_factor x the median frame spacing (e.g. another night), so a
    group never spans a gap. The last group of a run may have fewer frames."""
    size = max(int(size), 1)
    n = len(frames)
    if n == 0:
        return []
    t = np.array([fr['jd'] for fr in frames], dtype=float)
    dt = np.diff(t)
    med = float(np.median(dt)) if dt.size else 0.0
    gap = (dt > max_gap_factor * med) if med > 0 else np.zeros(dt.size, bool)
    groups, cur = [], [0]
    for i in range(1, n):
        if gap[i - 1] or len(cur) >= size:
            groups.append(cur)
            cur = []
        cur.append(i)
    groups.append(cur)
    return groups


def merge_groups(groups, rows):
    """Merge the groups at positions `rows` (e.g. rows selected in the table) into one group."""
    rows = sorted({int(r) for r in rows if 0 <= int(r) < len(groups)})
    if len(rows) < 2:
        return [list(g) for g in groups]
    merged = sorted(i for r in rows for i in groups[r])
    out = [list(g) for k, g in enumerate(groups) if k not in rows]
    out.append(merged)
    return sorted(out, key=lambda g: g[0])


def split_groups(groups, rows):
    """Split the groups at positions `rows` back into single frames."""
    rows = {int(r) for r in rows}
    out = []
    for k, g in enumerate(groups):
        if k in rows:
            out.extend([[i] for i in g])
        else:
            out.append(list(g))
    return sorted(out, key=lambda g: g[0])


# ------------------------------------------------------------------ combining
def group_time(frs):
    """v5.6: time of a combined point = middle between the start of the first exposure and the
    end of the last one (jd/hjd of a frame = mid-exposure). Returns (jd, hjd)."""
    def _t(key):
        lo = min(float(fr[key]) - float(fr.get('exptime') or 0.0) / 172800.0 for fr in frs)
        hi = max(float(fr[key]) + float(fr.get('exptime') or 0.0) / 172800.0 for fr in frs)
        return 0.5 * (lo + hi)
    jd = _t('jd')
    hjd = _t('hjd') if all(fr.get('hjd') is not None and np.isfinite(fr['hjd']) for fr in frs) else jd
    return jd, hjd


def _wmean(vals, errs):
    """Weighted mean (1/err^2) with error max(formal, scatter/sqrt(n) for n >= 3)."""
    v, e = np.asarray(vals, float), np.asarray(errs, float)
    ok = np.isfinite(v) & np.isfinite(e) & (e > 0)
    if not ok.any():
        ok = np.isfinite(v)
        if not ok.any():
            return np.nan, np.nan
        return float(np.mean(v[ok])), (float(np.std(v[ok], ddof=1) / np.sqrt(ok.sum())) if ok.sum() > 1 else np.nan)
    v, e = v[ok], e[ok]
    w = 1.0 / e ** 2
    mu = float(np.sum(w * v) / np.sum(w))
    err = float(1.0 / np.sqrt(np.sum(w)))
    if v.size >= 3:
        err = max(err, float(np.sqrt(np.sum(w * (v - mu) ** 2) / ((v.size - 1) * np.sum(w)))))
    return mu, err


def combine_results(results, groups, lc_mode='calibrated'):
    """
    v5.6: combine groups of NORMAL light-curve points (centroided measurement of every frame,
    from run_time_series_photometry) - no fixed position needed, nothing is measured again.
    Per group the frames' values are averaged in flux space with weights 1/sigma^2 (calibrated:
    10^(-0.4 mag)); error = max(formal, scatter/sqrt(n)). Frames flagged other than OK are left
    out (unless no frame is OK). Time = middle of first start .. last end of exposure.
    A group of one frame is returned unchanged.
    """
    from python.time_series import ut_date, ut_hms
    out = []
    for g in groups:
        frs = [results[i] for i in g]
        if len(frs) == 1:
            r1 = dict(frs[0]); r1.setdefault('n_frames', 1)
            out.append(r1)
            continue
        good = [r for r in frs if str(r.get('flag', 'OK') or 'OK').upper() == 'OK'] or frs
        jd, hjd = group_time(frs)
        rec = {'file': f"{frs[0]['file']} .. {frs[-1]['file']}", 'jd': jd, 'hjd': hjd,
               'date_ut': ut_date(jd), 'ut_mid': ut_hms(jd), 'n_frames': len(good), 'lc_mode': lc_mode,
               't_span_min': round((max(r['jd'] + float(r.get('exptime') or 0) / 172800.0 for r in frs)
                                    - min(r['jd'] - float(r.get('exptime') or 0) / 172800.0 for r in frs)) * 1440.0, 2),
               'exptime': float(sum(float(r.get('exptime') or 0.0) for r in good)), 'flag': 'OK',
               'combined': 'average', 'upper_limit': False, 'mag_limit': np.nan}
        for k in ('airmass', 'fwhm', 'zp_avg', 'n_ensemble'):
            vals = [float(r[k]) for r in good if r.get(k) is not None and np.isfinite(r.get(k, np.nan))]
            rec[k] = float(np.mean(vals)) if vals else np.nan
        zpe = [float(r['zp_err']) for r in good if np.isfinite(r.get('zp_err', np.nan))]
        # v5.23: the zero-point error is mostly common to all frames of a group (catalogue values of
        # the same comparison stars), so it is not divided by sqrt(n) any more (too-small errors before)
        rec['zp_err'] = float(np.sqrt(np.mean(np.square(zpe)))) if zpe else np.nan
        if lc_mode == 'calibrated':
            m = np.array([r.get('mag', np.nan) for r in good], float)
            me = np.array([r.get('mag_err', np.nan) for r in good], float)
            zf = np.array([r.get('zp_err', np.nan) for r in good], float)
            # photon part of each frame's error (the frame error = photon (+) zp), averaged with weights
            mp = np.sqrt(np.clip(me ** 2 - np.where(np.isfinite(zf), zf, 0.0) ** 2, 1e-12, None))
            f = 10 ** (-0.4 * m)
            mu, err = _wmean(f, f * mp / 1.0857)
            rec['mag'] = -2.5 * np.log10(mu) if mu > 0 else np.nan
            e_ph = 1.0857 * err / mu if mu > 0 else np.nan
            rec['mag_err'] = float(np.hypot(e_ph, rec['zp_err'] if np.isfinite(rec['zp_err']) else 0.0)) if np.isfinite(e_ph) else np.nan
            rec['snr'] = mu / err if err and err > 0 else np.nan
            cm = np.array([r.get('check_mag', np.nan) for r in good], float)
            cf = 10 ** (-0.4 * cm[np.isfinite(cm)])
            rec['check_mag'] = -2.5 * np.log10(np.mean(cf)) if cf.size else np.nan
            for k_ in ('comp_inst', 'check_inst'):       # v5.28: instrumental magnitudes (AAVSO CMAG / KMAG)
                v_ = np.array([r.get(k_, np.nan) for r in good], float)
                v_ = 10 ** (-0.4 * v_[np.isfinite(v_)])
                rec[k_] = float(-2.5 * np.log10(np.mean(v_))) if v_.size else np.nan
        else:
            fl = [r.get('flux', np.nan) for r in good]
            fe = [r.get('flux_err', np.nan) for r in good]
            mu, err = _wmean(fl, fe)
            rec.update({'flux': mu, 'flux_err': err, 'flux_unit': good[0].get('flux_unit', ''),
                        'mag': -2.5 * np.log10(mu) if mu > 0 else np.nan,
                        'mag_err': 1.0857 * err / mu if mu > 0 else np.nan,
                        'snr': mu / err if err and err > 0 else np.nan})
            cfx = [r.get('check_flux', np.nan) for r in good]
            cfe = [r.get('check_flux_err', np.nan) for r in good]
            cmu, cerr = _wmean(cfx, cfe)
            rec.update({'check_flux': cmu, 'check_flux_err': cerr,
                        'check_mag': -2.5 * np.log10(cmu) if cmu > 0 else np.nan})
            for k in ('target_adu', 'target_adu_err', 'ens_flux', 'ens_flux_err'):
                vals = [float(r[k]) for r in good if r.get(k) is not None and np.isfinite(r.get(k, np.nan))]
                if vals:
                    rec[k] = float(np.mean(vals))
            rf = {}
            for r in good:
                for n, v in (r.get('ref_fluxes') or {}).items():
                    if v is not None and np.isfinite(v):
                        rf.setdefault(n, []).append(v)
            rec['ref_fluxes'] = {n: float(np.mean(v)) for n, v in rf.items()}
        rm = {}
        for r in good:
            for n, v in (r.get('ref_mags') or {}).items():
                if v is not None and np.isfinite(v):
                    rm.setdefault(n, []).append(v)
        rec['ref_mags'] = {n: float(-2.5 * np.log10(np.mean(10 ** (-0.4 * np.array(v))))) for n, v in rm.items()}
        out.append(rec)
    return out


def _m(f):
    return -2.5 * np.log10(f) if (f is not None and np.isfinite(f) and f > 0) else np.nan


def combine(frames, groups, lc_mode='calibrated', ensemble=None, check=None,
            target_bv=0.0, coeff_term=0.0, flux_per_second=False, snr_limit=3.0, comp_check=True):
    """
    One light-curve point per group (list of frame indices) - fluxes of every star are
    summed over the frames of the group. Result dicts are compatible with
    run_time_series_photometry() (plot, table, CSV, AAVSO report) plus:
      n_frames, t_span_min, frames ('first .. last'), upper_limit, mag_limit,
      wcs_dx/wcs_dy (mean reference-star offset, px).
    A reference star is used in a group only if it was measured (and not saturated) in ALL frames
    of the group.
    v5.28, relative mode: when a reference star is missing in a group, the summed reference flux is
    scaled up by the share the missing stars have in the complete ensemble (median over the frames
    with all stars), as in normal Light Curves (time_series _finalise). Before, the ratio jumped.
    v5.34, calibrated mode with >= 3 comparison stars and comp_check: run-level comparison-star check
    over all groups (python/ensemble_check.py) instead of clipping group by group; report in
    time_series.LAST_COMP_CHECK['Target'].
    """
    from python.time_series import ut_date, ut_hms, unique_star_names
    ens = {s['name']: s for s in unique_star_names(ensemble)}     # v5.29: same unique names as in measure

    def _ok(fr, n):
        m = fr['refs'].get(n)
        return m is not None and not m.get('saturated')
    share = {}
    if lc_mode == 'relative' and ens:
        sh = {n: [] for n in ens}
        for fr in frames:
            if all(_ok(fr, n) and fr['refs'][n]['flux'] > 0 for n in ens):
                tot = sum(fr['refs'][n]['flux'] for n in ens)
                for n in ens:
                    sh[n].append(fr['refs'][n]['flux'] / tot)
        if all(sh.values()):
            share = {n: float(np.median(v)) for n, v in sh.items()}
    out = []
    for g in groups:
        frs = [frames[i] for i in g]
        nfr = len(frs)
        exp = np.array([float(fr['exptime'] or 0.0) for fr in frs])
        jd, hjd = group_time(frs)              # v5.6: middle of first start .. last end
        span = (max(fr['jd'] + fr['exptime'] / 172800.0 for fr in frs)
                - min(fr['jd'] - fr['exptime'] / 172800.0 for fr in frs)) * 1440.0
        Ft = float(sum(fr['target']['flux'] for fr in frs))
        sFt = float(np.sqrt(sum(fr['target']['err'] ** 2 for fr in frs)))
        snr = Ft / sFt if sFt > 0 else 0.0
        names = [n for n in ens if all(_ok(fr, n) for fr in frs)] if ens else []
        R = {n: (float(sum(fr['refs'][n]['flux'] for fr in frs)),
                 float(np.sqrt(sum(fr['refs'][n]['err'] ** 2 for fr in frs)))) for n in names}
        R = {n: v for n, v in R.items() if v[0] > 0}
        chk = None
        if check is not None and all(fr.get('check') for fr in frs):
            chk = (float(sum(fr['check']['flux'] for fr in frs)),
                   float(np.sqrt(sum(fr['check']['err'] ** 2 for fr in frs))))
        am = [fr['airmass'] for fr in frs if np.isfinite(fr.get('airmass', np.nan))]
        rec = {'file': frs[0]['file'] if nfr == 1 else f"{frs[0]['file']} .. {frs[-1]['file']}",
               'date_ut': ut_date(jd), 'ut_mid': ut_hms(jd), 'jd': jd, 'hjd': hjd,
               'n_frames': nfr, 't_span_min': round(span, 2),
               'airmass': float(np.mean(am)) if am else np.nan,
               'exptime': float(exp.sum()), 'lc_mode': lc_mode,
               'target_adu': Ft, 'target_adu_err': sFt, 'snr': snr,
               'fwhm': float(np.nanmean([fr['fwhm'] for fr in frs])),
               'wcs_dx': float(np.mean([fr['dx'] for fr in frs])), 'wcs_dy': float(np.mean([fr['dy'] for fr in frs])),
               'n_ensemble': len(R), 'upper_limit': False, 'mag_limit': np.nan, 'flag': 'OK'}
        lim_flux = max(Ft, 0.0) + snr_limit * sFt        # flux of the "fainter than" limit
        is_lim = snr < snr_limit

        if lc_mode == 'calibrated':
            if not R:
                rec.update({'mag': np.nan, 'mag_err': np.nan, 'check_mag': np.nan, 'zp_avg': np.nan,
                            'zp_err': np.nan, 'ref_mags': {}, 'flag': 'FAILED'})
                out.append(rec)
                continue
            bv_t = target_bv if (target_bv is not None and np.isfinite(target_bv)) else 0.0
            zv = {}
            for n, (F, _) in R.items():
                s = ens[n]
                bv = s.get('bv_std')
                bv = bv if (bv is not None and np.isfinite(bv)) else 0.0
                zv[n] = float(s['mag_std']) - (_m(F) + coeff_term * bv)
            # v5.23: weighted, clipped zero point (python/noise.ensemble_zero_point); before a plain
            # mean with 0.01 for a single star
            from python.noise import ensemble_zero_point
            names_ = list(zv)
            zp, zp_err, keep_ = ensemble_zero_point([zv[n] for n in names_],
                                                    [1.0857 * R[n][1] / R[n][0] if R[n][0] > 0 else np.nan for n in names_])
            zv_all = dict(zv)
            zv = {n: zv[n] for n, k_ in zip(names_, keep_) if k_}
            mag = _m(Ft) + coeff_term * bv_t + zp
            mag_err = float(np.sqrt((1.0857 / snr) ** 2 + zp_err ** 2)) if snr > 0 else np.nan
            # v5.34: all measured stars in ref_mags; per-star values for the run-level check
            rec.update({'zp_avg': zp, 'zp_err': zp_err,
                        'ref_mags': {n: float(ens[n]['mag_std']) - zv_all[n] + zp for n in zv_all},
                        '_zv': {n: (zv_all[n], 1.0857 * R[n][1] / R[n][0]) for n in zv_all if R[n][0] > 0},
                        '_t_err': 1.0857 / snr if snr > 0 else np.nan})
            cm = np.nan
            if chk and chk[0] > 0:
                cs = check if isinstance(check, dict) else {}
                cbv = cs.get('bv_std')
                cbv = cbv if (cbv is not None and np.isfinite(cbv)) else 0.0
                cm = _m(chk[0]) + coeff_term * cbv + zp
            rec['check_mag'] = cm
            # v5.28: instrumental magnitudes of the summed fluxes (AAVSO CMAG / KMAG with one comparison star)
            rec['comp_inst'] = _m(R[names_[0]][0]) if len(ens) == 1 and len(names_) == 1 else np.nan
            rec['check_inst'] = _m(chk[0]) if chk else np.nan
            if is_lim:
                rec.update({'mag': np.nan, 'mag_err': np.nan, 'upper_limit': True,
                            'mag_limit': _m(lim_flux) + coeff_term * bv_t + zp, 'flag': 'LIMIT'})
            else:
                rec.update({'mag': mag, 'mag_err': mag_err})
        else:
            if lc_mode == 'relative':
                if not R:
                    rec.update({'flux': np.nan, 'flux_err': np.nan, 'mag': np.nan, 'mag_err': np.nan,
                                'check_flux': np.nan, 'check_mag': np.nan, 'flag': 'FAILED'})
                    out.append(rec)
                    continue
                S = sum(v[0] for v in R.values())
                sS = float(np.sqrt(sum(v[1] ** 2 for v in R.values())))
                frac = sum(share.get(n, 0.0) for n in R) if share else 1.0
                rec['ens_complete'] = len(R) == len(ens)
                if share and len(R) < len(ens):
                    if not frac > 0.05:
                        rec.update({'flux': np.nan, 'flux_err': np.nan, 'mag': np.nan, 'mag_err': np.nan,
                                    'check_flux': np.nan, 'check_mag': np.nan, 'flag': 'FAILED'})
                        out.append(rec)
                        continue
                    S, sS = S / frac, sS / frac
                y = Ft / S
                sy = float(np.sqrt((sFt / S) ** 2 + (Ft * sS / S ** 2) ** 2))
                rec.update({'flux_unit': 'ratio', 'ens_flux': S / nfr, 'ens_flux_err': sS / nfr})
                if chk:
                    rec['check_flux'] = chk[0] / S
                    rec['check_flux_err'] = float(np.sqrt((chk[1] / S) ** 2 + (chk[0] * sS / S ** 2) ** 2))
                lim = lim_flux / S
                if len(R) >= 2:
                    rec['ref_fluxes'] = {n: R[n][0] / (S - R[n][0]) if S - R[n][0] > 0 else np.nan for n in R}
                else:
                    rec['ref_fluxes'] = {}
            else:   # raw: mean flux per frame, or per second
                if flux_per_second and exp.sum() > 0:
                    scale, unit = 1.0 / exp.sum(), 'ADU/s'
                else:
                    scale, unit = 1.0 / nfr, 'ADU'
                y, sy = Ft * scale, sFt * scale
                lim = lim_flux * scale
                rec['flux_unit'] = unit
                if chk:
                    rec['check_flux'], rec['check_flux_err'] = chk[0] * scale, chk[1] * scale
                rec['ref_fluxes'] = {n: R[n][0] * scale for n in R}
            rec.setdefault('check_flux', np.nan)
            rec.setdefault('check_flux_err', np.nan)
            rec['check_mag'] = _m(rec['check_flux'])
            rec['ref_mags'] = {n: _m(v) for n, v in rec['ref_fluxes'].items()}
            rec.update({'flux': y, 'flux_err': sy})
            if is_lim:
                rec.update({'mag': np.nan, 'mag_err': np.nan, 'upper_limit': True, 'mag_limit': _m(lim), 'flag': 'LIMIT'})
            else:
                rec.update({'mag': _m(y), 'mag_err': 1.0857 * sy / y if y > 0 else np.nan})
        out.append(rec)
    if lc_mode == 'calibrated':
        from python import time_series as _ts
        _ts.LAST_COMP_CHECK.pop('Target', None)
        if comp_check and len(ens) >= 3:
            from python.ensemble_check import apply_to_rows, report_lines
            rows_ = [r for r in out if r.get('_zv')]
            rep_ = apply_to_rows(rows_, {n: s_.get('mag_std_err') for n, s_ in ens.items() if s_.get('mag_std_err')})
            _ts.LAST_COMP_CHECK['Target'] = rep_
            for line in report_lines(rep_):
                print(line)
        for r in out:
            r.pop('_zv', None)
            r.pop('_t_err', None)
    return out
