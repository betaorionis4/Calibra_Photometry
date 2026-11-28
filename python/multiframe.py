"""
Multi-frame photometry (v5.3, step B of the UBVRI plan): combine the pipeline results of
several frames of the same filter and field instead of stacking the images.

Every frame has been measured by the pipeline on its own (star detection, centroids, WCS
positions, aperture photometry; output targets_auto_<frame>.csv). Here:

1. stars are matched between the frames by sky position;
2. each frame is put on the scale of a reference frame (the one with the most good stars):
   offset = weighted median of (m_frame - m_ref) of the stars measured well in both - this
   absorbs exposure time, transparency and airmass differences;
3. per star, the good measurements (not saturated, not blended, below the peak limit, finite
   error) are averaged with weights 1/sigma^2 (sigma includes the offset error); outliers
   (> clip x sigma) are rejected; the error is the larger of the formal error and the scatter
   between the frames (if >= 3 frames);
4. the result is written in the pipeline's CSV format (so Differential Photometry and the
   colour-coefficient fit can use it like a single frame) and calibrated against the
   reference catalogue like a frame.

A bright star saturated in the long exposures comes from the short ones, a faint star is
dominated by the long ones; frames with the same exposure time are all used (same S/N gain
as a stack, without resampling).
"""
import csv
import os

import numpy as np

MATCH_ARCSEC = 2.0     # default tolerance for matching the same star between frames
CLIP = 3.0             # outlier rejection in units of the measurement's sigma
SIGMA_FLOOR = 0.005    # added in quadrature to each measurement (flat-field / aperture residuals)
MIN_OFFSET_STARS = 5


def _f(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def read_frame_csv(path):
    """Measurements of one pipeline CSV: list of dicts with ra, dec, m, e, good, row."""
    out = []
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            ra, dec, m, e = _f(r.get('ra_deg')), _f(r.get('dec_deg')), _f(r.get('mag_inst')), _f(r.get('mag_inst_err'))
            if not (np.isfinite(ra) and np.isfinite(dec) and np.isfinite(m)):
                continue
            bad = (str(r.get('saturated', '')).strip().lower() in ('yes', 'true', '1')
                   or str(r.get('blended', '')).strip().lower() in ('yes', 'true', '1'))
            out.append({'ra': ra, 'dec': dec, 'm': m, 'e': e if np.isfinite(e) and e > 0 else np.nan,
                        'peak': _f(r.get('peak_raw')), 'bad': bad, 'row': r})
    return out


def _match(master_ra, master_dec, ra, dec, tol_arcsec):
    """Index into master for each (ra, dec) or -1 (nearest within tol)."""
    if len(master_ra) == 0 or len(ra) == 0:
        return np.full(len(ra), -1, int)
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    cm = SkyCoord(np.asarray(master_ra) * u.deg, np.asarray(master_dec) * u.deg)
    cf = SkyCoord(np.asarray(ra) * u.deg, np.asarray(dec) * u.deg)
    idx, d2d, _ = cf.match_to_catalog_sky(cm)
    idx = np.where(d2d.arcsec < tol_arcsec, idx, -1)
    # one measurement per master star: keep the closest if two frame stars hit the same one
    seen = {}
    for k, (i, d) in enumerate(zip(idx, d2d.arcsec)):
        if i < 0:
            continue
        if i in seen and d2d.arcsec[seen[i]] <= d:
            idx[k] = -1
        else:
            if i in seen:
                idx[seen[i]] = -1
            seen[i] = k
    return idx


def _wmedian(x, w):
    o = np.argsort(x)
    x, w = x[o], w[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, 0.5 * c[-1])])


def combine(frames, tol_arcsec=MATCH_ARCSEC, peak_limit=None, clip=CLIP, sigma_floor=SIGMA_FLOOR, log=print):
    """
    frames: list of {'csv': path, 'name': str, 'airmass': float, 'exptime': float} (or lists of
    measurements under 'meas' instead of 'csv'). Returns dict with 'stars' (combined list),
    'ref' (index of the reference frame), 'offsets', 'offset_err', 'n_offset' per frame.
    """
    meas = []
    for fr in frames:
        ms = fr.get('meas') if fr.get('meas') is not None else read_frame_csv(fr['csv'])
        for s in ms:
            if peak_limit and np.isfinite(s.get('peak', np.nan)) and s['peak'] > peak_limit:
                s['bad'] = True
            if not np.isfinite(s['e']):
                s['bad'] = True
        meas.append(ms)
    n_good = [sum(1 for s in ms if not s['bad']) for ms in meas]
    ref = int(np.argmax(n_good))
    # master list: reference frame first, then stars only seen in other frames
    mra = [s['ra'] for s in meas[ref]]
    mdec = [s['dec'] for s in meas[ref]]
    idx_all = [None] * len(meas)
    idx_all[ref] = np.arange(len(meas[ref]))
    for k, ms in enumerate(meas):
        if k == ref:
            continue
        idx = _match(mra, mdec, [s['ra'] for s in ms], [s['dec'] for s in ms], tol_arcsec)
        for j in np.where(idx < 0)[0]:
            mra.append(ms[j]['ra']); mdec.append(ms[j]['dec'])
            idx[j] = len(mra) - 1
        idx_all[k] = idx
    nstar = len(mra)
    # table of magnitudes / errors / goodness: frames x stars
    M = np.full((len(meas), nstar), np.nan)
    E = np.full((len(meas), nstar), np.nan)
    G = np.zeros((len(meas), nstar), bool)
    for k, ms in enumerate(meas):
        for j, s in enumerate(ms):
            i = idx_all[k][j]
            M[k, i], E[k, i], G[k, i] = s['m'], s['e'], not s['bad']
    # frame offsets relative to the reference frame
    off = np.zeros(len(meas)); off_err = np.zeros(len(meas)); n_off = np.zeros(len(meas), int)
    for k in range(len(meas)):
        if k == ref:
            n_off[k] = int(G[ref].sum())
            continue
        both = G[k] & G[ref] & (E[k] < 0.05) & (E[ref] < 0.05)
        if both.sum() < MIN_OFFSET_STARS:
            both = G[k] & G[ref]
        d = M[k, both] - M[ref, both]
        if d.size == 0:
            off[k], off_err[k] = np.nan, np.nan
            log(f"Frame {frames[k].get('name', k)}: no star in common with the reference frame - not used.")
            continue
        w = 1.0 / (E[k, both] ** 2 + E[ref, both] ** 2 + sigma_floor ** 2)
        for _ in range(3):                      # robust: weighted median, then clip at 3 MAD
            o_ = _wmedian(d, w)
            mad = 1.4826 * np.median(np.abs(d - o_)) if d.size > 2 else 0.0
            keep = np.abs(d - o_) <= max(3 * mad, 0.02)
            if keep.all() or keep.sum() < 3:
                break
            d, w = d[keep], w[keep]
        off[k] = float(np.sum(w * d) / np.sum(w))
        off_err[k] = float(max(1.0 / np.sqrt(np.sum(w)), (np.std(d, ddof=1) / np.sqrt(d.size)) if d.size > 2 else 0.0))
        n_off[k] = int(d.size)
    stars = []
    for i in range(nstar):
        ok = G[:, i] & np.isfinite(off)
        if not ok.any():
            continue
        m = M[ok, i] - off[ok]
        sig = np.sqrt(E[ok, i] ** 2 + off_err[ok] ** 2 + sigma_floor ** 2)
        fr_ids = np.where(ok)[0]
        use = np.ones(m.size, bool)
        if m.size >= 3:
            # outliers relative to the weighted median (a mean would be pulled by the outlier itself)
            for _ in range(3):
                centre = _wmedian(m[use], 1.0 / sig[use] ** 2)
                new = np.abs(m - centre) <= clip * np.sqrt(sig ** 2 + 0.01 ** 2)
                if new.sum() < 2 or np.array_equal(new, use):
                    break
                use = new
        w = 1.0 / sig[use] ** 2
        mu = float(np.sum(w * m[use]) / np.sum(w))
        err_int = float(1.0 / np.sqrt(np.sum(w)))
        n = int(use.sum())
        if n >= 3:
            chi2 = float(np.sum(w * (m[use] - mu) ** 2) / (n - 1))
            err = err_int * max(1.0, np.sqrt(chi2))
        else:
            chi2, err = np.nan, err_int
        stars.append({'ra_deg': float(mra[i]), 'dec_deg': float(mdec[i]), 'mag_inst': mu, 'mag_inst_err': err,
                      'n_frames': n, 'n_measured': int(np.isfinite(M[:, i]).sum()), 'n_rejected': int(m.size - n),
                      'chi2': chi2, 'frames_used': ";".join(str(frames[fr_ids[j]].get('name', fr_ids[j]))
                                                            for j in np.where(use)[0]),
                      'snr': 1.0857 / err if err > 0 else np.nan})
    return {'stars': stars, 'ref': ref, 'offsets': off, 'offset_err': off_err, 'n_offset': n_off,
            'n_good': n_good}


def write_combined_csv(path, stars, airmass, mag_cal=None):
    """Pipeline CSV format (columns used by Differential Photometry / colour fit) + n_frames etc."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    cols = ['id', 'raw_x', 'raw_y', 'refined_x', 'refined_y', 'ra_deg', 'dec_deg', 'ra_hms', 'dec_dms',
            'peak_adu', 'dao_flux', 'net_flux', 'flux_err', 'snr', 'mag_inst', 'mag_inst_err', 'mag_calibrated',
            'mag_calibrated_err', 'airmass', 'is_variable', 'peak_raw', 'saturated', 'blended', 'n_sky',
            'bkg_median', 'bkg_std', 'n_frames', 'n_measured', 'n_rejected', 'chi2', 'frames_used']
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for k, s in enumerate(stars):
            c = SkyCoord(s['ra_deg'] * u.deg, s['dec_deg'] * u.deg)
            row = {c_: '' for c_ in cols}
            row.update({'id': k + 1, 'ra_deg': f"{s['ra_deg']:.7f}", 'dec_deg': f"{s['dec_deg']:.7f}",
                        'ra_hms': c.ra.to_string(unit='hour', sep='hms', precision=2, pad=True),
                        'dec_dms': c.dec.to_string(unit='deg', sep='dms', precision=1, alwayssign=True, pad=True),
                        'snr': f"{s['snr']:.2f}", 'mag_inst': f"{s['mag_inst']:.4f}",
                        'mag_inst_err': f"{s['mag_inst_err']:.4f}", 'airmass': f"{airmass:.4f}",
                        'is_variable': 'Yes' if s.get('is_variable') else 'No', 'saturated': 'No', 'blended': 'No',
                        'n_frames': s['n_frames'], 'n_measured': s['n_measured'], 'n_rejected': s['n_rejected'],
                        'chi2': f"{s['chi2']:.2f}" if np.isfinite(s['chi2']) else '', 'frames_used': s['frames_used']})
            mc = s.get('mag_calibrated', np.nan)
            if np.isfinite(mc):
                row['mag_calibrated'] = f"{mc:.4f}"
                row['mag_calibrated_err'] = f"{s.get('mag_calibrated_err', np.nan):.4f}"
            w.writerow(row)
    return path


def group_frames(frames, band_of, max_sep_arcmin=10.0):
    """Groups of frames with the same band and pointing (centres within max_sep_arcmin):
    {(band, label): [frame, ...]}; frames need 'band_filter', 'ra', 'dec', 'object'."""
    groups = []
    for fr in frames:
        b = band_of(fr.get('band_filter', '')) or str(fr.get('band_filter', '')).strip() or '?'
        for g in groups:
            if g['band'] != b:
                continue
            dra = (((fr['ra'] - g['ra']) + 180.0) % 360.0 - 180.0) * np.cos(np.radians(g['dec']))   # RA 0/360
            if np.hypot(dra, fr['dec'] - g['dec']) * 60 <= max_sep_arcmin:
                g['frames'].append(fr)
                break
        else:
            groups.append({'band': b, 'ra': fr['ra'], 'dec': fr['dec'], 'object': fr.get('object') or '', 'frames': [fr]})
    return groups


def frame_centre(csv_path):
    ms = read_frame_csv(csv_path)
    if not ms:
        return np.nan, np.nan
    ra = np.radians([s['ra'] for s in ms])            # circular mean: fields across RA 0/360 (NGC 7790)
    ra_c = float(np.degrees(np.arctan2(np.mean(np.sin(ra)), np.mean(np.cos(ra)))) % 360.0)
    return ra_c, float(np.median([s['dec'] for s in ms]))
