"""v5.34: run-level check of the comparison stars of a calibrated light curve.

Ensemble differential photometry (Honeycutt, R. K. 1992, PASP 104, 435) assumes that the catalogue
magnitudes of all comparison stars are on one consistent scale. Before 5.34 the stars were only
checked frame by frame (noise.ensemble_zero_point: 3-sigma clipping against the scatter between
the stars). A star whose catalogue value is systematically off was then left out in some frames
and kept in others, which makes the zero point jump from frame to frame. Example: AE UMa,
2026-04-11..13, AAVSO sequence stars 000-BJS-566..569 measured 0.10-0.15 mag brighter than their
sequence values (Calibra logbook, entry v5_33_1).

Here the whole run is used:

1. For every comparison star i and frame f the zero point of the OTHER kept stars is computed
   (weighted mean, weights 1/(err^2 + 0.01^2) as in noise.ensemble_zero_point) and the star's
   offset  d_if = ZP_f(without i) - zv_if  = measured - catalogue magnitude  (zv = catalogue -
   instrumental magnitude).
2. Per star: run offset o_i = weighted mean of d_if (frames more than FRAME_CLIP robust sigma from
   the star's median left out), its error sigma_o = max(scatter / sqrt(n), formal error).
3. Consistency test:  t_i = |o_i| / sqrt(sigma_o^2 + sigma_cat,i^2 + sigma_cat,rest^2)
   with sigma_cat,i the catalogue error of the star (e.g. V_err of the AAVSO sequence; if not
   known CAT_ERR_DEFAULT) and sigma_cat,rest = (sum_j sigma_cat,j^-2)^-1/2 the catalogue error of
   the mean of the other stars. The star with the largest t > RUN_CLIP is left out for the whole
   run, then everything is computed again, until all remaining stars pass, or only MIN_KEEP (2) are
   left (two stars that disagree cannot tell which one is off: both are kept, with a warning).
4. Short-lived outliers (cosmic ray, bad column, a satellite in one frame): every kept star gives an
   estimate of the frame's zero point (zv + its run offset); a star is left out in that frame when its
   estimate is more than FRAME_CLIP times its robust scatter (1.4826 MAD, Rousseeuw & Croux 1993,
   JASA 88, 1273) from the median of the estimates (needs >= 3 kept stars in the frame). 4 sigma: a
   Gaussian point is rejected with probability 6e-5.
5. Zero point per frame: weighted mean of the kept stars of that frame
   (noise.ensemble_zero_point without clipping).
"""
import numpy as np

CAT_ERR_DEFAULT = 0.02   # mag; median V_err of the AAVSO sequence of AE UMa (14 stars: 0.0215)
RUN_CLIP = 3.0           # consistency limit (t) for a whole star
FRAME_CLIP = 4.0         # limit for single frames of a kept star (robust sigma)
FLOOR = 0.01             # mag; weight floor as in noise.ensemble_zero_point
MIN_KEEP = 2             # with two stars left, neither can be identified as the deviating one
MIN_FRAMES = 3           # stars measured in fewer frames are not tested (kept as they are)


def _wmean(z, e):
    w = 1.0 / (np.asarray(e, float) ** 2 + FLOOR ** 2)
    return float(np.sum(w * np.asarray(z, float)) / np.sum(w)), float(np.sqrt(1.0 / np.sum(w)))


def check_run(frames, cat_err=None, run_clip=RUN_CLIP, frame_clip=FRAME_CLIP):
    """frames: list (one entry per frame) of dicts {star name: (zv, err)} - zv = catalogue minus
    (extinction- and colour-corrected) instrumental magnitude, err = photometric error.
    cat_err: {name: catalogue error (mag)}; missing / non-positive -> CAT_ERR_DEFAULT.

    Returns a dict:
      'stars': {name: {'n', 'offset', 'offset_err', 'scatter', 'cat_err', 'cat_err_default', 't',
                       'status' ('kept' | 'excluded' | 'too few frames'), 'n_transient'}}
      'excluded': names left out for the whole run (in the order they were removed)
      'frames': per frame (zp, zp_err, names used) or None if no kept star was measured there
      'undecided': True if the remaining stars still disagree but no star can be singled out
    """
    from python.noise import ensemble_zero_point
    cat_err = cat_err or {}
    names = sorted({n for fr in frames for n in fr})
    nmeas = {n: sum(1 for fr in frames if n in fr and np.isfinite(fr[n][0])) for n in names}
    testable = [n for n in names if nmeas[n] >= MIN_FRAMES]

    def ce(n):
        v = cat_err.get(n)
        return float(v) if (v is not None and np.isfinite(v) and v > 0) else CAT_ERR_DEFAULT

    def offsets(n, kept):
        """d_if against the zero point of the other kept stars; arrays (d, err)."""
        d, e = [], []
        for fr in frames:
            if n not in fr or not np.isfinite(fr[n][0]):
                continue
            oth = [m for m in kept if m != n and m in fr and np.isfinite(fr[m][0])]
            if not oth:
                continue
            zp, zpe = _wmean([fr[m][0] for m in oth], [fr[m][1] for m in oth])
            d.append(zp - fr[n][0])
            e.append(np.hypot(fr[n][1], zpe))
        return np.asarray(d, float), np.asarray(e, float)

    def star_stats(n, kept):
        d, e = offsets(n, kept)
        if d.size == 0:
            return None
        med = np.median(d)
        rs = max(1.4826 * np.median(np.abs(d - med)), 1e-4)
        good = np.abs(d - med) <= frame_clip * rs
        o, oe_formal = _wmean(d[good], e[good])
        ng = int(good.sum())
        scat = float(np.std(d[good], ddof=1)) if ng > 1 else np.nan
        oe = max(scat / np.sqrt(ng), oe_formal) if ng > 1 else oe_formal
        rest = [m for m in kept if m != n]
        ce_rest = float(1.0 / np.sqrt(np.sum([ce(m) ** -2 for m in rest]))) if rest else np.nan
        t = abs(o) / np.sqrt(oe ** 2 + ce(n) ** 2 + (ce_rest if np.isfinite(ce_rest) else 0.0) ** 2)
        return {'n': ng, 'offset': o, 'offset_err': oe, 'scatter': scat, 'robust_sigma': rs,
                'median': float(med), 't': float(t), 'n_transient': int(d.size - ng)}

    kept = list(testable)
    excluded = []
    undecided = False
    while True:
        st = {n: star_stats(n, kept) for n in kept}
        bad = [(s['t'], n) for n, s in st.items() if s is not None and s['t'] > run_clip]
        if not bad:
            break
        if len(kept) <= MIN_KEEP:
            undecided = True
            break
        _, worst = max(bad)
        kept.remove(worst)
        excluded.append(worst)

    stars = {}
    for n in names:
        if n not in testable:
            stars[n] = {'n': nmeas[n], 'offset': np.nan, 'offset_err': np.nan, 'scatter': np.nan, 't': np.nan,
                        'cat_err': ce(n), 'cat_err_default': n not in cat_err, 'status': 'too few frames',
                        'n_transient': 0}
            continue
        s = star_stats(n, kept) or {'n': 0, 'offset': np.nan, 'offset_err': np.nan, 'scatter': np.nan,
                                    't': np.nan, 'n_transient': 0, 'median': np.nan, 'robust_sigma': np.nan}
        s.update({'cat_err': ce(n), 'cat_err_default': not (cat_err.get(n) and cat_err.get(n) > 0),
                  'status': 'kept' if n in kept else 'excluded'})
        stars[n] = s

    # per-frame zero points from the kept stars. Single-frame outliers: every kept star estimates the
    # frame's zero point as zv + its run offset; a star more than frame_clip x its robust scatter from
    # the median of these estimates is left out in that frame (the median is not pulled by the outlier
    # itself). Stars with too few frames are used where they were measured.
    for n in kept:
        stars[n]['n_transient'] = 0
    out_frames = []
    for fr in frames:
        cand = [n for n in kept if n in fr and np.isfinite(fr[n][0]) and np.isfinite(stars[n].get('median', np.nan))]
        use_ = list(cand)
        if len(cand) >= 3:
            est = {n: fr[n][0] + stars[n]['median'] for n in cand}
            m = float(np.median(list(est.values())))
            use_ = [n for n in cand if abs(est[n] - m) <= frame_clip * max(stars[n]['robust_sigma'], fr[n][1])]
            for n in set(cand) - set(use_):
                stars[n]['n_transient'] += 1
            if not use_:
                use_ = list(cand)
        use_ += [n for n in names if n not in testable and n in fr and np.isfinite(fr[n][0])]
        if not use_:
            out_frames.append(None)
            continue
        zp, zpe, _ = ensemble_zero_point([fr[n][0] for n in use_], [fr[n][1] for n in use_], clip=0)
        out_frames.append((zp, zpe, sorted(use_, key=str)))
    return {'stars': stars, 'excluded': excluded, 'frames': out_frames, 'undecided': undecided,
            'run_clip': run_clip, 'frame_clip': frame_clip}


def report_lines(rep, band=''):
    """Text table of a check_run() result (console and '#' lines of the light-curve CSV)."""
    lines = [f"Comparison stars over the whole run (measured - catalogue{(' ' + band) if band else ''}, relative to the other kept "
             f"stars; t = |offset| / sqrt(err^2 + catalogue errors^2), left out if t > {rep['run_clip']:g}):",
             f"  {'star':16s} {'n':>4s} {'offset':>8s} {'+/-':>6s} {'scatter':>7s} {'cat.err':>7s} {'t':>5s}  status"]
    for n, s in sorted(rep['stars'].items(), key=lambda kv: (kv[1]['status'] != 'kept', str(kv[0]))):
        def f(v, w, nd=3):
            return f"{v:{w}.{nd}f}" if v is not None and np.isfinite(v) else ' ' * (w - 2) + 'na'
        ce = f(s['cat_err'], 6) + ('*' if s.get('cat_err_default') else ' ')
        extra = (f" ({s['n_transient']} single frame(s) left out)"
                 if s.get('n_transient') and s['status'] == 'kept' else '')
        lines.append(f"  {str(n):16s} {s['n']:4d} {f(s['offset'], 8)} {f(s['offset_err'], 6)} {f(s['scatter'], 7)} "
                     f"{ce} {f(s['t'], 5, 1)}  {s['status']}{extra}")
    if any(s.get('cat_err_default') for s in rep['stars'].values()):
        lines.append(f"  * catalogue error not known - {CAT_ERR_DEFAULT} mag assumed")
    if rep['excluded']:
        lines.append(f"  Left out for the whole run: {', '.join(rep['excluded'])}")
    if rep['undecided']:
        lines.append("  WARNING: the remaining comparison stars still disagree, but with so few stars none can be "
                     "singled out - check their catalogue values.")
    nf = sum(1 for f_ in rep['frames'] if f_ is None)
    if nf:
        lines.append(f"  {nf} frame(s) without any kept comparison star - no calibrated magnitude there.")
    return lines


def apply_to_rows(rows, cat_err=None):
    """Run check_run() on light-curve rows that carry '_zv' ({name: (zv, err)}) and '_t_err' (the
    target's own magnitude error) and put the new zero points in: mag, mag_limit, check_mag and
    ref_mags move with the zero point, mag_err = sqrt(target error^2 + zero-point error^2),
    n_ensemble = stars used in that row. A row without any kept star loses its calibrated values
    (flag FAILED). Returns the report of check_run()."""
    rep = check_run([r.get('_zv') or {} for r in rows], cat_err)
    for r, fz in zip(rows, rep['frames']):
        _set_zero_point(r, fz)
    return rep


def _set_zero_point(r, fz):
    """Put a new zero point (zp, zp error, names used) into a light-curve row; None = no star left
    (flag FAILED). mag, mag_limit, check_mag and ref_mags move with the zero point."""
    if fz is None:
        r.update({'mag': np.nan, 'mag_err': np.nan, 'check_mag': np.nan, 'zp_avg': np.nan, 'zp_err': np.nan,
                  'n_ensemble': 0, 'flag': 'FAILED'})
        return
    zp, zpe, used = fz
    zp_old = r.get('zp_avg', np.nan)
    if not np.isfinite(zp_old):
        return
    dz = zp - zp_old
    for k in ('mag', 'mag_limit', 'check_mag'):
        if r.get(k) is not None and np.isfinite(r.get(k, np.nan)):
            r[k] = r[k] + dz
    r['ref_mags'] = {n: m + dz for n, m in (r.get('ref_mags') or {}).items()}
    if np.isfinite(r.get('mag', np.nan)):
        r['mag_err'] = float(np.hypot(r.get('_t_err', np.nan), zpe))
    r['zp_avg'], r['zp_err'], r['n_ensemble'] = zp, zpe, len(used)


def recompute_rows(rows):
    """Zero point of each row again from its '_zv' as in the frame loop (noise.ensemble_zero_point with
    its 3-sigma clipping from three stars on) - used when stars were removed afterwards (v5.34:
    saturation limit of the run) and the run-level check does not run."""
    from python.noise import ensemble_zero_point
    for r in rows:
        zv = r.get('_zv') or {}
        if not zv:
            _set_zero_point(r, None)
            continue
        names = list(zv)
        zp, zpe, keep = ensemble_zero_point([zv[n][0] for n in names], [zv[n][1] for n in names])
        _set_zero_point(r, (zp, zpe, [n for n, k in zip(names, keep) if k]))
