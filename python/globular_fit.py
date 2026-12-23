"""
Globular-cluster fit for the Cluster CMD tab (v5.19).

    fit_globular(stars, mask, ...) -> dict (kind='gc')

Old, metal-poor clusters have no main sequence in short exposures; their distance and composition come
from the evolved stars:

1. Horizontal branch (HB): its level V(HB) is a standard candle, M_V(HB) = 0.16 [Fe/H] + 0.84
   (Harris 1996, 2010 edition) -> apparent distance modulus (m-M)_V = V(HB) - M_V(HB).
2. Red-giant branch (RGB): at a given distance its colour and slope depend on the metallicity and the
   reddening. PARSEC isochrones (built-in scaled-solar sets [M/H] -0.4 ... -2.2; [M/H] ~ [Fe/H] + 0.2 for
   alpha-enhanced clusters) are shifted to the HB distance; with E(B-V) fixed the colour gives [M/H]
   (interpolated between the grid values), with [Fe/H] fixed it gives E(B-V); with both free the slope of the
   RGB (residual trend with magnitude) picks the metallicity - weaker, the two are nearly degenerate.
   (The idea of Sarajedini 1994, AJ 107, 618: the "simultaneous reddening and metallicity" method, which
   uses the RGB shape and position relative to the HB - there in V, V-I with empirical relations, here in
   B-V against isochrones. Reference checked v5.29.)
3. Age: only if the main-sequence turn-off (about 3.5 mag below the HB) is measured. 'Vertical method':
   dV = V(TO) - V(HB) compared with the isochrones of the fitted metallicity. (Relative ages with the
   vertical method and a variant of it: Buonanno, Corsi, Pulone, Fusi Pecci & Bellazzini 1998, A&A 333,
   505, "On the relative ages of Galactic globular clusters". Reference checked v5.29.) Otherwise the turn-off
   magnitude expected for 12.6 Gyr is given, with the exposure needed to reach it.
Only B-V with V as magnitude axis.
"""
import numpy as np

ALPHA_MH = 0.2                    # [M/H] = [Fe/H] + 0.2 for [alpha/Fe] ~ +0.3 (Salaris et al. 1993)
AGE_DEFAULT = 10.1                # log(age) for the RGB shape when the age is not measured (12.6 Gyr)


def mv_hb(feh):
    """Absolute V magnitude of the HB (Harris 1996/2010: M_V(HB) = 0.16 [Fe/H] + 0.84)."""
    return 0.16 * feh + 0.84


R_V_HARRIS = 3.1        # v5.23: A_V / E(B-V) used by Harris (1996/2010)


def _kde_peaks(x, grid, bw):
    """Gaussian kernel density of x on grid (bandwidth bw), NOT normalised: the value at a peak is
    about the number of stars within ~1 bandwidth. Returns (density, indices of local maxima)."""
    d = np.exp(-0.5 * ((grid[:, None] - x[None, :]) / bw) ** 2).sum(axis=1)
    pk = [i for i in range(1, len(grid) - 1) if d[i] >= d[i - 1] and d[i] > d[i + 1]]
    return d, pk


def rgb_ridge(V, C, step=0.3):
    """Ridge of the red-giant branch: in magnitude bins the reddest significant peak of the colour
    distribution, then a clipped quadratic C(V). Returns (poly, points) or (None, points)."""
    ok = np.isfinite(V) & np.isfinite(C)
    V, C = V[ok], C[ok]
    if len(V) < 30:
        return None, []
    pts = []
    for v0 in np.arange(np.percentile(V, 0.5), np.percentile(V, 85), step):
        k = (V >= v0) & (V < v0 + step)
        if k.sum() < 6:
            continue
        c = C[k]
        g = np.arange(c.min() - 0.1, c.max() + 0.1, 0.01)
        d, pk = _kde_peaks(c, g, 0.04)
        pk = [i for i in pk if d[i] > 0.3 * d.max()]
        cr = g[max(pk)] if pk else g[int(np.argmax(d))]
        pts.append((v0 + step / 2, cr, int(k.sum())))
    if len(pts) < 4:
        return None, pts
    pv = np.array([p[0] for p in pts]); pc = np.array([p[1] for p in pts]); w = np.sqrt([p[2] for p in pts])
    use = np.ones(len(pv), bool)
    poly = None
    for _ in range(4):
        if use.sum() < 4:
            break
        poly = np.polyfit(pv[use], pc[use], 2, w=w[use])
        r = pc - np.polyval(poly, pv)
        s = max(0.03, 1.4826 * np.median(np.abs(r[use])))
        use = np.abs(r) < 3 * s
    return poly, pts


def find_hb(V, C, poly):
    """HB level: the brightest significant peak of the magnitude distribution of the stars bluer than the RGB
    ridge (by > 0.12 mag), at least 1 mag below the brightest star; then the median of the stars within
    +-0.35 mag of it and 0.12 ... 1.0 mag bluer than the ridge. Returns (V_HB, error, mask) or None."""
    ok = np.isfinite(V) & np.isfinite(C)
    ridge = np.polyval(poly, V)
    vb = np.nanmin(V[ok])
    cand = ok & (C < ridge - 0.12) & (C > ridge - 1.3) & (V > vb + 1.0)
    if cand.sum() < 8:
        return None
    v = V[cand]
    g = np.arange(v.min(), v.max() + 0.02, 0.02)
    d, pk = _kde_peaks(v, g, 0.08)
    # v5.23: the density is a plain sum of kernels (about 'stars per peak'), so a significant HB needs
    # 3 stars; the old limit 3/(0.08 sqrt(2 pi)) ~ 15 was meant for a normalised density
    pk = [i for i in pk if d[i] > 0.35 * d.max() and d[i] > 3.0]
    if not pk:
        return None
    v0 = g[min(pk)]                                       # brightest significant peak
    hb = cand & (np.abs(V - v0) < 0.35) & (C < ridge - 0.12) & (C > ridge - 1.0)
    if hb.sum() < 5:
        return None
    for _ in range(3):
        vh = float(np.median(V[hb]))
        hb = cand & (np.abs(V - vh) < 0.35) & (C < ridge - 0.12) & (C > ridge - 1.0)
    e = float(1.2533 * np.std(V[hb]) / np.sqrt(hb.sum()))
    return vh, e, hb


def _rgb_curve(isos, logage):
    """RGB (label 3) of the isochrone: colour B-V and M_V, sorted from faint to bright."""
    from python import cluster_cmd as cc
    cv = cc.isochrone_curve(isos, logage, 'B', 'V', 'V')
    if cv is None:
        return None
    c, m, lab, _, la = cv
    g = lab == 3
    if g.sum() < 5:
        return None
    o = np.argsort(-m[g])
    return c[g][o], m[g][o]


def _rgb_offsets(V, C, rgb0, dm, curve):
    """Colour offsets of the RGB stars from the isochrone at apparent modulus dm: (median offset, slope of
    the residual with magnitude, scatter, used mask)."""
    ci, mi = curve
    Mv = V - dm
    inside = rgb0 & (Mv > mi.min()) & (Mv < mi.max())
    if inside.sum() < 8:
        return None
    cpred = np.full(len(V), np.nan)
    cpred[inside] = np.interp(Mv[inside], mi[::-1], ci[::-1])
    off = C - cpred
    E = float(np.nanmedian(off[inside]))
    m = inside & (np.abs(off - E) < 0.3)
    for _ in range(4):
        if m.sum() < 8:
            return None
        E = float(np.median(off[m]))
        s = max(0.03, 1.4826 * float(np.median(np.abs(off[m] - E))))
        m = inside & (np.abs(off - E) < max(0.12, 3 * s))
    if m.sum() < 8:
        return None
    p = np.polyfit(V[m], off[m] - E, 1)
    return E, float(p[0]), float(1.4826 * np.median(np.abs(off[m] - E))), m


def fit_globular(stars, mask, band1='B', band2='V', mag_band='V', E_fixed=None, feh_fixed=None, v_hb=None,
                 mh_grid=None, isos_loader=None, _hb_iter=0, _hb_iter_E=0.0):
    """Globular-cluster fit (see the module text). E_fixed: E(B-V) (e.g. from the literature or a dust map);
    feh_fixed: [Fe/H]; v_hb: HB level by hand. With neither E nor [Fe/H] given the RGB slope decides the
    metallicity (weak). Returns a dict with kind='gc'.
    _hb_iter / _hb_iter_E: internal - the second pass with the HB level of the horizontal part and the
    E(B-V) of the first pass (v5.26: passed as an argument, was a module global shared between runs)."""
    from python import cluster_cmd as cc
    if (band1, band2, mag_band) != ('B', 'V', 'V'):
        raise ValueError("the globular-cluster fit needs B-V with V as magnitude axis")
    mask = np.asarray(mask, bool)
    V = np.array([s.get('X2', np.nan) for s in stars], float)
    C = np.array([s.get('C', np.nan) for s in stars], float)
    eC = np.array([s.get('eC', np.nan) for s in stars], float)
    sel = mask & np.isfinite(V) & np.isfinite(C)
    if sel.sum() < 40:
        raise ValueError(f"only {int(sel.sum())} selected stars - at least 40 needed")
    notes = []
    good = sel & (eC < 0.1)
    poly, pts = rgb_ridge(V[good], C[good])
    if poly is None:
        raise ValueError("no red-giant branch found (too few stars with B-V errors < 0.1)")
    # 1. HB level
    if v_hb is not None:
        ridge = np.polyval(poly, V)
        hb = sel & (np.abs(V - v_hb) < 0.35) & (C < ridge - 0.12) & (C > ridge - 1.0)
        V_HB, eV_HB, hb_auto = float(v_hb), 0.05, _hb_iter > 0
        if _hb_iter:
            hb = hb & (C - _hb_iter_E >= 0.0)
            eV_HB = float(1.2533 * np.std(V[hb]) / np.sqrt(max(hb.sum(), 1)))
    else:
        r = find_hb(np.where(good, V, np.nan), np.where(good, C, np.nan), poly)
        if r is None:
            raise ValueError("no horizontal branch found - enter its level by hand (HB level V)")
        V_HB, eV_HB, hb = r
        hb_auto = True
    n_hb = int(hb.sum())
    # 2. RGB stars: from 3 mag above to 1.2 mag below the HB, near the ridge
    ridge = np.polyval(poly, V)
    rgb0 = good & (V > V_HB - 3.2) & (V < V_HB + 1.2) & (np.abs(C - ridge) < 0.3) & ~hb
    if rgb0.sum() < 15:
        raise ValueError(f"only {int(rgb0.sum())} red giants near the ridge - at least 15 needed")
    if mh_grid is None:
        mh_grid = [m for m in cc.builtin_metallicities() if m < -0.05]
    load = isos_loader or (lambda mh: cc.read_isochrones(None, mh=mh))
    curves = {}
    for mh in mh_grid:
        try:
            cv = _rgb_curve(load(mh), AGE_DEFAULT)
        except Exception:
            cv = None
        if cv is not None:
            curves[round(mh, 2)] = cv
    if len(curves) < 2:
        raise ValueError("metal-poor isochrones missing (python/data/isochrones)")
    grid = np.array(sorted(curves))

    def at(mh_):                        # v5.29: unused E_ parameter removed
        feh_ = mh_ - ALPHA_MH
        dm_ = V_HB - mv_hb(feh_)
        # isochrone of the nearest grid value(s): interpolate the offsets linearly in [M/H]
        j = np.searchsorted(grid, mh_)
        j0, j1 = max(0, min(j - 1, len(grid) - 2)), max(1, min(j, len(grid) - 1))
        r0 = _rgb_offsets(V, C, rgb0, dm_, curves[grid[j0]])
        r1 = _rgb_offsets(V, C, rgb0, dm_, curves[grid[j1]])
        if r0 is None or r1 is None:
            return None
        t = float(np.clip((mh_ - grid[j0]) / (grid[j1] - grid[j0]), 0, 1))
        return (r0[0] + t * (r1[0] - r0[0]), r0[1] + t * (r1[1] - r0[1]), r0[2] + t * (r1[2] - r0[2]),
                r0[3] if t < 0.5 else r1[3], dm_)
    table = []
    for mh in grid:
        r = at(mh)
        if r is not None:
            table.append((float(mh), r[0], r[1], r[2], int(r[3].sum())))
    if len(table) < 2:
        raise ValueError("the giant branch does not overlap the isochrones - check the HB level and the selection")
    T = np.array([t[:4] for t in table])
    mode = 'feh' if feh_fixed is not None else ('E' if E_fixed is not None else 'slope')

    def _at_or_nearest(mh_):
        '''v5.28: at(mh_); if the giant branch does not overlap there (None - it used to raise a TypeError
        further down), the nearest grid metallicity that has a result.'''
        r_ = at(mh_)
        if r_ is not None:
            return mh_, r_
        g_ = float(T[np.argmin(np.abs(T[:, 0] - mh_)), 0])
        notes.append(f"no overlap with the isochrone at [M/H] {mh_:+.2f} - nearest grid value {g_:+.1f} used")
        return g_, at(g_)
    if mode == 'feh':
        mh = float(feh_fixed) + ALPHA_MH
        if not (grid[0] - 0.05 <= mh <= grid[-1] + 0.05):
            notes.append(f"[M/H] {mh:+.2f} outside the built-in grid {grid[0]:+.1f} ... {grid[-1]:+.1f} - nearest used")
            mh = float(np.clip(mh, grid[0], grid[-1]))
        r = at(mh)
        if r is None:
            raise ValueError("the giant branch does not overlap the isochrone of this metallicity")
        E = r[0]
        if E_fixed is not None:     # v5.29: both fixed - E(B-V) as given (was silently replaced by the RGB colour)
            mode = 'both'
            notes.append(f"E(B-V) and [Fe/H] both fixed: E(B-V) = {float(E_fixed):.3f} used; the giant-branch "
                         f"colour at this [Fe/H] alone would give {E:.3f} (check)")
            E = float(E_fixed)
    elif mode == 'E':
        E = float(E_fixed)
        # offset(mh) - E = 0: the offset falls with rising [M/H] (redder RGB)
        d = T[:, 1] - E
        o = np.argsort(T[:, 0])
        mh_s, d_s = T[o, 0], d[o]
        k = np.where(np.sign(d_s[:-1]) != np.sign(d_s[1:]))[0]
        if len(k):
            i = k[0]
            mh = float(mh_s[i] + (mh_s[i + 1] - mh_s[i]) * d_s[i] / (d_s[i] - d_s[i + 1]))
        else:
            mh = float(mh_s[np.argmin(np.abs(d_s))])
            notes.append(f"the giant-branch colour lies outside the grid ([M/H] {grid[0]:+.1f} ... {grid[-1]:+.1f}) "
                         f"for E(B-V) = {E:.3f} - nearest value taken; check E(B-V)")
        mh, r = _at_or_nearest(mh)
    else:
        # both free: the slope of the residuals (RGB too steep/shallow) picks [M/H]
        sl = T[:, 2]
        o = np.argsort(T[:, 0])
        mh_s, s_s = T[o, 0], sl[o]
        k = np.where(np.sign(s_s[:-1]) != np.sign(s_s[1:]))[0]
        if len(k):
            i = k[0]
            mh = float(mh_s[i] + (mh_s[i + 1] - mh_s[i]) * s_s[i] / (s_s[i] - s_s[i + 1]))
        else:
            mh = float(mh_s[np.argmin(np.abs(s_s))])
        mh, r = _at_or_nearest(mh)
        E = r[0]
        notes.append("E(B-V) and [Fe/H] both fitted: the slope of the giant branch decides the metallicity, the "
                     "colour then gives E(B-V). The two are nearly degenerate (0.1 in E(B-V) ~ 0.4 dex) - fix one "
                     "of them (literature [Fe/H], or E(B-V) from a dust map) for a reliable result.")
    E_rgb, slope, scat, used, dm_app = r
    feh = mh - ALPHA_MH
    if mode not in ('E', 'both'):
        E = E_rgb
    # v5.23: A_V = 3.1 E(B-V) as in the Harris (1996, AJ 112, 1487; 2010 ed.) catalogue whose
    # M_V(HB) calibration and distances this fit is compared with (was 3.315, the Schlegel et al. 1998
    # Landolt-V value: 0.09 mag difference in (m-M)0 at E(B-V) = 0.4)
    A_V = R_V_HARRIS * E
    dm0 = dm_app - A_V
    # errors: HB level (statistical), M_V(HB) relation (0.1 mag systematic), E(B-V) error from the RGB
    eE = 0.0 if mode in ('E', 'both') else float(1.2533 * max(scat, 0.02) / np.sqrt(max(used.sum(), 1)))
    edm_stat = float(np.hypot(eV_HB, R_V_HARRIS * eE))      # v5.28: the same R_V as A_V above (was 3.315)
    edm_sys = 0.10
    dist = 10 ** (dm0 / 5 + 1)
    edist = dist * np.log(10) / 5 * float(np.hypot(edm_stat, edm_sys))
    # 3. turn-off / age
    age = turnoff_age(V, C, eC, sel, V_HB, feh, mh, load)
    for s_, u_, h_ in zip(stars, used, hb):
        s_['C0'] = s_.get('C', np.nan) - E
        s_['M_abs'] = s_.get('X2', np.nan) - dm0 - A_V
        s_['eM_abs'] = s_.get('eX2', np.nan)
        s_['fit_used'] = bool(u_)
        s_['hb'] = bool(h_)
        s_['spt'] = ''
        s_['ms_res'] = np.nan
    curve = None
    try:
        isos = load(float(grid[np.argmin(np.abs(grid - mh))]))
        cv = cc.isochrone_curve(isos, age['logage'] if age.get('logage') else AGE_DEFAULT, 'B', 'V', 'V')
        if cv is not None:
            curve = {'c0': cv[0], 'M': cv[1], 'label': cv[2], 'logage': cv[4], 'mh': float(grid[np.argmin(np.abs(grid - mh))]),
                     'source': isos['source']}
    except Exception:
        pass
    if abs(slope) > 0.06 and mode != 'slope':
        notes.append(f"the giant branch is {'steeper' if slope < 0 else 'shallower'} than the isochrone "
                     f"(residual trend {slope:+.3f} per mag): the metallicity may be "
                     f"{'lower' if slope < 0 else 'higher'} (with E(B-V) adjusted) - compare with the literature")
    if not hb_auto:
        notes.append(f"HB level set by hand: V = {V_HB:.2f}")
    # [Fe/H] errors from the colour: statistical (E(B-V) error of the RGB offset) and a calibration
    # systematic of +-0.03 mag in B-V; d[M/H]/d(colour) from the grid table
    Tm = np.array([t[0] for t in table]); To = np.array([t[1] for t in table])
    o = np.argsort(Tm)
    k = int(np.clip(np.searchsorted(Tm[o], mh), 1, len(o) - 1))
    dcol = To[o][k] - To[o][k - 1]
    dmh_dc = abs((Tm[o][k] - Tm[o][k - 1]) / dcol) if abs(dcol) > 1e-4 else np.nan
    efeh_sys = float(dmh_dc * 0.03) if mode not in ('feh', 'both') else 0.0
    efeh_stat = float(dmh_dc * (eE if mode == 'slope' else 1.2533 * max(scat, 0.02) / np.sqrt(max(used.sum(), 1)))) \
        if mode not in ('feh', 'both') else 0.0
    out = {'kind': 'gc', 'mag_band': 'V', 'colour': 'B-V', 'mode': mode, 'V_HB': V_HB, 'eV_HB': eV_HB,
            'n_hb': n_hb, 'hb_auto': hb_auto, 'MV_HB': mv_hb(feh), 'mh': mh, 'feh': feh,
            'E_BV': float(E), 'eE_BV': eE, 'E_fixed': mode in ('E', 'both'), 'feh_fixed': mode in ('feh', 'both'), 'A_V': A_V,
            'A_band': A_V, 'E_colour': float(E), 'dm_app': dm_app, 'dm0': dm0, 'edm0_stat': edm_stat,
            'edm0_sys': edm_sys, 'dist_pc': dist, 'edist_pc': edist, 'dist_ly': dist * cc.LY_PER_PC,
            'edist_ly': edist * cc.LY_PER_PC, 'n_rgb': int(used.sum()), 'rgb_slope': slope, 'rgb_scatter': scat,
            'table': table, 'ridge': poly.tolist(), 'curve': curve, 'age': age, 'n_sel': int(sel.sum()),
            'notes': notes, 'efeh_stat': efeh_stat, 'efeh_sys': efeh_sys}
    # HB level from its horizontal part only ((B-V)0 >= 0): the blue tail of very blue HBs drops in V
    # (M 79: 0.2 mag), the literature level refers to the RR Lyrae strip
    if hb_auto and _hb_iter < 2:
        Eh = out['E_BV']
        hz = hb & (C - Eh >= 0.0)
        if hz.sum() >= 8:
            vh = float(np.median(V[hz]))
            if abs(vh - V_HB) > 0.01:
                o2 = fit_globular(stars, mask, band1, band2, mag_band, E_fixed, feh_fixed, v_hb=vh,
                                  mh_grid=mh_grid, isos_loader=isos_loader, _hb_iter=_hb_iter + 1,
                                  _hb_iter_E=Eh)
                o2['notes'].append(f"HB level from its horizontal part ((B-V)0 >= 0, {int(hz.sum())} stars): "
                                   f"V = {vh:.2f} (all HB stars: {V_HB:.2f})")
                return o2
        else:                                   # hz.sum() < 8
            notes.append("few HB stars with (B-V)0 >= 0: the level of a very blue HB lies up to 0.2 mag below "
                         "the RR Lyrae level - distance too long")
    return out


def depth(V, eC, sel, lim=0.1, step=0.25):
    """Magnitude at which the median colour error of the selected stars reaches lim (None if never)."""
    ok = sel & np.isfinite(V) & np.isfinite(eC)
    if ok.sum() < 20:
        return None
    for b in np.arange(np.nanmin(V[ok]), np.nanmax(V[ok]), step):
        k = ok & (V >= b) & (V < b + step)
        if k.sum() >= 5 and np.median(eC[k]) > lim:
            return float(b)
    return float(np.nanmax(V[ok]))


def turnoff_age(V, C, eC, sel, V_HB, feh, mh, load):
    """Age by the vertical method if the turn-off is measured; otherwise the expected turn-off and the
    exposure factor needed."""
    from python import cluster_cmd as cc
    out = {'reached': False}
    grid_mh = [m for m in cc.builtin_metallicities() if m < -0.05]
    mh_g = min(grid_mh, key=lambda m: abs(m - mh)) if grid_mh else None
    try:
        isos = load(mh_g)
    except Exception:
        return out
    # isochrone dV(TO - HB) for each age
    ages, dvs = [], []
    for la in isos['ages']:
        to = cc.isochrone_turnoff(isos, la, 'B', 'V', 'V')
        if to:
            ages.append(la); dvs.append(to['M'] - mv_hb(feh))
    if not ages:
        return out
    ages, dvs = np.array(ages), np.array(dvs)
    k126 = int(np.argmin(np.abs(ages - AGE_DEFAULT)))
    out['V_TO_expected'] = float(V_HB + dvs[k126])
    out['age_expected_gyr'] = float(10 ** ages[k126] / 1e9)
    vlim = depth(V, eC, sel, 0.1)
    out['V_lim'] = vlim
    if vlim is None or vlim < out['V_TO_expected'] + 0.3:
        need = out['V_TO_expected'] + 0.5
        if vlim is not None:
            out['factor'] = float(10 ** (0.8 * (need - vlim)))
        return out
    # ridge of the turn-off region: median colour in 0.1-mag bins from HB+2 to the depth limit
    good = sel & (eC < 0.1)
    vb = np.arange(V_HB + 2.0, vlim, 0.1)
    rc = []
    for b in vb:
        k = good & (V >= b) & (V < b + 0.2)
        rc.append(np.median(C[k]) if k.sum() >= 8 else np.nan)
    rc = np.array(rc)
    if np.isfinite(rc).sum() < 8:
        return out
    from scipy.ndimage import uniform_filter1d
    rs = uniform_filter1d(np.where(np.isfinite(rc), rc, np.nanmax(rc)), 3)
    j = int(np.argmin(rs))
    if j == 0 or j >= len(rs) - 2:
        return out                                          # bluest point at an edge: no turn-off seen
    V_TO = float(vb[j] + 0.1)
    dV = V_TO - V_HB
    o = np.argsort(dvs)
    la = float(np.interp(dV, dvs[o], ages[o]))
    la_lo = float(np.interp(dV - 0.1, dvs[o], ages[o])); la_hi = float(np.interp(dV + 0.1, dvs[o], ages[o]))
    out.update({'reached': True, 'V_TO': V_TO, 'dV': dV, 'logage': la, 'age_gyr': 10 ** la / 1e9,
                'age_lo_gyr': 10 ** min(la_lo, la_hi) / 1e9, 'age_hi_gyr': 10 ** max(la_lo, la_hi) / 1e9,
                'edge': bool(la <= ages.min() + 1e-3 or la >= ages.max() - 1e-3)})
    return out


def gc_lines(fit, cluster=''):
    """Text summary of the globular-cluster fit."""
    g = fit
    L = [f"Globular-cluster fit{(' - ' + cluster) if cluster else ''}: horizontal branch (HB) + red-giant branch "
         f"(RGB) of {g['n_sel']} selected stars; {g['n_hb']} HB stars, {g['n_rgb']} giants used."]
    L.append(f"HB level V(HB) = {g['V_HB']:.2f} +- {g['eV_HB']:.2f}" + (" (automatic)" if g['hb_auto'] else " (by hand)")
             + f"; M_V(HB) = 0.16 [Fe/H] + 0.84 = {g['MV_HB']:+.2f} (Harris 2010)")
    how = {'E': "from the giant-branch colour with E(B-V) fixed",
           'feh': "fixed", 'both': "fixed (E(B-V) fixed too)", 'slope': "from the slope of the giant branch (E(B-V) free)"}[g['mode']]
    ef = (f" +- {g['efeh_stat']:.2f} (stat.) +- {g['efeh_sys']:.2f} (B-V calibration +-0.03)"
          if g.get('efeh_sys') else "")
    L.append(f"Metallicity [Fe/H] = {g['feh']:+.2f}{ef} ({how}); isochrones [M/H] = {g['mh']:+.2f} (scaled-solar, "
             f"[M/H] = [Fe/H] + {ALPHA_MH})")
    L.append(f"Reddening E(B-V) = {g['E_BV']:.3f}" + (" (fixed)" if g['E_fixed'] else f" +- {g['eE_BV']:.3f} (giant-branch colour)")
             + f",  A_V = 3.1 E(B-V) = {g['A_V']:.2f} mag (as in Harris 2010)")
    L.append(f"Distance modulus: apparent (m-M)_V = {g['dm_app']:.2f}, true (m-M)0 = {g['dm0']:.2f} +- "
             f"{g['edm0_stat']:.2f} (stat.) +- {g['edm0_sys']:.2f} (HB calibration)")
    L.append(f"DISTANCE = {g['dist_pc'] / 1000:,.1f} +- {g['edist_pc'] / 1000:,.1f} kpc  =  {g['dist_ly']:,.0f} "
             f"light years")
    a = g.get('age') or {}
    if a.get('reached'):
        L.append(f"AGE (turn-off V = {a['V_TO']:.2f}, dV(TO-HB) = {a['dV']:.2f}, vertical method, PARSEC): "
                 f"{a['age_gyr']:.1f} Gyr ({a['age_lo_gyr']:.1f} - {a['age_hi_gyr']:.1f} Gyr for dV +- 0.1)"
                 + (" - at the edge of the isochrone grid" if a.get('edge') else ""))
    elif a.get('V_TO_expected'):
        L.append(f"Age: not measurable - the main-sequence turn-off is expected at V ~ {a['V_TO_expected']:.1f} "
                 f"({a['age_expected_gyr']:.1f} Gyr isochrone), the colours reach sigma 0.1 only to V ~ "
                 f"{a['V_lim']:.1f}" + (f"; about {a['factor']:.0f} x the exposure time would be needed "
                                       f"(background-limited)" if a.get('factor') else "") + ".")
    L.append(f"Giant branch about the isochrone: scatter {g['rgb_scatter']:.3f} mag, trend {g['rgb_slope']:+.3f} per mag.")
    L.append("Systematics: M_V(HB) calibration +-0.1 mag (5 % in distance); a blue HB lies slightly fainter than "
             "the RR Lyrae level; field stars and AGB stars near the RGB; E(B-V) and [Fe/H] are coupled "
             "(0.1 mag ~ 0.4 dex).")
    if g.get('curve'):
        L.append(f"Isochrone shown: {g['curve']['source']}, {10 ** g['curve']['logage'] / 1e9:.1f} Gyr.")
    for n in g['notes']:
        L.append("Note: " + n)
    return L


def plot_gc(ax, stars, mask, fit):          # v5.29: unused meta parameter removed
    """Lower panel: annotated CMD - HB stars, giants used, isochrone, HB level, (expected) turn-off,
    depth limit, absolute-magnitude scale."""
    mask = np.asarray(mask, bool)
    C = np.array([s.get('C', np.nan) for s in stars]); V = np.array([s.get('X2', np.nan) for s in stars])
    used = np.array([bool(s.get('fit_used')) for s in stars]) & mask
    hb = np.array([bool(s.get('hb')) for s in stars]) & mask
    other = mask & ~used & ~hb
    ax.scatter(C[other], V[other], s=8, c='#9aa5b1', lw=0, label=f"selected ({int(other.sum())})", zorder=2)
    ax.scatter(C[used], V[used], s=14, c='#d1495b', lw=0, label=f"giants used ({int(used.sum())})", zorder=3)
    ax.scatter(C[hb], V[hb], s=16, c='#2f6db3', lw=0, label=f"horizontal branch ({int(hb.sum())})", zorder=3)
    E, dm = fit['E_BV'], fit['dm_app']
    cv = fit.get('curve')
    if cv is not None:
        lab = cv['label']
        for code, ls in ((np.isin(lab, [1, 2, 3]), '-'), (np.isin(lab, [4, 5, 6, 7]), ':')):
            if code.any():
                ax.plot(cv['c0'][code] + E, cv['M'][code] + dm, ls=ls, color='#24a35a', lw=1.4, zorder=4,
                        label=(f"isochrone [M/H] {cv['mh']:+.1f}, {10 ** cv['logage'] / 1e9:.1f} Gyr" if ls == '-' else None))
    ax.axhline(fit['V_HB'], color='#2f6db3', ls='--', lw=1.0, zorder=1)
    ax.annotate(f"HB  V = {fit['V_HB']:.2f}", (0.99, fit['V_HB']), xycoords=('axes fraction', 'data'),
                ha='right', va='bottom', fontsize=8, color='#2f6db3')
    a = fit.get('age') or {}
    if a.get('reached'):
        ax.axhline(a['V_TO'], color='#24a35a', ls='--', lw=1.0)
        ax.annotate(f"turn-off V = {a['V_TO']:.2f}: {a['age_gyr']:.1f} Gyr", (0.99, a['V_TO']),
                    xycoords=('axes fraction', 'data'), ha='right', va='bottom', fontsize=8, color='#24a35a')
    elif a.get('V_TO_expected'):
        ax.axhline(a['V_TO_expected'], color='#24a35a', ls=':', lw=1.0)
        ax.annotate(f"turn-off expected V ~ {a['V_TO_expected']:.1f} (not reached)", (0.99, a['V_TO_expected']),
                    xycoords=('axes fraction', 'data'), ha='right', va='bottom', fontsize=8, color='#24a35a')
    if a.get('V_lim'):
        ax.axhline(a['V_lim'], color='#888', ls='-.', lw=0.8)
        ax.annotate(f"sigma(B-V) = 0.1 at V = {a['V_lim']:.1f}", (0.01, a['V_lim']), xycoords=('axes fraction', 'data'),
                    ha='left', va='bottom', fontsize=8, color='#666')
    ax.invert_yaxis()
    ok = mask & np.isfinite(C) & np.isfinite(V)
    if ok.any():
        y_lo = np.nanmin(V[ok]) - 0.5
        y_hi = max(np.nanmax(V[ok]), a.get('V_TO_expected', 0) or 0) + 0.4
        ax.set_ylim(y_hi, y_lo)
        ax.set_xlim(max(-0.5, np.nanpercentile(C[ok], 0.5) - 0.15), min(2.5, np.nanpercentile(C[ok], 99.5) + 0.15))
    ax.set_xlabel("B - V")
    ax.set_ylabel("V")
    ax.grid(alpha=0.25)
    ax.legend(loc='lower left', fontsize=8, framealpha=0.9)
    sy = ax.secondary_yaxis('right', functions=(lambda m: m - dm, lambda x: x + dm))
    sy.set_ylabel(f"M_V (absolute, A_V = {fit['A_V']:.2f})")
    sx = ax.secondary_xaxis('top', functions=(lambda c: c - E, lambda c: c + E))
    sx.set_xlabel(f"(B-V)0  (E(B-V) = {E:.3f})", fontsize=9)
    ax.set_title(f"Globular-cluster fit: distance {fit['dist_pc'] / 1000:.1f} kpc ({fit['dist_ly']:,.0f} ly), "
                 f"[Fe/H] {fit['feh']:+.2f}, E(B-V) {E:.3f}", fontsize=10, pad=28)
