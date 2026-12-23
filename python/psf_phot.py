"""
PSF photometry for crowded fields (v5.13) - globular clusters, dense open clusters.

    psf_photometry(data, xs, ys, peaks, fwhm, ...) -> dict of arrays

1. Background: a smooth 2D map (photutils Background2D) with the detected stars masked, instead of an
   annulus around each star - in a cluster core the 'sky' is unresolved starlight that changes over a
   few pixels, an annulus median overestimates it.
2. ePSF: an empirical, oversampled PSF built from isolated, bright, unsaturated stars of the frame
   (EPSFBuilder; the effective-PSF method of Anderson & King 2000, PASP 112, 1360).
3. Fitting (DAOPHOT/ALLSTAR-like, fast also in globular-cluster cores): every star is fitted in a small
   box with the current models of all other stars subtracted, several passes; stars found in the
   residual image are added. (photutils' grouped PSFPhotometry merges a cluster core into one giant group
   and needs hours.)
Positions are 0-based pixels of `data`. Saturated pixels are masked (fit on the wings).
References: DAOPHOT / ALLSTAR - Stetson, P. B. 1987, PASP 99, 191 (v5.29); ePSF - Anderson & King 2000.
"""
import time
import warnings

import numpy as np


def _odd(n, lo=5):
    n = int(max(lo, round(n)))
    return n if n % 2 else n + 1


def background_map(data, xs, ys, fwhm, box=None, mask_radius=None):
    """Background and its rms as 2D maps; detected stars masked with circles of mask_radius px."""
    from photutils.background import Background2D, MedianBackground
    ny, nx = data.shape
    box = int(box or max(16, round(10 * fwhm)))
    box = min(box, max(8, min(nx, ny) // 4))
    rm = mask_radius or max(3.0, 2.5 * fwhm)
    mask = np.zeros(data.shape, bool)
    yy, xx = np.ogrid[-int(np.ceil(rm)):int(np.ceil(rm)) + 1, -int(np.ceil(rm)):int(np.ceil(rm)) + 1]
    disk = xx ** 2 + yy ** 2 <= rm ** 2
    h = disk.shape[0] // 2
    for x, y in zip(np.round(xs).astype(int), np.round(ys).astype(int)):
        x0, x1, y0, y1 = x - h, x + h + 1, y - h, y + h + 1
        if x1 <= 0 or y1 <= 0 or x0 >= nx or y0 >= ny:
            continue
        sx0, sy0 = max(0, -x0), max(0, -y0)
        sx1, sy1 = disk.shape[1] - max(0, x1 - nx), disk.shape[0] - max(0, y1 - ny)
        mask[max(0, y0):min(ny, y1), max(0, x0):min(nx, x1)] |= disk[sy0:sy1, sx0:sx1]
    # dense fields: allow more masked pixels per box, then a larger box; last resort a flat background
    for b, excl in ((box, 50.0), (box, 80.0), (2 * box, 90.0)):
        b = min(b, max(8, min(nx, ny) // 2))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                bkg = Background2D(data, b, mask=mask, filter_size=(3, 3), bkg_estimator=MedianBackground(),
                                   exclude_percentile=excl)
            return bkg.background, bkg.background_rms, float(mask.mean())
        except ValueError:
            continue
    from astropy.stats import sigma_clipped_stats
    _, med, std = sigma_clipped_stats(data[~mask] if (~mask).sum() > 100 else data)
    return np.full(data.shape, med), np.full(data.shape, std), float(mask.mean())


def refine_background(starless, bkg, rms, fwhm, nsig_lo=3.0, nsig_hi=6.0, box_fwhm=2.5, coarse_fwhm=8.0,
                      estimator='sextractor'):
    """v5.19: background correction from the residual image (all fitted stars subtracted). In a
    globular-cluster core the unresolved starlight rises over a few arcsec; the coarse map (10 FWHM boxes,
    stars masked) cannot follow it and the stars come out too bright (M 2: 0.5 mag at 1-1.5').
    The correction itself comes from a fine mesh (box_fwhm x FWHM boxes, SExtractor mode estimator - least
    biased by the faint unresolved stars). It is applied only where a coarse mesh (coarse_fwhm x FWHM) shows
    a significant excess (fully above nsig_hi x its noise, not below nsig_lo): single faint stars that the
    fit did not take up are not absorbed into the background, and sparse fields stay unchanged.
    Returns (new background, correction)."""
    from photutils.background import Background2D, MedianBackground, MeanBackground, SExtractorBackground
    ny, nx = starless.shape
    est = {'median': MedianBackground, 'mean': MeanBackground, 'sextractor': SExtractorBackground}[estimator]
    box = int(max(6, round(box_fwhm * fwhm)))
    boxc = int(max(2 * box, round(coarse_fwhm * fwhm)))
    if min(nx, ny) < 3 * boxc:
        return bkg, np.zeros_like(bkg)
    d = np.nan_to_num(starless - bkg, nan=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        coarse = Background2D(d, boxc, filter_size=(3, 3), bkg_estimator=est()).background
    sig = 1.2533 * np.maximum(rms, 1e-6) / boxc           # noise of one coarse box
    w = np.clip((np.abs(coarse) / sig - nsig_lo) / (nsig_hi - nsig_lo), 0.0, 1.0)
    corr = np.zeros_like(bkg)
    yy, xx = np.nonzero(w)
    if not len(yy):
        return bkg, corr
    # fine mesh only around the significant area (speed)
    m_ = 3 * boxc
    y0, y1 = max(0, yy.min() - m_), min(ny, yy.max() + m_ + 1)
    x0, x1 = max(0, xx.min() - m_), min(nx, xx.max() + m_ + 1)
    if min(y1 - y0, x1 - x0) < 4 * box:
        return bkg, corr
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        fine = Background2D(d[y0:y1, x0:x1], box, filter_size=(3, 3), bkg_estimator=est()).background
    corr[y0:y1, x0:x1] = w[y0:y1, x0:x1] * fine
    return bkg + corr, corr


def select_psf_stars(xs, ys, peaks, bkg_at, fwhm, saturation, shape, n_max=60, rms_at=None, snr_min=30.0):
    """Indices of isolated, bright, unsaturated stars away from the edges for the ePSF."""
    from scipy.spatial import cKDTree
    ny, nx = shape
    amp = peaks - bkg_at
    tree = cKDTree(np.column_stack((xs, ys)))
    half = 4 * fwhm
    cand = []
    for k in np.argsort(-amp):
        if peaks[k] >= 0.7 * saturation or amp[k] <= 0:
            continue
        if rms_at is not None and amp[k] < snr_min * rms_at[k]:     # faint stars make a noisy PSF
            break
        if not (half + 2 < xs[k] < nx - half - 3 and half + 2 < ys[k] < ny - half - 3):
            continue
        near = tree.query_ball_point((xs[k], ys[k]), 5 * fwhm)
        if any(j != k and amp[j] > 0.01 * amp[k] for j in near):
            continue
        cand.append(k)
        if len(cand) >= n_max:
            break
    return np.array(cand, dtype=int)


def build_epsf(data_sub, xs, ys, fwhm, oversampling=None):         # v5.29: unused log parameter removed
    """Empirical PSF from the stars at (xs, ys) in the background-subtracted image."""
    from astropy.nddata import NDData
    from astropy.table import Table
    from photutils.psf import EPSFBuilder, extract_stars
    size = _odd(8 * fwhm + 1, 11)
    stars = extract_stars(NDData(data=data_sub), Table({'x': xs, 'y': ys}), size=size)
    n = len(stars)
    if n < 5:
        raise ValueError(f"only {n} isolated bright stars for the PSF")
    ov = oversampling or (4 if n >= 40 else 2 if n >= 12 else 1)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        res = EPSFBuilder(oversampling=ov, maxiters=8, progress_bar=False)(stars)
    epsf = res[0] if isinstance(res, tuple) else getattr(res, 'epsf', res)
    return epsf, n, ov, size


class _Stamp:
    """Fast evaluation of the ePSF on pixel boxes (bicubic spline of the oversampled ePSF)."""

    def __init__(self, epsf):
        from scipy.interpolate import RectBivariateSpline
        a = np.asarray(epsf.data, dtype=float)
        ov = getattr(epsf, 'oversampling', 1)
        ov = float(np.atleast_1d(ov)[0])
        ny, nx = a.shape
        # ePSF array: pixel (i, j) at offset ((j - (nx-1)/2)/ov, (i - (ny-1)/2)/ov) from the star centre
        self.ox = (np.arange(nx) - (nx - 1) / 2.0) / ov
        self.oy = (np.arange(ny) - (ny - 1) / 2.0) / ov
        self.norm = float(a.sum() / ov ** 2)          # flux of the ePSF in data pixels
        self.spl = RectBivariateSpline(self.oy, self.ox, a / self.norm, kx=3, ky=3)
        self.half = min(self.ox[-1], self.oy[-1])

    def __call__(self, x0, y0, xg, yg):
        """PSF (unit flux) at the 1D pixel grids xg, yg (outer product) for a star at (x0, y0)."""
        dx, dy = xg - x0, yg - y0
        v = self.spl(dy, dx)
        v[np.abs(dy) > self.half, :] = 0.0
        v[:, np.abs(dx) > self.half] = 0.0
        return v


def _fit_star(st, D, W, xg, yg, x0, y0, flux, fixed=False, iters=4):
    """Least-squares fit of flux (and position) of one star in the box D with weights W."""
    for _ in range(1 if fixed else iters):
        P = st(x0, y0, xg, yg)
        den = np.sum(W * P * P)
        if den <= 0:
            return x0, y0, np.nan, np.nan, np.nan
        flux = np.sum(W * P * D) / den
        if fixed or flux <= 0:
            break
        h = 0.05
        Px = (st(x0 + h, y0, xg, yg) - st(x0 - h, y0, xg, yg)) / (2 * h) * flux
        Py = (st(x0, y0 + h, xg, yg) - st(x0, y0 - h, xg, yg)) / (2 * h) * flux
        R = D - flux * P
        A = np.array([[np.sum(W * Px * Px), np.sum(W * Px * Py)], [np.sum(W * Px * Py), np.sum(W * Py * Py)]])
        bvec = np.array([np.sum(W * Px * R), np.sum(W * Py * R)])
        try:
            dx, dy = np.linalg.solve(A, bvec)
        except np.linalg.LinAlgError:
            break
        dx, dy = float(np.clip(dx, -0.5, 0.5)), float(np.clip(dy, -0.5, 0.5))
        x0, y0 = x0 + dx, y0 + dy
        if abs(dx) < 0.01 and abs(dy) < 0.01:
            break
    P = st(x0, y0, xg, yg)
    den = np.sum(W * P * P)
    flux = np.sum(W * P * D) / den if den > 0 else np.nan
    ferr = 1.0 / np.sqrt(den) if den > 0 else np.nan
    q = float(np.sum(np.abs(D - flux * P) * (P > 0.002)) / abs(flux)) if flux and np.isfinite(flux) else np.nan
    return x0, y0, flux, ferr, q


def psf_photometry(data, xs, ys, peaks, fwhm, gain=1.0, saturation=np.inf, detect_sigma=5.0,
                   iterate=True, passes=3, epsf=None, phot_radius=None, refine_bkg=True, forced=False, fixed=None, fixed_flux=None, log=print):
    """PSF photometry of the stars at (xs, ys) (0-based) in `data` (DAOPHOT/ALLSTAR-like):
    each star is fitted (flux, x, y) in a small box after the current models of all other stars are
    subtracted; `passes` passes over all stars (brightest first). With `iterate`, stars detected in the
    residual image (not within 1 FWHM of a fitted star) are added and fitted in further passes.
    phot_radius > 0: also flux_ap / flux_ap_err = flux in a circular aperture of that radius on the image
    with all other stars subtracted (no aperture correction applied); contam = light of the subtracted
    neighbours in that aperture / the star's own (model) light in it.
    Returns dict: x, y, flux, flux_err, flux_ap, flux_ap_err, qfit, new, sat_pix, plus info, epsf, residual,
    background.
    refine_bkg (v5.19): after the first passes the background is corrected from the residual image on a fine
    mesh where that is significant (cluster cores, see refine_background), then all stars are fitted again.
    forced (v5.19): the input positions come from a stack (cosmics rejected there): stars found in the
    residual image of this frame are added only in the crowded centre (where the background was corrected).
    fixed (v5.21): optional boolean array (one per input star) - these stars keep their input position, only
    their flux is fitted (catalogue neighbours, a faint target at its predicted position).
    fixed_flux (v5.21): optional array, finite values = flux kept fixed (not fitted; e.g. a close, faint catalogue
    neighbour whose flux is known from its magnitude - a free fit would trade light with the star)."""
    t0 = time.time()
    data = np.asarray(data, dtype=float)
    ny, nx = data.shape
    xs, ys, peaks = (np.asarray(v, dtype=float).copy() for v in (xs, ys, peaks))
    bkg, rms, fmask = background_map(data, xs, ys, fwhm)
    sub = data - bkg
    bkg_at = bkg[np.clip(np.round(ys).astype(int), 0, ny - 1), np.clip(np.round(xs).astype(int), 0, nx - 1)]
    n_psf, ov = 0, None
    sel = np.array([], dtype=int)
    if epsf is None:
        rms_at = rms[np.clip(np.round(ys).astype(int), 0, ny - 1), np.clip(np.round(xs).astype(int), 0, nx - 1)]
        sel = select_psf_stars(xs, ys, peaks, bkg_at, fwhm, saturation, data.shape, rms_at=rms_at)
        epsf, n_psf, ov, _ = build_epsf(sub, xs[sel], ys[sel], fwhm)
    st = _Stamp(epsf)
    var = rms ** 2 + np.clip(sub, 0, None) / max(gain, 1e-6)
    good = np.isfinite(data) & (data < saturation)
    wmap = np.where(good, 1.0 / np.maximum(var, 1e-12), 0.0)
    hf = int(np.ceil(1.5 * fwhm))                      # fit box half size
    hm = int(np.ceil(min(st.half, 4 * fwhm)))          # model stamp half size
    model = np.zeros_like(sub)

    def box(x, y, h):
        xi, yi = int(round(x)), int(round(y))
        x0_, x1_, y0_, y1_ = max(0, xi - h), min(nx, xi + h + 1), max(0, yi - h), min(ny, yi + h + 1)
        return x0_, x1_, y0_, y1_

    def add(k, sign):
        # v5.19: the model holds exactly what was added (flux FM, position XM/YM): a star whose fit gave
        # flux <= 0 is not in the model and must not be "removed" again (that added a bright negative-flux
        # star with the opposite sign - neighbours then ran away to huge fluxes after a few passes)
        if sign > 0:
            if not np.isfinite(F[k]) or F[k] <= 0:
                return
            FM[k], XM[k], YM[k] = F[k], X[k], Y[k]
        else:
            if FM[k] == 0:
                return
        x0_, x1_, y0_, y1_ = box(XM[k], YM[k], hm)
        model[y0_:y1_, x0_:x1_] += sign * FM[k] * st(XM[k], YM[k], np.arange(x0_, x1_), np.arange(y0_, y1_))
        if sign < 0:
            FM[k] = 0.0

    # initial fluxes: peak above background x PSF norm (2D Gaussian approximation)
    X, Y = xs.copy(), ys.copy()
    F = np.clip(peaks - bkg_at, 1.0, None) * 2 * np.pi * (fwhm / 2.355) ** 2
    FM = np.zeros(len(X)); XM, YM = X.copy(), Y.copy()
    E = np.full(len(X), np.nan); Q = np.full(len(X), np.nan); NEW = np.zeros(len(X), bool)
    SATP = np.zeros(len(X), bool)
    FIX = np.zeros(len(X), bool) if fixed is None else np.asarray(fixed, dtype=bool).copy()
    FF = np.full(len(X), np.nan) if fixed_flux is None else np.asarray(fixed_flux, dtype=float).copy()
    F = np.where(np.isfinite(FF), FF, F)
    for k in range(len(X)):
        add(k, +1)

    def run_passes(idx, npass):
        for p in range(npass):
            for k in idx[np.argsort(-F[idx])]:
                if np.isfinite(FF[k]):
                    continue                             # known flux: stays in the model as it is
                x0_, x1_, y0_, y1_ = box(X[k], Y[k], hf)
                if x1_ - x0_ < 3 or y1_ - y0_ < 3:
                    F[k] = np.nan
                    continue
                add(k, -1)                               # neighbours stay in the model
                D = sub[y0_:y1_, x0_:x1_] - model[y0_:y1_, x0_:x1_]
                W = wmap[y0_:y1_, x0_:x1_]
                xg, yg = np.arange(x0_, x1_), np.arange(y0_, y1_)
                core = (xg[None, :] - X[k]) ** 2 + (yg[:, None] - Y[k]) ** 2 <= fwhm ** 2
                SATP[k] = bool((~good[y0_:y1_, x0_:x1_] & core).any())   # saturated / bad pixel in the core
                if core.sum() and (W[core] == 0).all():
                    F[k] = np.nan                                         # nothing left to fit
                    continue
                xn, yn, fl, fe, q = _fit_star(st, D, W, xg, yg, X[k], Y[k], F[k] if np.isfinite(F[k]) else 1.0,
                                              fixed=(p == 0 and npass > 1) or bool(FIX[k]))
                if np.hypot(xn - xs_init[k], yn - ys_init[k]) > fwhm:   # ran away: keep start position
                    xn, yn, fl, fe, q = _fit_star(st, D, W, xg, yg, xs_init[k], ys_init[k], F[k], fixed=True)
                X[k], Y[k], F[k], E[k], Q[k] = xn, yn, fl, fe, q
                if np.isfinite(fl) and fl > 0:
                    add(k, +1)

    xs_init, ys_init = X.copy(), Y.copy()
    run_passes(np.arange(len(X)), passes)
    bkg0 = bkg.copy()

    def refine(n_iter):
        # background from the residual image, refit, repeat (the first fits absorb part of the unresolved
        # light, so the correction converges over a few iterations)
        nonlocal bkg, sub, var, wmap
        for _ in range(n_iter):
            bkg, corr = refine_background(data - model, bkg, rms, fwhm)
            if not np.any(corr):
                break
            sub = data - bkg
            var = rms ** 2 + np.clip(sub, 0, None) / max(gain, 1e-6)
            wmap = np.where(good, 1.0 / np.maximum(var, 1e-12), 0.0)
            # refit only the stars in (or within a model stamp of) the corrected area and their neighbours
            from scipy.ndimage import maximum_filter
            area = maximum_filter((corr != 0).astype(np.uint8), size=4 * hm + 1) > 0
            xi_ = np.clip(np.round(np.nan_to_num(X)).astype(int), 0, nx - 1)
            yi_ = np.clip(np.round(np.nan_to_num(Y)).astype(int), 0, ny - 1)
            idx = np.where(area[yi_, xi_])[0]
            if len(idx):
                run_passes(idx, 2)
    if refine_bkg:
        refine(2)
    # how good is the PSF? largest residual within 1.5 FWHM of the bright isolated PSF stars, relative to
    # their peak -> thresholds for stars found in the residual image next to a brighter star
    peak1 = float(st(0.0, 0.0, np.array([0.0]), np.array([0.0]))[0, 0])
    fr_ = []
    r15 = int(np.ceil(1.5 * fwhm))
    for k in sel:
        if not (np.isfinite(F[k]) and F[k] > 0):
            continue
        xi, yi = int(round(X[k])), int(round(Y[k]))
        if r15 <= xi < nx - r15 and r15 <= yi < ny - r15:
            amp = F[k] * peak1
            fr_.append(np.max(np.abs((sub - model)[yi - r15:yi + r15 + 1, xi - r15:xi + r15 + 1])) / amp)
    psf_resid = float(np.median(fr_)) if len(fr_) >= 3 else 0.05
    thr_far, thr_near = max(0.02, 1.5 * psf_resid), max(0.05, 3.0 * psf_resid)
    n_new = 0
    if iterate:
        from python.cluster_cmd import find_stars
        from scipy.spatial import cKDTree
        thr = detect_sigma * float(np.nanmedian(rms))
        resid = np.where(good, sub - model, 0.0)
        src = find_stars(resid, fwhm, thr)
        if src is not None and len(src):
            nxs, nys = np.asarray(src['x_centroid'], float), np.asarray(src['y_centroid'], float)
            npk = np.asarray(src['peak'], float)
            okp = np.isfinite(X) & np.isfinite(Y)
            dist = cKDTree(np.column_stack((X[okp], Y[okp]))).query(np.column_stack((nxs, nys)))[0]
            keep = dist > 1.0 * fwhm
            if forced:
                # positions from a stack (cosmics already rejected there): new stars from a single frame only
                # in the crowded centre (where the background was corrected), elsewhere they are mostly
                # cosmics or noise that split the flux of a forced star
                xi_ = np.clip(np.round(nxs).astype(int), 0, nx - 1); yi_ = np.clip(np.round(nys).astype(int), 0, ny - 1)
                keep &= (bkg - bkg0)[yi_, xi_] != 0
            # residuals of an imperfect PSF scale with the star: a new detection must be brighter than
            # thr_far x the peak of every fitted neighbour within 3 FWHM and thr_near x within 1.5 FWHM
            # (both from the measured PSF residuals of this frame), else it is a residual of the brighter
            # star, not a star (avoids splitting bright stars)
            amp_fit = F[okp] * peak1
            tree_f = cKDTree(np.column_stack((X[okp], Y[okp])))
            for q in np.where(keep)[0]:
                nb = tree_f.query_ball_point((nxs[q], nys[q]), 3.0 * fwhm)
                if nb and npk[q] < thr_far * np.nanmax(amp_fit[nb]):
                    keep[q] = False
                nb = tree_f.query_ball_point((nxs[q], nys[q]), 1.5 * fwhm)   # very close: >= 20 %
                if nb and npk[q] < thr_near * np.nanmax(amp_fit[nb]):
                    keep[q] = False
            nxs, nys, npk = nxs[keep], nys[keep], npk[keep]
            n_new = len(nxs)
            if n_new:
                k0 = len(X)
                X = np.concatenate((X, nxs)); Y = np.concatenate((Y, nys))
                F = np.concatenate((F, npk * 2 * np.pi * (fwhm / 2.355) ** 2))
                E = np.concatenate((E, np.full(n_new, np.nan))); Q = np.concatenate((Q, np.full(n_new, np.nan)))
                NEW = np.concatenate((NEW, np.ones(n_new, bool))); SATP = np.concatenate((SATP, np.zeros(n_new, bool)))
                FIX = np.concatenate((FIX, np.zeros(n_new, bool))); FF = np.concatenate((FF, np.full(n_new, np.nan)))
                FM = np.concatenate((FM, np.zeros(n_new))); XM = np.concatenate((XM, nxs)); YM = np.concatenate((YM, nys))
                xs_init, ys_init = X.copy(), Y.copy()
                for k in range(k0, len(X)):
                    add(k, +1)
                run_passes(np.arange(len(X)), 2)
    if refine_bkg:
        refine(2)
    corr_all = bkg - bkg0
    corr_max = float(np.max(np.abs(corr_all))) if corr_all.size else 0.0
    corr_frac = float(np.mean(corr_all != 0)) if corr_all.size else 0.0
    resid = sub - model
    # v5.13: flux in a small aperture on the image with all OTHER stars subtracted (DAOPHOT-like
    # neighbour subtraction) - crowding handled by the PSF model, the flux itself insensitive to small PSF
    # errors (undersampled frames, PSF varying over the field)
    FA = np.full(len(X), np.nan); EA = np.full(len(X), np.nan); CT = np.full(len(X), np.nan)
    if phot_radius and phot_radius > 0:
        from photutils.aperture import CircularAperture
        for k in range(len(X)):
            if not (np.isfinite(X[k]) and np.isfinite(Y[k])):
                continue
            m = CircularAperture((X[k], Y[k]), phot_radius).to_mask(method='exact')
            sl = m.get_overlap_slices(sub.shape)
            if sl is None or sl[0] is None:
                continue
            big, small = sl
            w = m.data[small]
            if w.sum() < 0.9 * np.pi * phot_radius ** 2:              # at the edge
                continue
            yg = np.arange(big[0].start, big[0].stop); xg = np.arange(big[1].start, big[1].stop)
            own = F[k] * st(X[k], Y[k], xg, yg) if np.isfinite(F[k]) and F[k] > 0 else 0.0
            D = resid[big] + own
            if (~good[big] & (w > 0)).any():
                continue                                                # saturated/bad pixel in the aperture
            FA[k] = float(np.sum(w * D))
            own_in = float(np.sum(w * own)) if np.ndim(own) else 0.0
            CT[k] = float(np.sum(w * (model[big] - own))) / own_in if own_in > 0 else np.inf   # neighbour light
            EA[k] = float(np.sqrt(np.sum(w ** 2 * var[big])))
    info = {'n_psf_stars': n_psf, 'oversampling': ov, 'fit_box': 2 * hf + 1, 'mask_frac': fmask,
            'time_s': time.time() - t0, 'n_in': len(xs), 'n_out': len(X), 'n_new': n_new,
            'psf_resid': psf_resid, 'bkg_corr_max': corr_max, 'bkg_corr_frac': corr_frac}
    return {'x': X, 'y': Y, 'flux': F, 'flux_err': E, 'flux_ap': FA, 'flux_ap_err': EA, 'contam': CT, 'qfit': Q, 'new': NEW, 'sat_pix': SATP, 'info': info,
            'epsf': epsf, 'residual': resid, 'background': bkg}
