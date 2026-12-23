"""
Slitless grating spectra in crowded fields (v5.17).

In a dense field (e.g. the MWT frame of M 38, 2026-12-13) the first orders of neighbouring stars run 10-30 px
apart and zero orders of other stars lie on the spectrum. A fixed gate and a sky band beside it then collect
neighbour light. With a plate-solved frame and the reference catalogue the whole field is modelled instead:

  1. Zero orders of all catalogue stars from the WCS (+ a plane correction from centroids of bright stars).
  2. Geometry: the trace t(s) (quadratic, relative to a straight line at the field tilt through the zero order)
     and its width, fitted on bright isolated stars as planes in the field position (x, y).
  3. Profiles: the measured transverse profile of bright isolated stars (narrow core, broad asymmetric wings -
     not a Gaussian) per 50 px along the spectrum, interpolated from the nearest stars; plus the mean response
     (first-order signal per unit 10^(-0.4 (m-10))) per position along the spectrum.
  4. Extraction, row by row along the dispersion: linear least squares of the target profile (free), the first
     orders of all other stars crossing the window (amplitude with a prior from their catalogue magnitude,
     +-50 %), their m=-1 / m=+2 orders (weak priors) and a background (constant + slope). Pixels near other
     zero orders are masked. Rows where another first order lies within 4 px of the target are flagged.

Test on 194 stars of the M 38 frame (G < 13.5): scatter of the spectrum flux against Gaia G 0.126 -> 0.075 mag,
of a spectrum colour against BP-RP 0.26 -> 0.17 mag; for stars with > 30 % neighbour light 0.88 -> 0.10 and
1.60 -> 0.27 mag (Calibra_dev/Spectra_M38_crowded_2026-12-13.html).

Coordinates: 0-based pixels; angle convention as in python/spectra.py (from +y towards +x). For frames whose
main first order is m=-1, the model works with the angle + 180 deg, i.e. always along the main order.
"""
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import curve_fit

from python import spectra as sp

TP = np.arange(-30, 31).astype(float)        # profile grid (px, relative to the trace)
S_LO, S_HI = 330, 1050                       # extracted range (nm of the first order)


def _strip(d, x0, y0, a_deg, s, t):
    a = np.radians(a_deg); ux, uy = np.sin(a), np.cos(a)
    S, T = np.meshgrid(np.asarray(s, float), np.asarray(t, float))
    return map_coordinates(d, [y0 + S * uy - T * ux, x0 + S * ux + T * uy], order=1, mode='constant', cval=np.nan)


def _gauss(t, A, mu, sg, b, c):
    return A * np.exp(-(t - mu) ** 2 / (2 * sg ** 2)) + b + c * t


def star_mag(s):
    """Brightness used for the priors: Gaia G if the catalogue has it (ATLAS RefCat2 'raw_G'), else V, R, B."""
    for key in ('raw_G', 'G_mag', 'V_mag', 'R_mag', 'B_mag'):
        v = s.get(key)
        try:
            v = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(v):
            return v
    return np.nan


class FieldModel:
    """Model of all first orders of a grating frame (see the module docstring). Build once per frame:
        fm = FieldModel(data, wcs, stars, k, tilt).build(progress)
    then fm.star_at(x, y) and fm.analyse_star(i)."""

    def __init__(self, data, wcs, stars, px_per_nm, tilt, side=None, mag_limit=17.5, saturation=None):
        self.data = np.asarray(data, dtype=np.float32)
        self.wcs, self.k, self.tilt = wcs, float(px_per_nm), float(tilt)
        self.side_hint, self.mag_limit, self.saturation = side, mag_limit, saturation
        self.stars_in = stars or []
        self.ok = False
        self.note = ''
        self._pcache = {}

    # ------------------------------------------------------------------ build
    def build(self, progress=None):
        say = progress or (lambda m: None)
        d = self.data
        ny, nx = d.shape
        k = self.k
        st = [s for s in self.stars_in if s.get('ra_deg') is not None and np.isfinite(star_mag(s))
              and star_mag(s) <= self.mag_limit]
        if len(st) < 20:
            raise RuntimeError(f"only {len(st)} catalogue stars in the frame - not enough for a field model")
        x, y = self.wcs.all_world2pix([s['ra_deg'] for s in st], [s['dec_deg'] for s in st], 0)
        m = np.array([star_mag(s) for s in st])
        # stars whose zero order or first order can touch the frame
        reach = k * 1150
        keep = (x > -reach) & (x < nx + reach) & (y > -reach) & (y < ny + reach)
        self.stars = [st[i] for i in np.nonzero(keep)[0]]
        self.x, self.y, self.m = x[keep].astype(float), y[keep].astype(float), m[keep]
        say(f"field model: {len(self.stars)} catalogue stars; zero-order positions ...")
        self._fix_positions()
        say("field model: direction of the main first order ...")
        self.side = self.side_hint or self._main_side()
        self.angle = self.tilt if self.side > 0 else self.tilt + 180.0
        say("field model: trace geometry from bright isolated stars ...")
        iso = self._isolated()
        if len(iso) < 8:
            raise RuntimeError(f"only {len(iso)} bright isolated stars for the trace geometry (need 8)")
        self._fit_geometry(iso)
        say(f"field model: profiles from {len(iso)} stars ...")
        self._fit_profiles(iso)
        self.ok = True
        self.note = (f"field model: {len(self.stars)} stars, geometry from {self.n_geo} and profiles from "
                     f"{len(self.P)} bright isolated stars (trace rms {self.geo_rms:.2f} px)")
        say(self.note)
        return self

    def _fix_positions(self):
        """Plane correction of the WCS positions from centroids of bright zero orders in the frame."""
        d = self.data
        ny, nx = d.shape
        idx = [i for i in np.argsort(self.m) if 20 < self.x[i] < nx - 20 and 20 < self.y[i] < ny - 20][:300]
        rows = []
        for i in idx:
            try:
                x0, y0, _ = sp.zero_order(d, self.x[i], self.y[i], box=4, r=5)
            except Exception:
                continue
            if np.hypot(x0 - self.x[i], y0 - self.y[i]) < 3:
                rows.append((self.x[i], self.y[i], x0 - self.x[i], y0 - self.y[i]))
        self.n_pos = len(rows)
        if len(rows) < 10:
            return
        R = np.array(rows)
        A = np.c_[np.ones(len(R)), R[:, 0] / 1000, R[:, 1] / 1000]
        cx = self._robust_lstsq(A, R[:, 2]); cy = self._robust_lstsq(A, R[:, 3])
        B = np.c_[np.ones(len(self.x)), self.x / 1000, self.y / 1000]
        self.x = self.x + B @ cx
        self.y = self.y + B @ cy

    @staticmethod
    def _robust_lstsq(A, y):
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        for _ in range(3):
            r = y - A @ c
            mad = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
            ok = np.abs(r) < 3 * mad
            if ok.sum() < A.shape[1] + 2:
                break
            c, *_ = np.linalg.lstsq(A[ok], y[ok], rcond=None)
        return c

    def _main_side(self):
        """+1 or -1: which first order carries more light (bright stars, 450-650 nm)."""
        d = self.data
        ny, nx = d.shape
        k = self.k
        votes = []
        for i in np.argsort(self.m)[:60]:
            sums = []
            for sd in (+1, -1):
                s = sd * np.arange(k * 450, k * 650)
                t = np.arange(-8, 9.)
                tb = np.array([-40., -35., 35., 40.])
                v = _strip(d, self.x[i], self.y[i], self.tilt, s, t)
                b = np.nanmedian(_strip(d, self.x[i], self.y[i], self.tilt, s, tb), axis=0)
                if np.isnan(v).mean() > 0.2:
                    sums.append(np.nan); continue
                sums.append(np.nansum(v - b))
            if np.isfinite(sums).all():
                votes.append(1 if sums[0] >= sums[1] else -1)
            if len(votes) >= 25:
                break
        return 1 if (not votes or np.sum(votes) >= 0) else -1

    def _st(self, i, s, t):
        return _strip(self.data, self.x[i], self.y[i], self.angle, s, t)

    def _rel(self, i, j):
        """(s, t) of star j in the frame of star i (along the main order)."""
        a = np.radians(self.angle); ux, uy = np.sin(a), np.cos(a)
        dx, dy = self.x[j] - self.x[i], self.y[j] - self.y[i]
        return dx * ux + dy * uy, dx * uy - dy * ux

    def _isolated(self, mag_bright=None, nmax=45):
        """Bright stars with the main first order (360-900 nm) in the frame and no comparable star (< m+2)
        within 25 px of their zero order or first order."""
        d = self.data
        ny, nx = d.shape
        k = self.k
        a = np.radians(self.angle); ux, uy = np.sin(a), np.cos(a)
        mlim = mag_bright if mag_bright is not None else np.nanpercentile(self.m, 8) + 1.0
        out = []
        for i in np.argsort(self.m):
            if self.m[i] > mlim:
                break
            xe, ye = self.x[i] + ux * k * 900, self.y[i] + uy * k * 900
            xs, ys = self.x[i] + ux * k * 360, self.y[i] + uy * k * 360
            if not (60 < self.x[i] < nx - 60 and 60 < self.y[i] < ny - 60 and 30 < xe < nx - 30 and 30 < ye < ny - 30
                    and 30 < xs < nx - 30 and 30 < ys < ny - 30):
                continue
            dx, dy = self.x - self.x[i], self.y - self.y[i]
            so, to = dx * ux + dy * uy, dx * uy - dy * ux
            bad = (np.abs(to) < 25) & (((so > k * 300) & (so < k * 1000)) | ((so > -k * 600) & (so < k * 600))) \
                & (self.m < self.m[i] + 2.0)
            bad[i] = False
            if bad.any():
                continue
            # saturated first orders are no good for profiles
            if self.saturation:
                v = self._st(i, np.arange(k * 450, k * 700), np.arange(-3, 4.))
                if np.nanmax(v) >= 0.98 * float(self.saturation):
                    continue
            out.append(i)
            if len(out) >= nmax:
                break
        return out

    # ------------------------------------------------------------------ geometry
    def _measure_trace(self, i, nbin=40):
        k = self.k
        s = np.arange(int(k * 360), int(k * 900)).astype(float); t = np.arange(-30, 31.)
        st = self._st(i, s, t)
        out = []
        for s1 in range(0, len(s) - nbin, nbin):
            p = np.nanmedian(st[:, s1:s1 + nbin], axis=1)
            if not np.isfinite(p).all():
                continue
            try:
                pp, cv = curve_fit(_gauss, t, p, p0=[p.max() - np.median(p), 0, 4, np.median(p), 0], maxfev=4000)
            except Exception:
                continue
            A, mu, sg = pp[0], pp[1], abs(pp[2])
            e = np.sqrt(np.diag(cv))[1] if np.isfinite(cv).all() else 9
            if A > 0 and 1.0 < sg < 12 and abs(mu) < 20 and e < 0.5:
                out.append((s[s1] + nbin / 2, mu, sg))
        return np.array(out)

    def _fit_geometry(self, iso):
        rows = []
        for i in iso:
            mt = self._measure_trace(i)
            if len(mt) < 8:
                continue
            cs = np.polyfit(mt[:, 0], mt[:, 1], 2)
            if np.std(mt[:, 1] - np.polyval(cs, mt[:, 0])) > 0.6:
                continue
            rows.append((self.x[i], self.y[i], *cs))
        if len(rows) < 6:
            raise RuntimeError(f"trace measured on only {len(rows)} stars (need 6)")
        R = np.array(rows)
        A = np.c_[np.ones(len(R)), R[:, 0] / 1000, R[:, 1] / 1000]
        self.geo = {name: self._robust_lstsq(A, R[:, 2 + j]) for j, name in enumerate(('t2', 't1', 't0'))}
        self.n_geo = len(R)
        k = self.k
        res = []
        for r in R:
            for s in (k * 450, k * 600, k * 750):
                res.append(np.polyval(r[2:5], s) - self.t_of_s(r[0], r[1], s))
        self.geo_rms = float(np.std(res))

    def tpoly(self, x, y):
        v = np.array([1.0, x / 1000, y / 1000])
        return float(v @ self.geo['t2']), float(v @ self.geo['t1']), float(v @ self.geo['t0'])

    def t_of_s(self, x, y, s):
        return np.polyval(self.tpoly(x, y), s)

    # ------------------------------------------------------------------ profiles
    def _fit_profiles(self, iso, sbin=50):
        k = self.k
        self.sbin = sbin
        self.sc = np.arange(k * 360 + sbin / 2, k * 1000, sbin)
        t = np.arange(-45, 46).astype(float)
        P, XY, R = [], [], []
        for i in iso:
            s = np.arange(self.sc[0] - sbin / 2, self.sc[-1] + sbin / 2).astype(float)
            stp = self._st(i, s, t)
            tc = self.t_of_s(self.x[i], self.y[i], s)
            prof = np.full((len(self.sc), len(TP)), np.nan); tot = np.full(len(self.sc), np.nan)
            for b, c in enumerate(self.sc):
                cols = []
                for q in np.nonzero(np.abs(s - c) < sbin / 2)[0]:
                    col = stp[:, q]
                    if np.isnan(col).any():
                        continue
                    sky = np.nanmedian(col[np.abs(t - tc[q]) > 35])
                    cols.append(np.interp(TP + tc[q], t, col - sky))
                if len(cols) < sbin / 2:
                    continue
                p = np.nanmedian(np.array(cols), axis=0)
                if np.isfinite(p).all() and p.sum() > 0:
                    tot[b] = p.sum(); prof[b] = p / p.sum()
            okb = np.isfinite(prof).all(axis=1)
            if okb.sum() < 6:
                continue
            idx = np.nonzero(okb)[0]
            for bb in np.nonzero(~okb)[0]:
                prof[bb] = prof[idx[np.argmin(np.abs(idx - bb))]]
            P.append(prof); XY.append((self.x[i], self.y[i])); R.append(tot / 10 ** (-0.4 * (self.m[i] - 10)))
        if len(P) < 4:
            raise RuntimeError(f"profiles measured on only {len(P)} stars (need 4)")
        self.P, self.PXY = np.array(P), np.array(XY)
        r = np.nanmedian(np.array(R), axis=0)
        self.resp = np.where(np.isfinite(r), r, 0.0)

    def _prof_table(self, x, y):
        key = (round(x, 1), round(y, 1))
        if key not in self._pcache:
            dd = np.hypot(self.PXY[:, 0] - x, self.PXY[:, 1] - y)
            nn = np.argsort(dd)[:4]
            w = 1 / (dd[nn] + 300) ** 2
            w /= w.sum()
            self._pcache[key] = np.tensordot(w, self.P[nn], axes=1)
        return self._pcache[key]

    def _prof_from(self, tab, s):
        """profile() with the interpolation table of the star already looked up (v5.26)."""
        sb = min(max((s - self.sc[0]) / self.sbin, 0.0), len(self.sc) - 1.001)   # = np.clip, scalar
        b0 = int(sb); f = sb - b0
        return tab[b0] * (1 - f) + tab[b0 + 1] * f

    def expected(self, mag, s):
        """expected first-order signal (ADU per column along the dispersion) of a star of magnitude mag."""
        return 10 ** (-0.4 * (mag - 10)) * np.interp(s, self.sc, self.resp, left=0.0, right=0.0)

    # ------------------------------------------------------------------ selection
    def star_at(self, x, y, r_zero=10.0, r_trace=8.0):
        """Catalogue star meant by a click at (x, y): the nearest zero order within r_zero px, else the star whose
        main first order passes through the click (largest expected signal there). Returns (index, how) or
        (None, reason)."""
        if not self.ok:
            return None, 'no field model'
        d0 = np.hypot(self.x - x, self.y - y)
        j = int(np.argmin(d0))
        if d0[j] <= r_zero:
            # a clearly brighter zero order a little further away wins (click between two stars)
            near = np.nonzero(d0 <= r_zero)[0]
            j = int(near[np.argmin(d0[near] + 2.0 * (self.m[near] - self.m[near].min()))])
            return j, 'zero order'
        k = self.k
        a = np.radians(self.angle); ux, uy = np.sin(a), np.cos(a)
        dx, dy = x - self.x, y - self.y
        s = dx * ux + dy * uy; t = dx * uy - dy * ux
        cand = np.nonzero((s > k * S_LO) & (s < k * S_HI))[0]
        best, bw = None, 0.0
        for i in cand:
            tt = self.t_of_s(self.x[i], self.y[i], s[i])
            dt = t[i] - tt
            if abs(dt) > r_trace:
                continue
            w = self.expected(self.m[i], s[i]) * np.exp(-dt ** 2 / (2 * 3.0 ** 2))
            if w > bw:
                best, bw = int(i), w
        if best is not None:
            return best, 'first order'
        return None, 'no catalogue star or spectrum at the click'

    # ------------------------------------------------------------------ extraction
    def extract(self, i, half=40, prior_frac=0.5, zero_mask=None):
        """Deblended first order of star i. Returns dict s (px from the zero order), flux (ADU per column),
        blend (bool per s), contam (neighbour light within +-12 px / target), masked (fraction of masked pixels),
        neighbours (list of star indices whose first orders cross the window)."""
        k = self.k
        x0, y0, m0 = self.x[i], self.y[i], self.m[i]
        s = np.arange(int(k * S_LO), int(k * S_HI)).astype(float)
        t = np.arange(-half, half + 1).astype(float)
        st = self._st(i, s, t)
        tc = self.t_of_s(x0, y0, s)
        zr = zero_mask or (lambda mag: float(np.clip(6 + 2.2 * (14 - mag), 5, 25)))
        O = []
        for j in range(len(self.x)):
            if j == i:
                continue
            so, to = self._rel(i, j)
            if abs(to) > half + 40 or so < -k * 2300 or so > k * 2300:
                continue
            O.append((j, so, to, self.tpoly(self.x[j], self.y[j]), zr(self.m[j])))
        # v5.26: everything that depends on the neighbour but not on the column is computed once
        # (profile table, expected signal of the first order and of the -1st / 2nd orders along s)
        # instead of in every column - same numbers, several times faster in crowded fields.
        resp_s = lambda mag, ss: 10 ** (-0.4 * (mag - 10)) * np.interp(ss, self.sc, self.resp, left=0.0, right=0.0)
        tab0 = self._prof_table(x0, y0)
        e_t_all = resp_s(m0, s)
        OX = []
        for j, so, to, cpoly, zrj in O:
            s_rel_all = s - so
            OX.append((self._prof_table(self.x[j], self.y[j]), resp_s(self.m[j], s_rel_all),
                       {order: resp_s(self.m[j], np.abs(s_rel_all) / abs(order)) for order in (-1, 2)}))
        n = len(s)
        flux = np.full(n, np.nan); contam = np.full(n, np.nan); blend = np.zeros(n, bool); maskf = np.zeros(n)
        used = set()
        for q, si in enumerate(s):
            y = st[:, q]
            good = np.isfinite(y)
            if good.sum() < 0.5 * len(t):
                maskf[q] = 1
                continue
            c0 = np.interp(t - tc[q], TP, self._prof_from(tab0, si), left=0, right=0)
            comps, priors = [c0], [None]
            e_t = float(e_t_all[q])
            for (j, so, to, (c2, c1, cc0), zrj), (tab_j, exp_j, exp_o) in zip(O, OX):
                if abs(si - so) < zrj:
                    good &= np.abs(t - to) > zrj
                s_rel = si - so
                if k * S_LO <= s_rel <= k * 1100:
                    tt = to + c2 * s_rel ** 2 + c1 * s_rel + cc0
                    if abs(tt) < half + 25:
                        comps.append(np.interp(t - tt, TP, self._prof_from(tab_j, s_rel), left=0, right=0))
                        pj = float(exp_j[q])
                        priors.append(pj)
                        used.add(j)
                        if abs(tt - tc[q]) < 4 and pj > 0.1 * max(e_t, 1.0):
                            blend[q] = True
                for order, ratio in ((-1, 0.04), (2, 0.015)):
                    sabs = abs(s_rel) / abs(order)
                    if np.sign(s_rel) == np.sign(order) and k * S_LO <= sabs <= k * 1100:
                        tt = to + cc0 + c1 * s_rel + c2 * s_rel ** 2 / (order * order)
                        if abs(tt) < half + 25:
                            pr = ratio * float(exp_o[order][q])
                            if pr > 20:
                                comps.append(np.interp(t - tt, TP, self._prof_from(tab_j, sabs),
                                                       left=0, right=0))
                                priors.append(('weak', pr))
            if (c0 * ~good).sum() > 0.3:
                maskf[q] = 1
                continue
            comps += [np.ones_like(t), t / half]
            priors += [None, None]
            M = np.array(comps).T[good]
            yy = y[good]
            sig = 1.4826 * np.median(np.abs(np.diff(yy))) / np.sqrt(2) + 1.0
            rows_A, rows_b = [M / sig], [yy / sig]
            for j, pr in enumerate(priors):
                if pr is None:
                    continue
                e = np.zeros(M.shape[1])
                if isinstance(pr, tuple):
                    w = 1 / (pr[1] + sig); e[j] = w
                    rows_A.append(e[None, :]); rows_b.append(np.array([pr[1] * w]))
                else:
                    w = 1 / (prior_frac * pr + sig); e[j] = w
                    rows_A.append(e[None, :]); rows_b.append(np.array([pr * w]))
            c, *_ = np.linalg.lstsq(np.vstack(rows_A), np.concatenate(rows_b), rcond=None)
            flux[q] = c[0]
            win = np.abs(t - tc[q]) <= 12
            nb = np.array(comps[1:-2]).T @ c[1:-2] if len(comps) > 3 else np.zeros_like(t)
            contam[q] = np.sum(nb[win]) / max(c[0] * np.sum(c0[win]), 1e-9)
            maskf[q] = 1 - good.mean()
        return {'s': s, 'flux': flux, 'blend': blend, 'contam': contam, 'masked': maskf, 'tc': tc,
                'neighbours': sorted(used)}

    def analyse_star(self, i, use_balmer=True, gate=sp.DEFAULT_GATE_PX, full=True):
        """Result dict in the format of spectra.analyse (for the spectrum window and the CSV export): the main
        first order deblended, the other order and the projection from spectra.analyse at the field tilt.
        full=False (v5.29, 'All stars' batch): only the main first order - the other order and the projection
        (a complete spectra.analyse per star) are not computed; the batch does not use them."""
        k = self.k
        if full:
            res = sp.analyse(self.data, self.x[i], self.y[i], px_per_nm=k, tilt_guess=self.tilt, gate=gate,
                             auto_tilt=False, use_balmer=False, saturation=self.saturation)
        else:
            res = {'orders': {}}
        e = self.extract(i)
        side = self.side
        dist, flux = e['s'], e['flux']
        good = np.isfinite(flux)
        hp = flux[good] - np.convolve(flux[good], np.ones(9) / 9, mode='same') if good.sum() > 30 else np.array([])
        # 1.06 = sqrt(9/8): a residual from a 9-point running mean has the variance sigma^2 (1 - 1/9)
        noise = 1.4826 * np.median(np.abs(hp - np.median(hp))) * 1.06 if hp.size else np.nan
        strong = (dist >= k * 420) & (dist <= k * 700) & good
        level = float(np.nanmedian(flux[strong])) if strong.any() else np.nan
        snr = float(level / noise) if (np.isfinite(noise) and noise > 0 and np.isfinite(level)) else 0.0
        # saturation of this star's own first order: raw pixels within +-3 px of its trace, in columns where it
        # dominates (neighbour light < 50 %), at or above the configured limit (the plateau test of
        # spectra.analyse looks at a 31x31 box and is fooled by bright neighbours in crowded fields)
        sat = False
        if self.saturation:
            own = np.isfinite(e['contam']) & (e['contam'] < 0.5) & (dist >= k * 380) & (dist <= k * 800)
            if own.any():
                tt = np.arange(-40, 41).astype(float)
                raw = _strip(self.data, self.x[i], self.y[i], self.angle, dist[own], tt)
                near = np.abs(tt[:, None] - e['tc'][own][None, :]) <= 3
                v = raw[near & np.isfinite(raw)]
                sat = bool(v.size and np.max(v) >= float(self.saturation))
        no = {'trace': None, 'snr': snr, 'saturated': sat, 'dist': dist, 'flux': flux,
              'blend': e['blend'], 'contam': e['contam'], 'masked': e['masked'],
              'status': 'outside frame' if np.mean(~good) > 0.5 else ('ok' if snr >= 5 else 'weak')}
        res['orders'][side] = no
        k_used, k_source, balmer = k, 'Settings', None
        if use_balmer and no['status'] == 'ok' and not no['saturated']:
            b = sp.balmer_scale(dist, np.nan_to_num(flux), k)
            if b is not None:
                k_used, k_source, balmer = b[0], f"Balmer lines of this star (m={side:+d}, {b[1]} lines, rms {b[2]:.2f} nm)", b
        for sd, oo in res['orders'].items():
            oo['lam'] = oo['dist'] / k_used
            if oo['status'] != 'outside frame' and np.isfinite(oo['flux']).sum() > 20:
                oo['norm'], oo['cont'] = sp.normalise(oo['flux'], k_used)
                oo['lines'] = (sp.identify(sp.find_dips(oo['lam'], oo['norm'], k_used, cont=oo['cont']))
                               if oo['status'] == 'ok' and oo['snr'] >= 8 and not oo['saturated'] else [])
            else:
                oo['norm'] = np.full(len(oo['dist']), np.nan)
                oo['cont'] = oo['norm']
                oo['lines'] = []
        rng = (dist >= k * 420) & (dist <= k * 700)
        xi, yi = int(round(self.x[i])), int(round(self.y[i]))
        core = self.data[max(0, yi - 4):yi + 5, max(0, xi - 4):xi + 5]
        if core.size and np.isfinite(core).any():          # zero order of this star only (radius 4 px)
            res['peak'] = float(np.nanmax(core))
            res['zero_saturated'] = bool(self.saturation and res['peak'] >= float(self.saturation))
        res.update({'k': k_used, 'k_source': k_source, 'balmer': balmer, 'angle': self.tilt, 'tilt_auto': False,
                    'deblended': True, 'side': side, 'star_index': int(i), 'star': self.stars[i],
                    'blend_frac': float(np.mean(e['blend'][rng])) if rng.any() else 0.0,
                    'contam_med': float(np.nanmedian(e['contam'][rng])) if np.isfinite(e['contam'][rng]).any() else np.nan,
                    'neighbours': e['neighbours'], 'x0': float(self.x[i]), 'y0': float(self.y[i]),
                    'field_note': self.note})
        return res

    # ------------------------------------------------------------------ helpers for the window
    def neighbour_traces(self, i, half=60):
        """Predicted traces (s, t) of other first orders and the zero orders within +-half px of star i's spectrum
        (for the image panel)."""
        k = self.k
        out, zeros = [], []
        for j in range(len(self.x)):
            if j == i:
                continue
            so, to = self._rel(i, j)
            if abs(to) > half + 30:
                continue
            sr = np.arange(k * S_LO, k * 1100, 6.0)
            ss = so + sr
            tt = to + self.t_of_s(self.x[j], self.y[j], sr)
            m = (ss > k * S_LO) & (ss < k * S_HI) & (np.abs(tt) < half)
            if m.any():
                out.append((ss[m], tt[m], float(self.m[j])))
            if k * S_LO < so < k * S_HI and abs(to) < half:
                zeros.append((so, to, float(self.m[j])))
        return out, zeros

    def strip_image(self, i, half=60):
        k = self.k
        s = np.arange(int(k * S_LO), int(k * S_HI)).astype(float)
        t = np.arange(-half, half + 1).astype(float)
        return s, t, self._st(i, s, t)

    def isolated_with_colour(self, nmax=15):
        """Bright isolated stars with B and V (for the instrument response of the classification)."""
        out = []
        for i in self._isolated(nmax=60):
            s = self.stars[i]
            try:
                b, v = float(s.get('B_mag')), float(s.get('V_mag'))
            except (TypeError, ValueError):
                continue
            if np.isfinite(b) and np.isfinite(v):
                out.append(i)
            if len(out) >= nmax:
                break
        return out
