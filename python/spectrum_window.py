"""
Spectrum window for slitless grating frames (v5.7).

Opened from the FITS viewer by a left click on a star when the frame's filter is a grating
(Settings: grating keyword). Shows
  * top: the cut along the dispersion with the zero order (m=0) in the middle and the orders
    on both sides (m=+1 / m=-1, whichever are in the frame and bright enough);
  * bottom: the first order(s) against wavelength with the lines found (Balmer, other stellar
    and telluric lines) marked;
  * title: file, star coordinates and catalogue ID.
Buttons: recompute with other settings (gate, tilt, scale), save the picture (PNG/PDF/SVG)
and the numbers (CSV: signal against pixel distance and wavelength).
v5.17: plate-solved frames with the reference catalogue are deblended (python/spectra_field.py): a model of all
catalogue stars of the frame (built once per frame), the click snaps to the catalogued star (a click on a spectrum
selects the star it belongs to), all first orders crossing the spectrum are fitted together, blended wavelengths
are shaded, and a middle panel shows the image along the spectrum with the predicted neighbours. 'All stars (CSV)'
extracts (and optionally classifies) every catalogued star of the frame down to a magnitude limit.
"""
import os
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from python import spectra as sp

_RESPONSE_CACHE = {}       # (file, side, k) -> (log_response, n_stars)
_FIELD_MODELS_MAX = 2       # v5.24
_FIELD_MODELS = {}         # (file, k, tilt) -> FieldModel or the exception of the failed build (v5.17)
_FIELD_MODELS_LOCK = threading.Lock()   # v5.29: one build per key (two quick clicks built two ~240 MB models)
_FIELD_EBV = {}            # file -> field reddening E(B-V) typed in the window (v5.17.1; kept while Calibra runs)
def crowd_note(contam_med):
    """v5.17.1: quality note for a deblended spectrum with much neighbour light (None if below 30 %)."""
    c = np.nan_to_num(contam_med, nan=0.0)
    if c < 0.3:
        return None
    return (f"neighbour light {100 * c:.0f} % - type uncertain (M 38: with a field E(B-V) only about half of such "
            "stars within one class of the CMD)")


NO_EBV_NOTE = ("no field E(B-V) given - in a reddened field (cluster) the type comes out too cool "
               "(M 38, E 0.3: by ~0.14 dex); enter the cluster's E(B-V), e.g. from the Cluster CMD fit")


def parse_ebv(text):
    """Field reddening from the entry: None if empty, else a float in 0..3 (ValueError otherwise)."""
    t = (text or '').strip().replace(',', '.')
    if not t:
        return None
    v = float(t)
    if not 0.0 <= v <= 3.0:
        raise ValueError("E(B-V) must be between 0 and 3")
    return v

_KIND_COL = {'H': '#c0392b', 'star': '#7d3c98', 'tell': '#2471a3', '': '#777777'}
_ORDER_COL = {+1: '#111111', -1: '#d35400'}


class SpectrumWindow:
    def __init__(self, parent, data, x, y, meta, settings, out_dir=None):
        """
        data: image (numpy, 0-based); x, y: click (0-based); meta: dict with file, filter,
        date_obs, exptime, binning, wcs (astropy WCS or None), catalogue lookup callable
        'identify(ra, dec) -> dict or None'; settings: px_per_nm (bin 1), tilt, gate, saturation.
        """
        self.data, self.meta, self.out_dir = data, dict(meta), out_dir
        self.res = None
        self._gen = 0          # v5.29: generation of the extraction; results of an overtaken one are dropped
        self.win = tk.Toplevel(parent)
        self.win.title(f"Grating spectrum - {os.path.basename(meta.get('file', ''))}")
        self.win.geometry("1150x860")

        bar = ttk.Frame(self.win)
        bar.pack(side=tk.TOP, fill=tk.X, padx=6, pady=4)
        k1 = float(settings.get('px_per_nm', sp.DEFAULT_PX_PER_NM))
        self.v_k = tk.DoubleVar(value=round(sp.scale_for_binning(k1, meta.get('binning', 1)), 4))
        self.v_tilt = tk.DoubleVar(value=float(settings.get('tilt', sp.DEFAULT_TILT_DEG)))
        self.v_gate = tk.IntVar(value=int(settings.get('gate', sp.DEFAULT_GATE_PX)))
        self.v_auto = tk.BooleanVar(value=True)
        self.v_balmer = tk.BooleanVar(value=True)
        self.v_norm = tk.BooleanVar(value=False)
        self.can_deblend = meta.get('wcs') is not None and meta.get('field_stars') is not None
        self.v_deblend = tk.BooleanVar(value=self.can_deblend)
        self.v_weighted = tk.BooleanVar(value=False)
        self.fm = None
        self.sat = settings.get('saturation')
        for lbl, var, w in (("Scale (px/nm):", self.v_k, 7), ("Tilt (deg):", self.v_tilt, 6), ("Gate (+-px):", self.v_gate, 4)):
            ttk.Label(bar, text=lbl).pack(side=tk.LEFT, padx=(6, 2))
            ttk.Entry(bar, textvariable=var, width=w).pack(side=tk.LEFT)
        ttk.Checkbutton(bar, text="fit tilt", variable=self.v_auto).pack(side=tk.LEFT, padx=6)
        ttk.Checkbutton(bar, text="scale from Balmer lines", variable=self.v_balmer).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(bar, text="normalised", variable=self.v_norm, command=self._draw).pack(side=tk.LEFT, padx=6)
        cb = ttk.Checkbutton(bar, text="deblend", variable=self.v_deblend)
        cb.pack(side=tk.LEFT, padx=2)
        if not self.can_deblend:
            cb.state(['disabled'])
        ttk.Checkbutton(bar, text="weighted", variable=self.v_weighted).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text="Recompute", command=self._compute).pack(side=tk.LEFT, padx=6)
        ttk.Button(bar, text="Classify", command=self._classify).pack(side=tk.LEFT, padx=6)
        self.v_allcls = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="incl. supergiants", variable=self.v_allcls).pack(side=tk.LEFT)
        ttk.Label(bar, text="E(B-V) field:").pack(side=tk.LEFT, padx=(8, 1))
        e0 = _FIELD_EBV.get(meta.get('file'))
        self.v_ebv = tk.StringVar(value='' if e0 is None else f"{e0:.3f}")
        ttk.Entry(bar, textvariable=self.v_ebv, width=6).pack(side=tk.LEFT)
        self.pickles_dir = settings.get('pickles_dir', '')
        self.cls = None
        ttk.Button(bar, text="Save Picture", command=self._save_png).pack(side=tk.RIGHT, padx=3)
        ttk.Button(bar, text="Save Data (CSV)", command=self._save_csv).pack(side=tk.RIGHT, padx=3)
        self.b_all = ttk.Button(bar, text="All stars (CSV)", command=self._all_stars)
        self.b_all.pack(side=tk.RIGHT, padx=3)
        if not self.can_deblend:
            self.b_all.state(['disabled'])

        self.fig = Figure(figsize=(11, 7.6), dpi=96)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.win)
        tb_frame = ttk.Frame(self.win)
        tb_frame.pack(side=tk.BOTTOM, fill=tk.X)
        NavigationToolbar2Tk(self.canvas, tb_frame)
        self.info = tk.StringVar(value="Computing ...")
        tk.Label(self.win, textvariable=self.info, anchor='w', justify=tk.LEFT, fg="#1a3a5f",
                 font=("Consolas", 9), wraplength=1100).pack(side=tk.BOTTOM, fill=tk.X, padx=6)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.click = (float(x), float(y))
        self._compute()

    # ------------------------------------------------------------------ computation
    def _compute(self):
        try:
            k, tilt, gate = float(self.v_k.get()), float(self.v_tilt.get()), int(self.v_gate.get())
        except (tk.TclError, ValueError):
            messagebox.showerror("Spectrum", "Scale, tilt and gate must be numbers.", parent=self.win)
            return
        self.info.set("Computing ...")
        auto, balmer = self.v_auto.get(), self.v_balmer.get()
        deblend, weighted = self.v_deblend.get() and self.can_deblend, self.v_weighted.get()

        self.fm_note = ''
        self._gen += 1
        gen = self._gen

        def work():
            try:
                res = None
                if deblend:
                    fm = self._field_model(k, tilt)
                    if fm is not None:
                        i, how = fm.star_at(*self.click)
                        if i is not None:
                            res = fm.analyse_star(i, use_balmer=balmer, gate=gate)
                            res['picked'] = how
                        else:
                            self.fm_note = f"Deblending: {how} - single-star extraction instead."
                if res is None:
                    res = sp.analyse(self.data, self.click[0], self.click[1], px_per_nm=k, tilt_guess=tilt,
                                     gate=gate, auto_tilt=auto, use_balmer=balmer, saturation=self.sat,
                                     weighted=weighted)
                res['_meta'] = self._identify(res)     # v5.29: applied in _done (main thread, current run only)
                err = None
            except Exception as e:
                res, err = None, e
            try:
                self.win.after(0, lambda: self._done(res, err, gen))
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _say(self, msg):
        try:
            self.win.after(0, lambda: self.info.set(msg))
        except Exception:
            pass

    def _field_model(self, k, tilt):
        """v5.17: the field model of this frame (built once, in this worker thread). None if not possible
        (the reason goes to self.fm_note)."""
        from python import spectra_field as sf
        self.fm_note = ''
        key = (self.meta.get('file'), round(k, 4), round(tilt, 3))
        with _FIELD_MODELS_LOCK:
            return self._field_model_locked(key, k, tilt, sf)

    def _field_model_locked(self, key, k, tilt, sf):
        fm = _FIELD_MODELS.get(key)
        if fm is None:
            try:
                self._say("Deblending: reading the catalogue stars of the frame ...")
                stars = self.meta['field_stars']() or []
                fm = sf.FieldModel(self.data, self.meta['wcs'], stars, k, tilt, saturation=self.sat)
                fm.build(lambda m: self._say("Deblending: " + m + " ..."))
            except Exception as e:
                fm = e
            # v5.24: failed builds are not remembered (the next click tries again, e.g. after the
            # catalogue became available), and at most _FIELD_MODELS_MAX models are kept (each
            # holds frame-sized arrays, about 240 MB for a 6248x4176 frame)
            if not isinstance(fm, Exception):
                while len(_FIELD_MODELS) >= _FIELD_MODELS_MAX:
                    _FIELD_MODELS.pop(next(iter(_FIELD_MODELS)))
                _FIELD_MODELS[key] = fm
        if isinstance(fm, Exception):
            self.fm_note = f"Deblending not possible ({fm}) - single-star extraction."
            self.fm = None
            return None
        self.fm = fm
        return fm

    def _identify(self, res):
        """Coordinates (WCS) and catalogue ID of the zero order. v5.29: returns the meta values (set in
        _done, in the main thread) instead of writing self.meta from the worker."""
        out = {'ra_deg': None, 'dec_deg': None, 'catalogue_id': '', 'catalogue_mags': ''}
        w = self.meta.get('wcs')
        if w is None:
            return out
        try:
            ra, dec = w.all_pix2world(res['x0'], res['y0'], 0)
            out['ra_deg'], out['dec_deg'] = float(ra), float(dec)
        except Exception:
            return out
        ident = self.meta.get('identify')
        if ident:
            try:
                c = ident(float(ra), float(dec)) or {}
            except Exception:
                c = {}
            out['catalogue_id'] = c.get('display_name') or c.get('cat_id') or ''
            bm, vm = c.get('B_mag'), c.get('V_mag')
            out['bv'] = (float(bm) - float(vm)) if isinstance(bm, (int, float)) and isinstance(vm, (int, float)) \
                and np.isfinite(bm) and np.isfinite(vm) else None
            mags = []
            for b in 'BVRI':
                v = c.get(f'{b}_mag')
                if isinstance(v, (int, float)) and np.isfinite(v):
                    mags.append(f"{b}={v:.2f}")
            out['catalogue_mags'] = ' '.join(mags)
        return out

    def _done(self, res, err, gen=None):
        if gen is not None and gen != self._gen:
            return                  # v5.29: overtaken by a newer extraction (results could arrive out of order)
        if res is not None:
            for k_, v_ in res.pop('_meta', {}).items():
                if v_ is None and k_ in ('ra_deg', 'dec_deg'):
                    self.meta.pop(k_, None)
                else:
                    self.meta[k_] = v_
        if err is not None:
            self.info.set(f"Spectrum could not be extracted: {err}")
            return
        self.res = res
        self.cls = None
        if res['tilt_auto']:
            self.v_tilt.set(round(res['angle'], 2))
        self._draw()

    # ------------------------------------------------------------------ plot
    def _coord_text(self):
        m = self.meta
        if m.get('ra_deg') is None:
            return "no WCS (plate-solve the frame for coordinates and catalogue ID)"
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        c = SkyCoord(m['ra_deg'] * u.deg, m['dec_deg'] * u.deg)
        txt = (f"RA {c.ra.to_string(unit='hour', sep=':', precision=1)}  Dec "
               f"{c.dec.to_string(unit='deg', sep=':', precision=0, alwayssign=True)}")
        if m.get('catalogue_id'):
            txt += f"  -  {m['catalogue_id']}" + (f" ({m['catalogue_mags']})" if m.get('catalogue_mags') else '')
        return txt

    def _draw(self):
        res = self.res
        if res is None:
            return
        self.fig.clear()
        deb = bool(res.get('deblended')) and self.fm is not None
        if deb:
            gs = self.fig.add_gridspec(3, 1, height_ratios=[1.0, 0.9, 1.7])
            ax1 = self.fig.add_subplot(gs[0]); axi = self.fig.add_subplot(gs[1]); ax2 = self.fig.add_subplot(gs[2])
            self._draw_strip(axi, res)
        else:
            ax1 = self.fig.add_subplot(2, 1, 1)
            ax2 = self.fig.add_subplot(2, 1, 2)
        k = res['k']
        s, proj = res['s'], res['proj']
        ax1.plot(s, proj, lw=0.6, color='k')
        gap = (np.abs(s) > 60) & (np.abs(s) < k * 330) & np.isfinite(proj)
        noise = 1.4826 * np.median(np.abs(proj[gap] - np.median(proj[gap]))) if gap.sum() > 20 else 50.0
        ax1.set_yscale('symlog', linthresh=max(50.0, 5 * noise))
        ax1.axvline(0, color='#999', lw=0.5)
        ymax = np.nanmax(proj) if np.isfinite(proj).any() else 1
        ax1.text(0, ymax, ' m=0', va='top', fontsize=9)
        for sd, o in res['orders'].items():
            xm = sd * k * 550
            lab = f"m={sd:+d}: {o['status']}" + (" (saturated)" if o.get('saturated') else '')
            ax1.text(xm, ymax, lab, ha='center', va='top', fontsize=9, color=_ORDER_COL[sd])
            for nm, lb in ((400, '400'), (700, '700 nm')):
                ax1.axvline(sd * k * nm, color=_ORDER_COL[sd], lw=0.4, ls=':')
        ax1.set_xlabel(f"pixels from the zero order along the dispersion (tilt {res['angle']:.2f}°"
                       f"{', fitted' if res['tilt_auto'] else ''}; m=+1 towards +y)")
        ax1.set_ylabel(f"ADU (gate ±{res['gate']} px)")
        name = self.meta.get('catalogue_id') or 'star'
        self.fig.suptitle(f"{name} - x={res['x0']:.1f}, y={res['y0']:.1f} - {self._coord_text()}\n"
                          f"{os.path.basename(self.meta.get('file', ''))}  ({self.meta.get('filter', '')}, "
                          f"{self.meta.get('exptime', '')} s, {self.meta.get('date_obs', '')})", fontsize=10)

        norm = self.v_norm.get()
        shown = False
        all_lines = []
        for sd, o in res['orders'].items():
            if o['status'] == 'outside frame' or not np.isfinite(o['flux']).any():
                continue
            y = o['norm'] if norm else o['flux']
            alpha = 1.0 if o['status'] == 'ok' else 0.4
            lab = f"m={sd:+d}" + (" (saturated)" if o.get('saturated') else '') + ("" if o['status'] == 'ok' else " (weak)")
            ax2.plot(o['lam'], y, lw=0.8, color=_ORDER_COL[sd], alpha=alpha, label=lab)
            shown = True
            all_lines += [(sd, l) for l in o['lines']]
        if shown:
            ylo, yhi = ax2.get_ylim()
            if norm:
                ylo, yhi = 0.4, 1.35
                ax2.set_ylim(ylo, yhi)
            used = set()
            for sd, l in sorted(all_lines, key=lambda q: -q[1]['depth']):
                if not l['label']:
                    ax2.plot([l['nm']], [yhi - 0.03 * (yhi - ylo)], marker='v', ms=4, color='#999')
                    continue
                key = (l['label'], round(l['ref_nm']))
                if key in used:
                    continue
                used.add(key)
                c = _KIND_COL.get(l['kind'], '#777')
                ax2.axvline(l['ref_nm'], color=c, lw=0.6, ls='--')
                ax2.text(l['ref_nm'] + 0.8, yhi - 0.02 * (yhi - ylo), l['label'], color=c, fontsize=8,
                         rotation=90, va='top')
            ax2.legend(loc='upper right', fontsize=8)
        if self.cls is not None and not norm:
            c = self.cls
            ax2.plot(c['model_lam'], c['model'], color='#1e8449', lw=1.1, alpha=0.9,
                     label=f"Pickles {c['sp']}, E(B-V)={c['ebv']:.2f}")
            ax2.legend(loc='upper right', fontsize=8)
            ax2.text(0.01, 0.03, f"Classification: {c['sp']}   Teff ~{c['teff']:.0f} K "
                     f"({c['teff_range'][0]:.0f}-{c['teff_range'][1]:.0f})   E(B-V) {c['ebv']:.2f} ({c['ebv_source']})\n"
                     f"next: {', '.join(t[0] for t in c['top'][1:4])}   - {c['quality']}",
                     transform=ax2.transAxes, va='bottom', fontsize=8, color='#1e8449',
                     bbox=dict(facecolor='white', alpha=0.8, edgecolor='#1e8449'))
        ax2.set_xlim(370, 800)
        ax2.axvspan(760, 800, color='#eee', zorder=0)
        if deb:
            o = res['orders'][res['side']]
            bl = np.asarray(o.get('blend', []), bool)
            if bl.any():
                lam = o['lam']
                edges = np.flatnonzero(np.diff(np.r_[0, bl.astype(int), 0]))
                for a_, b_ in zip(edges[::2], edges[1::2]):
                    ax2.axvspan(lam[a_], lam[b_ - 1], color='#f5b041', alpha=0.25, zorder=0, lw=0)
                ax2.text(0.01, 0.02, "shaded: another spectrum within 4 px (blended)", transform=ax2.transAxes,
                         ha='left', va='bottom', fontsize=7, color='#b9770e')
        ax2.text(780, ax2.get_ylim()[0], '2nd order\noverlap', ha='center', va='bottom', fontsize=7, color='#888')
        ax2.set_xlabel(f"wavelength (nm) - λ = pixels / {k:.3f} px/nm ({1 / k:.3f} nm/px), {res['k_source']}")
        ax2.set_ylabel("normalised" if norm else "ADU (not flux-calibrated)")
        sec = ax2.secondary_xaxis('top', functions=(lambda l: l * k, lambda p: p / k))
        sec.set_xlabel("pixels from the zero order", fontsize=8)
        self.fig.tight_layout(rect=(0, 0, 1, 0.94))
        self.canvas.draw_idle()

        info = [f"Zero order x={res['x0']:.1f} y={res['y0']:.1f} (peak {res['peak']:.0f} ADU"
                f"{', saturated' if res['zero_saturated'] else ''}); tilt {res['angle']:.2f} deg; scale {k:.4f} px/nm ({res['k_source']})."]
        for sd, o in res['orders'].items():
            ln = ", ".join(f"{l['label']} {l['nm']:.1f}" for l in o['lines'] if l['label'])
            nu = sum(1 for l in o['lines'] if not l['label'])
            info.append(f"m={sd:+d}: {o['status']}{' (saturated - no line search)' if o.get('saturated') else ''}, SNR {o['snr']:.0f}"
                        + (f"; lines: {ln}" if ln else '') + (f"; {nu} unidentified dip(s) (grey triangles)" if nu else ''))
        if self.cls is not None:
            c = self.cls
            info.append(f"Classification (Pickles 1998, m={c['side']:+d}): {c['sp']}, Teff ~{c['teff']:.0f} K "
                        f"({c['teff_range'][0]:.0f}-{c['teff_range'][1]:.0f}), E(B-V) {c['ebv']:.2f} ({c['ebv_source']}); "
                        f"next {', '.join(t[0] for t in c['top'][1:4])}; response from {c['n_resp']} field stars; {c['quality']}."
                        + (f" CMD suggests {c['cmd']['sp']} (~{c['cmd']['teff']:.0f} K; (B-V)0 {c['cmd']['bv0']:.2f} = catalogue "
                           f"B-V - E(B-V), dwarf assumed)." if c.get('cmd') else ''))
        if deb:
            info.append(f"Deblended (v5.17): star chosen by the click on its {res.get('picked', 'zero order')}; "
                        f"{len(res['neighbours'])} neighbouring first orders fitted together with it; blended (another "
                        f"spectrum within 4 px) at {100 * res['blend_frac']:.0f} % of 420-700 nm; neighbour light near the "
                        f"trace (median) {100 * np.nan_to_num(res['contam_med']):.0f} %. {res.get('field_note', '')}." +
                        (" CAUTION: the neighbours are brighter than this star near its trace - shape and lines of "
                         "this spectrum are uncertain." if np.nan_to_num(res['contam_med']) > 1 else ""))
        elif getattr(self, 'fm_note', ''):
            info.append(self.fm_note)
        if res.get('dead_checkerboard'):
            info.append("Note: every other pixel of this frame carries no signal (checkerboard at the camera offset, "
                        "already in the raw frame) - filled from the neighbours for the spectrum.")
        self.info.set("\n".join(info))

    def _draw_strip(self, ax, res):
        """v5.17: the image along the spectrum (main first order) with the target trace (blue) and the predicted
        first orders / zero orders of the other catalogue stars (orange)."""
        fm, i = self.fm, res['star_index']
        k = fm.k
        s, t, img = fm.strip_image(i)
        good = np.isfinite(img)
        if good.any():
            lo, hi = np.nanpercentile(img, [5, 99.7])
            ax.imshow(np.arcsinh(np.clip((img - lo) / max(hi - lo, 1e-6), 0, None) * 10), aspect='auto', origin='lower',
                      extent=[s[0] / k, s[-1] / k, t[0], t[-1]], cmap='gray')
        ax.plot(s / k, fm.t_of_s(fm.x[i], fm.y[i], s), color='#3498db', lw=0.8)
        tr, zs = fm.neighbour_traces(i)
        for ss, tt, m in tr:
            ax.plot(ss / k, tt, color='#e67e22', lw=0.5, alpha=0.8)
        for so, to, m in zs:
            ax.plot(so / k, to, 'o', mfc='none', color='#e67e22', ms=4)
        ax.set_xlim(370, 800)
        ax.set_ylim(t[0], t[-1])
        ax.set_ylabel("across (px)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_title("image along the spectrum: blue = this star, orange = other catalogue stars (first orders, "
                     "zero orders)", fontsize=8)

    # ------------------------------------------------------------------ all stars (v5.17)
    def _all_stars(self):
        """Extract (and optionally classify) every catalogued star of the frame down to a magnitude limit;
        writes <frame>_spectra_summary.csv and <frame>_spectra.csv."""
        if not self.can_deblend:
            return
        lim = simpledialog.askfloat("All stars", "Extract all catalogued stars brighter than (Gaia G / V):",
                                    initialvalue=13.5, minvalue=5.0, maxvalue=18.0, parent=self.win)
        if lim is None:
            return
        from python import spectral_class as sc
        folder = self.pickles_dir
        if not sc.find_library(folder):
            from python import local_catalogs as lc
            folder = (lc.get_config() or {}).get('root') or ''
        try:
            ebv = self._ebv()
        except ValueError as e:
            messagebox.showerror("All stars", f"E(B-V) field: {e}", parent=self.win)
            return
        classify = bool(sc.find_library(folder)) and messagebox.askyesno(
            "All stars", "Also classify each spectrum (Pickles library)?\n\n" + (
                f"Field reddening E(B-V) = {ebv:.3f} (from the window)." if ebv is not None else
                "No field E(B-V) entered: in a reddened cluster the types come out too cool. Enter the cluster's "
                "E(B-V) (e.g. from the Cluster CMD fit) in the window first for better types."), parent=self.win)
        base = os.path.splitext(os.path.basename(self.meta.get('file', 'frame')))[0]
        out = filedialog.askdirectory(parent=self.win, initialdir=self.out_dir or os.getcwd(),
                                      title="Folder for the spectra of all stars")
        if not out:
            return
        k, tilt = float(self.v_k.get()), float(self.v_tilt.get())
        self.b_all.state(['disabled'])

        def work():
            try:
                fm = self._field_model(k, tilt)
                if fm is None:
                    raise RuntimeError(self.fm_note)
                ny, nx = fm.data.shape
                a = np.radians(fm.angle); ux, uy = np.sin(a), np.cos(a)
                idx = []
                for i in np.argsort(fm.m):
                    if fm.m[i] > lim:
                        break
                    xs, ys = fm.x[i] + ux * k * 400, fm.y[i] + uy * k * 400
                    xe, ye = fm.x[i] + ux * k * 700, fm.y[i] + uy * k * 700
                    if 0 <= fm.x[i] < nx and 0 <= fm.y[i] < ny and 10 < xs < nx - 10 and 10 < ys < ny - 10 \
                            and 10 < xe < nx - 10 and 10 < ye < ny - 10:
                        idx.append(int(i))
                tpl = lr = None
                if classify:
                    self._say("All stars: templates and instrument response ...")
                    tpl = sc.load_templates(folder)
                    spec = []
                    for i in fm.isolated_with_colour():
                        e = fm.extract(i)
                        st_ = fm.stars[i]
                        spec.append((e['s'] / k, e['flux'], float(st_['B_mag']) - float(st_['V_mag'])))
                    lr, nresp = sc.response(spec, tpl, ebv=ebv or 0.0)
                    if lr is None:
                        tpl = None
                summ = os.path.join(out, f"{base}_spectra_summary.csv")
                spec_p = os.path.join(out, f"{base}_spectra.csv")
                cols = ['catalogue_id', 'ra_deg', 'dec_deg', 'x0', 'y0', 'mag_used', 'B', 'V', 'G', 'BP', 'RP',
                        'status', 'snr', 'saturated', 'blended_frac_420_700', 'neighbour_light_median',
                        'class', 'teff', 'teff_lo', 'teff_hi', 'ebv', 'class_quality',
                        'bv0_cmd', 'cmd_type', 'cmd_teff', 'dlogT_spec_minus_cmd']
                with open(summ, 'w', encoding='utf-8', newline='') as fs, open(spec_p, 'w', encoding='utf-8', newline='') as fp:
                    fs.write(f"# Calibra {self._version()} - deblended first orders of {len(idx)} catalogued stars "
                             f"(mag <= {lim}) of {os.path.basename(self.meta.get('file', ''))}; {fm.note}\n")
                    if tpl is not None:
                        fs.write("# classification: Pickles 1998, " + (
                            f"field E(B-V) {ebv:.3f} (response stars dereddened, same E for every star; per-star fit mask: gaps and blends +-8 nm, 4-sigma clipping); cmd_type = type "
                            "the CMD suggests: (B-V)0 = catalogue B-V - E(B-V), mean dwarf sequence (Pecaut & Mamajek "
                            "2013), class V assumed; dlogT = log Teff(spectrum) - log Teff(CMD)\n" if ebv is not None
                            else "E(B-V) from the catalogue colour (" + NO_EBV_NOTE + ")\n"))
                    fs.write(",".join(cols) + "\n")
                    fp.write("catalogue_id,wavelength_nm,signal_adu,blended\n")
                    for n_, i in enumerate(idx):
                        self._say(f"All stars: {n_ + 1} of {len(idx)} ...")
                        r = fm.analyse_star(i, use_balmer=False, full=False)   # v5.29: main order only
                        o = r['orders'][fm.side]
                        st_ = fm.stars[i]
                        cid = str(st_.get('cat_id') or st_.get('id') or f"x{fm.x[i]:.0f}_y{fm.y[i]:.0f}")
                        c = None
                        if tpl is not None and o['status'] == 'ok' and not o['saturated']:
                            try:
                                bv = float(st_.get('B_mag')) - float(st_.get('V_mag'))
                                bv = bv if np.isfinite(bv) else None
                            except (TypeError, ValueError):
                                bv = None
                            try:
                                c = sc.classify(o['lam'], o['flux'], bv, lr, tpl, snr=o['snr'], ebv=ebv,
                                                blend=o.get('blend'))   # v5.17.2: per-star fit mask
                                cn = crowd_note(r.get('contam_med'))
                                if cn:
                                    c['quality'] = (c['quality'] + '; ' if c['quality'] != 'ok' else '') + cn
                            except Exception:
                                c = None
                        f = lambda v: '' if v is None or (isinstance(v, float) and not np.isfinite(v)) else (
                            f"{v:.4f}" if isinstance(v, float) else str(v))
                        g = lambda key: f(float(st_[key])) if isinstance(st_.get(key), (int, float)) else ''
                        row = [cid, f"{st_['ra_deg']:.6f}", f"{st_['dec_deg']:.6f}", f"{fm.x[i]:.1f}", f"{fm.y[i]:.1f}",
                               f"{fm.m[i]:.3f}", g('B_mag'), g('V_mag'), g('raw_G'), g('raw_BP'), g('raw_RP'),
                               o['status'], f"{o['snr']:.0f}", str(bool(o['saturated'])), f"{r['blend_frac']:.2f}",
                               f(r['contam_med']),
                               c['sp'] if c else '', f"{c['teff']:.0f}" if c else '',
                               f"{c['teff_range'][0]:.0f}" if c else '', f"{c['teff_range'][1]:.0f}" if c else '',
                               f"{c['ebv']:.2f}" if c else '', (c['quality'].replace(',', ';') if c else '')]
                        # v5.17.1: the type the CMD suggests (catalogue B-V minus the field E(B-V), dwarfs)
                        try:
                            bvc = float(st_.get('B_mag')) - float(st_.get('V_mag'))
                        except (TypeError, ValueError):
                            bvc = np.nan
                        ct = sc.cmd_type(bvc, ebv, tpl) if ebv is not None else None
                        dl = (np.log10(c['teff'] / ct['teff']) if (c and ct and np.isfinite(ct['teff'])) else np.nan)
                        row += [f"{ct['bv0']:.3f}" if ct else '', (ct['sp'] + (' (edge)' if ct['edge'] else '')) if ct else '',
                                f"{ct['teff']:.0f}" if ct and np.isfinite(ct['teff']) else '', f(dl)]
                        fs.write(",".join(row) + "\n")
                        for l_, fl, b_ in zip(o['lam'], o['flux'], o['blend']):
                            if 370 <= l_ <= 800 and np.isfinite(fl):
                                fp.write(f"{cid},{l_:.2f},{fl:.1f},{int(bool(b_))}\n")
                msg = f"All stars: {len(idx)} spectra written to {summ} and {spec_p}" + (
                    " (classified)" if tpl is not None else (" (classification not possible: response)" if classify else ""))
            except Exception as e:
                msg = f"All stars: failed - {e}"
            self._say(msg)
            try:
                self.win.after(0, lambda: self.b_all.state(['!disabled']))
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _version():
        try:
            from python.version import __version__
            return __version__
        except Exception:
            return ''

    # ------------------------------------------------------------------ classification
    def _classify(self):
        """Response from catalogued field stars of this frame, then the Pickles template fit."""
        if self.res is None:
            return
        res = self.res
        good = [sd for sd, o in res['orders'].items() if o['status'] == 'ok' and not o.get('saturated')]
        if not good:
            messagebox.showinfo("Classify", "No unsaturated first order with enough signal for this star.", parent=self.win)
            return
        side = max(good, key=lambda q: res['orders'][q]['snr'])
        wcs = self.meta.get('wcs')
        getf = self.meta.get('field_stars')
        if wcs is None or getf is None:
            messagebox.showinfo("Classify", "Classification needs a plate-solved frame (WCS) and the reference "
                                "catalogue of the field (for the instrument response).", parent=self.win)
            return
        allcls = self.v_allcls.get()
        try:
            ebv = self._ebv()
        except ValueError as e:
            messagebox.showerror("Classify", f"E(B-V) field: {e}", parent=self.win)
            return
        self.info.set(self.info.get().split("\nClassify")[0] + "\nClassify: loading templates ...")
        gen = self._gen

        def say(msg):
            try:
                self.win.after(0, lambda: self.info.set(self.info.get().split("\nClassify")[0] + "\nClassify: " + msg))
            except Exception:
                pass

        def work():
            from python import spectral_class as sc
            try:
                folder = self.pickles_dir
                if not sc.find_library(folder):
                    from python import local_catalogs as lc
                    folder = (lc.get_config() or {}).get('root') or ''
                tpl = sc.load_templates(folder)
                key = (self.meta.get('file'), side, round(res['k'], 2), bool(res.get('deblended')), ebv)
                if key not in _RESPONSE_CACHE and res.get('deblended') and self.fm is not None:
                    say("instrument response from deblended isolated field stars ...")      # v5.17
                    fm = self.fm
                    spec = []
                    for i in fm.isolated_with_colour():
                        e = fm.extract(i)
                        # v5.28: wavelength with the Balmer-refined dispersion res['k'] (as the target and the
                        # non-deblended path); before the Settings value fm.k
                        spec.append((e['s'] / res['k'], e['flux'],
                                     float(fm.stars[i]['B_mag']) - float(fm.stars[i]['V_mag'])))
                    lr, n = sc.response(spec, tpl, ebv=ebv or 0.0)
                    if lr is not None:
                        _RESPONSE_CACHE[key] = (lr, n)
                if key not in _RESPONSE_CACHE:
                    say("reading the field stars ...")
                    stars = getf() or []
                    spec = sc.field_spectra(self.data, wcs, stars, res['k'], res['angle'], side=side,
                                            exclude_xy=(res['x0'], res['y0']), saturation=self.sat, progress=say)
                    lr, n = sc.response([(l, f, bv) for l, f, bv, _ in spec], tpl, ebv=ebv or 0.0)
                    if lr is None:
                        raise RuntimeError(f"only {n} usable field star spectra for the instrument response (need 3)")
                    _RESPONSE_CACHE[key] = (lr, n)
                lr, n = _RESPONSE_CACHE[key]
                o = res['orders'][side]
                c = sc.classify(o['lam'], o['flux'], self.meta.get('bv'), lr, tpl,
                                classes=('V', 'IV', 'III', 'II', 'I') if allcls else ('V', 'IV', 'III'), snr=o['snr'],
                                ebv=ebv, blend=o.get('blend'))                      # v5.17.2: per-star fit mask
                for note in (crowd_note(res.get('contam_med')) if res.get('deblended') else None,
                             NO_EBV_NOTE if ebv is None else None):
                    if note:
                        c['quality'] = (c['quality'] + '; ' if c['quality'] != 'ok' else '') + note
                c['side'], c['n_resp'] = side, n
                c['cmd'] = sc.cmd_type(self.meta.get('bv'), ebv, tpl) if ebv is not None else None
                err = None
            except Exception as e:
                c, err = None, e
            try:
                self.win.after(0, lambda: self._classified(c, err) if gen == self._gen else None)   # v5.29
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()

    def _ebv(self):
        """Field E(B-V) from the entry (None if empty); remembered for this frame."""
        v = parse_ebv(self.v_ebv.get())
        if v is None:
            _FIELD_EBV.pop(self.meta.get('file'), None)
        else:
            _FIELD_EBV[self.meta.get('file')] = v
        return v

    def _classified(self, c, err):
        if err is not None:
            self.info.set(self.info.get().split("\nClassify")[0] + f"\nClassify: not possible - {err}")
            return
        self.cls = c
        self.meta['classification'] = (f"{c['sp']} (Pickles 1998), Teff ~{c['teff']:.0f} K "
                                       f"({c['teff_range'][0]:.0f}-{c['teff_range'][1]:.0f}), E(B-V) {c['ebv']:.2f} "
                                       f"({c['ebv_source']}), m={c['side']:+d}, response from {c['n_resp']} field stars; {c['quality']}")
        self._draw()

    # ------------------------------------------------------------------ saving
    def _default_name(self, ext):
        base = os.path.splitext(os.path.basename(self.meta.get('file', 'frame')))[0]
        name = self.meta.get('catalogue_id') or f"x{self.res['x0']:.0f}_y{self.res['y0']:.0f}"
        name = "".join(ch if ch.isalnum() or ch in '+-_.' else '_' for ch in name)
        return f"spectrum_{base}_{name}.{ext}"

    def _save_png(self):
        if self.res is None:
            return
        p = filedialog.asksaveasfilename(parent=self.win, initialdir=self.out_dir or os.getcwd(),
                                         initialfile=self._default_name('png'), defaultextension='.png',
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if p:
            self.fig.savefig(p, dpi=150)
            self.info.set(self.info.get().split("\nSaved")[0] + f"\nSaved picture: {p}")

    def _save_csv(self):
        if self.res is None:
            return
        p = filedialog.asksaveasfilename(parent=self.win, initialdir=self.out_dir or os.getcwd(),
                                         initialfile=self._default_name('csv'), defaultextension='.csv',
                                         filetypes=[("CSV", "*.csv")])
        if p:
            m = {k: v for k, v in self.meta.items() if k not in ('wcs', 'identify', 'field_stars')}
            m['star'] = m.get('catalogue_id') or 'star'
            sp.write_csv(p, self.res, m)
            self.info.set(self.info.get().split("\nSaved")[0] + f"\nSaved data: {p}")
