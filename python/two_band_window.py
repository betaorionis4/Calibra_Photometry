"""
Dialog for the two-band transformation of light curves (v5.8, see two_band.py).
Opened from the Light Curves tab ("Two-band transformation...").
"""
import glob
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np

from python import two_band as tb


class TwoBandWindow(tk.Toplevel):
    def __init__(self, parent, out_dir, setup_name='', target='', obs_code='', first_csv=None, version=''):
        super().__init__(parent)
        self.title("Two-band transformation (target colour per night)")
        self.geometry("980x760")
        self.out_dir, self.setup, self.target, self.version = out_dir, setup_name, target, version
        self.res = None
        self.f1, self.f2 = tk.StringVar(), tk.StringVar()
        self.t1, self.t2 = tk.StringVar(), tk.StringVar()
        self.window = tk.DoubleVar(value=0.5)
        self.obs = tk.StringVar(value=obs_code)
        self.write_aavso = tk.BooleanVar(value=True)
        self.lbl1, self.lbl2 = tk.StringVar(value="T1"), tk.StringVar(value="T2")

        top = ttk.Frame(self, padding=6)
        top.pack(fill='x')
        for row, (lab, var) in enumerate((("Light curve 1 (CSV):", self.f1), ("Light curve 2 (CSV):", self.f2))):
            ttk.Label(top, text=lab).grid(row=row, column=0, sticky='w')
            ttk.Entry(top, textvariable=var, width=95).grid(row=row, column=1, columnspan=4, sticky='we', padx=3)
            ttk.Button(top, text="...", width=3, command=lambda v=var: self._browse(v)).grid(row=row, column=5)
        ttk.Label(top, textvariable=self.lbl1).grid(row=2, column=0, sticky='e')
        ttk.Entry(top, textvariable=self.t1, width=9).grid(row=2, column=1, sticky='w')
        ttk.Label(top, textvariable=self.lbl2).grid(row=2, column=2, sticky='e')
        ttk.Entry(top, textvariable=self.t2, width=9).grid(row=2, column=3, sticky='w')
        ttk.Button(top, text="Coefficients from setup", command=self._load_coeffs).grid(row=2, column=4, sticky='w')
        ttk.Label(top, text="Pairing window (days):").grid(row=3, column=0, sticky='e')
        ttk.Entry(top, textvariable=self.window, width=9).grid(row=3, column=1, sticky='w')
        ttk.Checkbutton(top, text="AAVSO reports (TRANS=YES), observer code:", variable=self.write_aavso).grid(
            row=3, column=2, columnspan=2, sticky='e')
        ttk.Entry(top, textvariable=self.obs, width=9).grid(row=3, column=4, sticky='w')
        ttk.Button(top, text="Transform", command=self.run).grid(row=4, column=0, pady=4, sticky='w')
        self.info = tk.Text(self, height=11, font=("Consolas", 9), wrap='word')
        self.info.pack(fill='x', padx=6)

        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.fig = Figure(figsize=(9, 5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        for v in (self.f1, self.f2):
            v.trace_add('write', lambda *a: self._load_coeffs(quiet=True))
        self._prefill(first_csv)

    # ------------------------------------------------------------------
    def _say(self, text):
        self.info.delete('1.0', 'end')
        self.info.insert('end', text)

    def _browse(self, var):
        p = filedialog.askopenfilename(parent=self, initialdir=self.out_dir, title="Calibrated light curve (CSV)",
                                       filetypes=[("CSV", "*.csv"), ("All", "*.*")])
        if p:
            var.set(p)

    def _prefill(self, first):
        """The last light curve and the newest calibrated light curve of the same target in a
        band that forms a supported pair with it."""
        if not first or not os.path.exists(first):
            self._say("Choose two calibrated light curves of the same target in B+V, V+R or V+I.\n"
                      "Each point is paired with the other band's points within the window (0.5 d = same night).")
            return
        self.f1.set(first)
        try:
            a = tb.read_lc(first)
        except Exception:
            return
        tgt = a['meta'].get('target', self.target).replace(' ', '_')
        best = None
        for p in glob.glob(os.path.join(os.path.dirname(first), f"light_curve_{tgt}*.csv")):
            if os.path.samefile(p, first) or '_2band_' in p or '_relflux' in p or '_rawADU' in p:
                continue
            try:
                b = tb.read_lc(p)
            except Exception:
                continue
            if tb.order_pair(a['band'], b['band']) and b['rows']:
                if best is None or os.path.getmtime(p) > os.path.getmtime(best):
                    best = p
        if best:
            self.f2.set(best)
        self._say(f"Light curve 1: {a['band']}, {len(a['rows'])} points.\n"
                  + (f"Light curve 2 proposed: {os.path.basename(best)}" if best else
                     "No light curve of the same target in a matching band found - choose it with '...'."))

    def _bands(self):
        a, b = tb.read_lc(self.f1.get()), tb.read_lc(self.f2.get())
        return a, b, tb.order_pair(a['band'], b['band'])

    def _load_coeffs(self, quiet=False):
        try:
            a, b, pair = self._bands()
        except Exception as e:
            if not quiet:
                messagebox.showerror("Two-band", str(e), parent=self)
            return
        if not pair:
            if not quiet:
                messagebox.showerror("Two-band", f"Bands {a['band']} + {b['band']}: supported are B+V, V+R, V+I.", parent=self)
            return
        n1, n2, _ = tb.PAIRS[pair]
        self.lbl1.set(f"{n1}:"); self.lbl2.set(f"{n2}:")
        t1, t2, note = tb.coefficients(tb.setup_coefficients(self.setup), pair)
        self.t1.set("" if t1 is None else f"{t1:.4f}")
        self.t2.set("" if t2 is None else f"{t2:.4f}")
        self._say(f"Pair {pair[0]}+{pair[1]}; coefficients from instrument setup '{self.setup}': "
                  + (f"{n1} = {self.t1.get() or '?'}, {n2} = {self.t2.get() or '?'}" + (f"  [{note}]" if note else ""))
                  + ("" if t1 is not None and t2 is not None else
                     "\nMissing coefficients: determine them (Analysis & Calib > Transformation Coefficients) or enter them."))

    # ------------------------------------------------------------------
    def run(self):
        try:
            a, b, pair = self._bands()
            if not pair:
                raise ValueError(f"bands {a['band']} + {b['band']}: supported are B+V, V+R and V+I")
            try:
                T = (float(self.t1.get()), float(self.t2.get()))
            except ValueError:
                raise ValueError("Enter both coefficients (or 'Coefficients from setup').")
            res = tb.solve(a, b, T=T, window=float(self.window.get()))
        except Exception as e:
            messagebox.showerror("Two-band", str(e), parent=self)
            return
        stored = tb.coefficients(tb.setup_coefficients(self.setup), pair)
        res['note'] = f"setup '{self.setup}'" + (f"; {stored[2]}" if stored[2] else "")
        if stored[0] is None or abs(stored[0] - T[0]) > 1e-4 or stored[1] is None or abs(stored[1] - T[1]) > 1e-4:
            res['note'] = "entered by hand"
        self.res = res
        target = a['meta'].get('target') or self.target or 'target'
        files = tb.write(res, self.out_dir, target)
        lines = tb.summary_lines(res) + [""] + [f"Written: {p}" for p in files.values()]
        if self.write_aavso.get():
            lines += self._aavso(res, target)
        self._say("\n".join(lines))
        print("\n".join(lines))
        self._plot(res, target)

    def _aavso(self, res, target):
        from python.time_series import save_aavso_report, date_label
        out = []
        cn = f"{res['pair'][0]}-{res['pair'][1]}"
        for band in res['pair']:
            d = res['bands'][band]
            if not d['rows']:
                continue
            ens = [s for s in d['stars'] if s['role'] == 'ensemble']
            chk = next((s for s in d['stars'] if s['role'] == 'check'), None)
            safe = target.replace(' ', '_')
            p = os.path.join(self.out_dir, f"aavso_{safe}_{band}_2band_{date_label([r['hjd'] for r in d['rows']])}.txt")
            filt = band                     # AAVSO codes B, V, R (= Cousins Rc), I (= Ic)
            n1, n2, _ = tb.PAIRS[res['pair']]
            save_aavso_report(d['rows'], p, target, filt, self.obs.get() or "na",
                              comp_name="ENSEMBLE" if len(ens) > 1 else (ens[0]['name'] if ens else "na"),
                              comp_mag="na" if len(ens) != 1 else ens[0]['mag_used'],
                              check_name=chk['name'] if chk else "na", check_mag=chk['mag_used'] if chk else "na",
                              trans="YES", software_version=self.version,
                              comments=f"RefCat: {d['meta'].get('reference_catalogue', 'na')} | two-band transformation "
                                       f"{cn} ({n1}={res['T'][0]:+.3f} {n2}={res['T'][1]:+.3f})",
                              notes=f"Ensemble of {len(ens)}- " + " ".join(s['name'] for s in ens)
                                    + f" | target {cn} from the same night",
                              chart=d['meta'].get('chart', 'na'))
            out.append(f"AAVSO report: {p}")
        return out

    def _plot(self, res, target):
        self.fig.clear()
        p = res['pair']
        cn = f"{p[0]}-{p[1]}"
        ax = self.fig.add_subplot(211)
        ax2 = self.fig.add_subplot(212, sharex=ax)
        cols = {p[0]: '#1f5fbf', p[1]: '#c0392b'}
        t0 = None
        for band in p:
            rows = res['bands'][band]['rows']
            if not rows:
                continue
            t = np.array([r['hjd'] for r in rows])
            t0 = t0 if t0 is not None else np.floor(t.min())
            ax.errorbar(t - t0, [r['mag'] for r in rows], yerr=[r['mag_err'] for r in rows], fmt='o', ms=3,
                        color=cols[band], label=f"{band} transformed")
            ax.plot(t - t0, [r['mag_untransformed'] for r in rows], '.', ms=3, color=cols[band], alpha=0.35,
                    label=f"{band} untransformed")
            ax2.errorbar(t - t0, [r[cn] for r in rows], yerr=[r['colour_err'] for r in rows], fmt='o', ms=3,
                         color=cols[band], alpha=0.7, label=f"from {band} points")
        ax.invert_yaxis()
        ax.set_ylabel("mag")
        ax.set_title(f"{target}: two-band transformation {cn}", fontsize=10)
        ax.legend(fontsize=7, ncol=2)
        ax.grid(alpha=0.3)
        ax2.set_ylabel(f"{cn} (target)")
        ax2.set_xlabel(f"HJD - {t0:.0f}" if t0 is not None else "HJD")
        ax2.grid(alpha=0.3)
        ax2.legend(fontsize=7)
        self.fig.tight_layout()
        self.canvas.draw_idle()
        try:
            from python.time_series import date_label
            rows = [r for b in p for r in res['bands'][b]['rows']]
            self.fig.savefig(os.path.join(self.out_dir, f"plot_{target.replace(' ', '_')}_{p[0]}{p[1]}_2band_"
                                                        f"{date_label([r['hjd'] for r in rows])}.png"), dpi=120)
        except Exception:
            pass
