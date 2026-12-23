"""
'AAVSO Data' tab (v5.2): observations downloaded from the AAVSO International Database -
open, select (star, bands, observers, time range), plot (time or phase) together with
own Calibra light curves, send to Period Analysis, save the selection as CSV.

build(parent, root, vars_dict, hooks) with hooks:
  'to_period_analysis'(sets, subtract_mean) - add data sets to the Period Analysis tab
  'resolve'(name) -> SkyCoord                - star name -> position (local GCVS list, SIMBAD, VSX)
"""
import os
import re
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np

from python import aavso_data as ad
from python import paths

_OBS_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
               '#bcbd22', '#17becf']


def _own_band(path):
    """v5.29: AAVSO band code of a Calibra light-curve CSV from its 'filter=' comment line ('' if none)."""
    try:
        with open(path, encoding='utf-8', errors='replace') as f:
            for _ in range(5):
                line = f.readline()
                if not line.startswith('#'):
                    break
                m = re.search(r'(?:^#|,)\s*filter=([^,]*)', line)
                if m and m.group(1).strip():
                    b = re.sub(r'(?i)mag$', '', m.group(1).strip()) or m.group(1).strip()   # 'Vmag' -> 'V'
                    return ad.band_code(b)
    except OSError:
        pass
    return ''


def build(parent, root, vars_dict, hooks):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    box = tk.Frame(parent, bg="white")
    box.pack(fill="both", expand=True, padx=20, pady=10)
    tk.Label(box, text="AAVSO Data", font=("Segoe UI", 16, "bold"), fg="#1a3a5f", bg="white").pack(anchor="w")
    tk.Label(box, bg="white", fg="#444", font=("Segoe UI", 9), justify="left", wraplength=900,
             text="Observations downloaded from the AAVSO International Database (aavso.org -> Data -> Download "
                  "data): choose the star, bands, observers and time range, plot them together with your own Calibra "
                  "light curves, send them to Period Analysis or save the selection. The database gives JD; with the "
                  "star's position Calibra converts it to HJD like its own light curves.").pack(anchor="w", pady=(0, 6))

    def V(key, default, kind=str):
        if key in vars_dict:
            return vars_dict[key][0]
        v = {bool: tk.BooleanVar, int: tk.IntVar, str: tk.StringVar}.get(kind, tk.DoubleVar)(value=default)
        vars_dict[key] = (v, kind)
        return v

    st = {'files': [], 'obs': [], 'summary': {}, 'own': [], 'sel': []}
    files_var = V("aid_files", "")                     # ';'-separated, reloaded at the next start
    own_var = V("aid_own_files", "")
    target_var = V("aid_target", "")
    ra_var = V("aid_ra", ""); dec_var = V("aid_dec", "")
    hjd_var = V("aid_hjd", True, bool)
    jd0_var = V("aid_jd_from", ""); jd1_var = V("aid_jd_to", "")
    upper_var = V("aid_show_upper", False, bool)
    xmode_var = V("aid_x", "time")
    period_var = V("aid_period", ""); epoch_var = V("aid_epoch", "")
    color_var = V("aid_color_by", "observer")
    split_var = V("aid_split", "observer_band")
    status_var = tk.StringVar(value="Open one or more AAVSO download files (CSV).")

    def obs_code():
        try:
            c = vars_dict["aavso_obs_code"][0].get().strip().upper()
        except (KeyError, tk.TclError):
            c = ""
        return "" if c in ("", "XXXX") else c

    # ------------------------------------------------------------------ 1. files
    f1 = tk.LabelFrame(box, text="1. Files", bg="white", font=("Segoe UI", 10, "bold"), fg="#1a3a5f")
    f1.pack(fill="x", pady=4)
    r1 = tk.Frame(f1, bg="white"); r1.pack(fill="x", padx=8, pady=4)
    files_lb = tk.Listbox(f1, height=3, font=("Consolas", 9), activestyle="none")
    files_lb.pack(fill="x", padx=8, pady=(0, 4))

    def default_dir():
        for d in (os.path.join(paths.USER_DIR or "", "input", "observations_AAVSO"),
                  os.path.join(paths.USER_DIR or "", "input"), paths.USER_DIR or "."):
            if d and os.path.isdir(d):
                return d
        return "."

    def load(paths_, add=True):
        new = [p for p in paths_ if p not in st['files']] if add else list(paths_)
        st['files'] = (st['files'] + new) if add else new
        obs, errors = ad.read_files(st['files'])
        st['obs'] = obs
        st['summary'] = ad.summary(obs)
        files_var.set(";".join(st['files']))
        files_lb.delete(0, tk.END)
        for p in st['files']:
            n = sum(1 for r in obs if r['file'] == p)
            files_lb.insert(tk.END, f"{os.path.basename(p)}   ({n} observations)   {os.path.dirname(p)}")
        names = sorted(st['summary'], key=lambda k: -st['summary'][k]['n'])
        target_cb['values'] = [f"{st['summary'][k]['name']}  ({st['summary'][k]['n']})" for k in names]
        st['keys'] = names
        if names:
            cur = target_var.get()
            pick = next((i for i, k in enumerate(names) if k == ad.target_key(cur)), 0)
            target_cb.current(pick)
            on_target()
        else:
            refresh_lists(); redraw()
        if errors:
            messagebox.showwarning("AAVSO Data", "Some files could not be read:\n" + "\n".join(errors))
        status_var.set(f"{len(obs)} observations of {len(names)} star(s) in {len(st['files'])} file(s).")

    def on_open():
        fs = filedialog.askopenfilenames(title="Open AAVSO download file(s)", initialdir=default_dir(),
                                         filetypes=(("CSV", "*.csv"), ("Text", "*.txt"), ("all files", "*.*")))
        if fs:
            load(list(fs))

    def on_clear():
        st.update(files=[], obs=[], summary={}, keys=[])
        files_var.set("")
        files_lb.delete(0, tk.END)
        target_cb['values'] = []; target_cb.set("")
        refresh_lists(); redraw()
        status_var.set("Open one or more AAVSO download files (CSV).")

    ttk.Button(r1, text="Open AAVSO File(s)...", command=on_open).pack(side=tk.LEFT, padx=2)
    ttk.Button(r1, text="Clear", command=on_clear).pack(side=tk.LEFT, padx=2)
    tk.Label(r1, text="  Star:", bg="white").pack(side=tk.LEFT)
    target_cb = ttk.Combobox(r1, state="readonly", width=30)
    target_cb.pack(side=tk.LEFT, padx=2)
    tk.Label(r1, text="  RA:", bg="white").pack(side=tk.LEFT)
    ttk.Entry(r1, textvariable=ra_var, width=12).pack(side=tk.LEFT)
    tk.Label(r1, text="Dec:", bg="white").pack(side=tk.LEFT, padx=(4, 0))
    ttk.Entry(r1, textvariable=dec_var, width=12).pack(side=tk.LEFT)

    def position():
        """(ra_deg, dec_deg) of the star or (None, None)."""
        if not hjd_var.get():
            return None, None
        ra_t, dec_t = ra_var.get().strip(), dec_var.get().strip()
        if not ra_t or not dec_t:
            return None, None
        try:
            from python.field_variables import parse_coordinates
            return parse_coordinates(ra_t, dec_t)
        except Exception:
            return None, None

    def on_resolve(quiet=False, draw=True):
        k = current_key()
        if not k:
            return
        name = st['summary'][k]['name']
        try:
            c = hooks['resolve'](name)
        except Exception as e:
            if not quiet:
                messagebox.showwarning("AAVSO Data", f"'{name}' could not be resolved ({e}).\n"
                                       "Enter RA/Dec (hh:mm:ss / +dd:mm:ss or degrees) for HJD.")
            status_var.set(f"'{name}': position unknown - times stay JD until RA/Dec are entered.")
            return
        ra_var.set(c.ra.to_string(unit='hour', sep=':', precision=1, pad=True))
        dec_var.set(c.dec.to_string(unit='deg', sep=':', precision=0, alwayssign=True, pad=True))
        if draw:
            redraw()

    ttk.Button(r1, text="Look up", command=on_resolve).pack(side=tk.LEFT, padx=2)
    ttk.Checkbutton(r1, text="HJD", variable=hjd_var, command=lambda: redraw()).pack(side=tk.LEFT, padx=4)

    # ------------------------------------------------------------------ 2. selection
    f2 = tk.LabelFrame(box, text="2. Selection", bg="white", font=("Segoe UI", 10, "bold"), fg="#1a3a5f")
    f2.pack(fill="x", pady=4)
    r2 = tk.Frame(f2, bg="white"); r2.pack(fill="x", padx=8, pady=4)
    bands_f = tk.Frame(r2, bg="white"); bands_f.pack(side=tk.LEFT, anchor="n", padx=(0, 20))
    tk.Label(bands_f, text="Bands:", bg="white", font=("Segoe UI", 9, "bold")).pack(anchor="w")
    bands_inner = tk.Frame(bands_f, bg="white"); bands_inner.pack(anchor="w")
    band_vars = {}
    obs_f = tk.Frame(r2, bg="white"); obs_f.pack(side=tk.LEFT, anchor="n", padx=(0, 20))
    tk.Label(obs_f, text="Observers (Ctrl/Shift-click):", bg="white", font=("Segoe UI", 9, "bold")).pack(anchor="w")
    obs_lb = tk.Listbox(obs_f, selectmode=tk.EXTENDED, height=7, width=28, font=("Consolas", 9), exportselection=False)
    obs_lb.pack(side=tk.LEFT)
    obs_sb = ttk.Scrollbar(obs_f, orient="vertical", command=obs_lb.yview); obs_sb.pack(side=tk.LEFT, fill="y")
    obs_lb.config(yscrollcommand=obs_sb.set)
    obs_btns = tk.Frame(obs_f, bg="white"); obs_btns.pack(side=tk.LEFT, anchor="n", padx=4)
    opt_f = tk.Frame(r2, bg="white"); opt_f.pack(side=tk.LEFT, anchor="n")

    def current_key():
        i = target_cb.current()
        keys = st.get('keys') or []
        return keys[i] if 0 <= i < len(keys) else None

    def obs_codes_in_list():
        return [obs_lb.get(i).split()[0].lstrip('*') for i in range(obs_lb.size())]

    def refresh_lists():
        for w in bands_inner.winfo_children():
            w.destroy()
        band_vars.clear()
        obs_lb.delete(0, tk.END)
        k = current_key()
        if not k:
            return
        s = st['summary'][k]
        for j, (code, n) in enumerate(sorted(s['bands'].items(), key=lambda kv: -kv[1])):
            band_vars[code] = tk.BooleanVar(value=(code == max(s['bands'], key=s['bands'].get)))
            ttk.Checkbutton(bands_inner, text=f"{code} ({n})", variable=band_vars[code],
                            command=lambda: redraw()).grid(row=j // 3, column=j % 3, sticky="w", padx=(0, 8))
        me = obs_code()
        for code, n in sorted(s['observers'].items(), key=lambda kv: -kv[1]):
            obs_lb.insert(tk.END, f"{'*' if code == me else ' '}{code:<6} {n:>6}" + ("  (you)" if code == me else ""))
        obs_lb.select_set(0, tk.END)

    def on_target(*_):
        k = current_key()
        if not k:
            return
        target_var.set(st['summary'][k]['name'])
        refresh_lists()
        if not (ra_var.get().strip() and dec_var.get().strip()) or getattr(on_target, 'last', None) != k:
            ra_var.set(""); dec_var.set("")
            if not st.get('restoring'):             # v5.29: restore() resolves in the background if needed
                on_resolve(quiet=True, draw=False)      # v5.29: drawn once below
        on_target.last = k
        redraw()

    target_cb.bind("<<ComboboxSelected>>", on_target)
    obs_lb.bind("<<ListboxSelect>>", lambda e: redraw())

    def sel_obs(which):
        obs_lb.select_clear(0, tk.END)
        codes = obs_codes_in_list()
        if which == "all":
            obs_lb.select_set(0, tk.END)
        elif which == "mine":
            me = obs_code()
            for i, c in enumerate(codes):
                if c == me:
                    obs_lb.select_set(i)
            if not me:
                messagebox.showinfo("AAVSO Data", "Enter your AAVSO observer code in Settings first.")
        elif which == "others":
            me = obs_code()
            for i, c in enumerate(codes):
                if c != me:
                    obs_lb.select_set(i)
        redraw()

    for txt, w in (("All", "all"), ("None", "none"), ("Only mine", "mine"), ("All but mine", "others")):
        ttk.Button(obs_btns, text=txt, width=12, command=lambda w=w: sel_obs(w)).pack(pady=1)

    tk.Label(opt_f, text="JD from:", bg="white").grid(row=0, column=0, sticky="e")
    ttk.Entry(opt_f, textvariable=jd0_var, width=12).grid(row=0, column=1, sticky="w")
    tk.Label(opt_f, text="to:", bg="white").grid(row=0, column=2, sticky="e", padx=(4, 0))
    ttk.Entry(opt_f, textvariable=jd1_var, width=12).grid(row=0, column=3, sticky="w")
    tk.Label(opt_f, text="(empty = all; also 'last 365' = last 365 days of the data)", bg="white", fg="#666",
             font=("Segoe UI", 8)).grid(row=1, column=0, columnspan=4, sticky="w")
    ttk.Checkbutton(opt_f, text="show upper limits ('fainter than')", variable=upper_var,
                    command=lambda: redraw()).grid(row=2, column=0, columnspan=4, sticky="w", pady=(4, 0))
    tk.Label(opt_f, text="Colour by:", bg="white").grid(row=3, column=0, sticky="e", pady=(4, 0))
    cb_col = ttk.Combobox(opt_f, textvariable=color_var, values=["observer", "band"], state="readonly", width=10)
    cb_col.grid(row=3, column=1, sticky="w", pady=(4, 0)); cb_col.bind("<<ComboboxSelected>>", lambda e: redraw())
    tk.Label(opt_f, text="X axis:", bg="white").grid(row=4, column=0, sticky="e", pady=(4, 0))
    xm = tk.Frame(opt_f, bg="white"); xm.grid(row=4, column=1, columnspan=3, sticky="w", pady=(4, 0))
    ttk.Radiobutton(xm, text="time", variable=xmode_var, value="time", command=lambda: redraw()).pack(side=tk.LEFT)
    ttk.Radiobutton(xm, text="phase   P [d]:", variable=xmode_var, value="phase", command=lambda: redraw()).pack(side=tk.LEFT)
    ttk.Entry(xm, textvariable=period_var, width=11).pack(side=tk.LEFT)
    tk.Label(xm, text=" epoch:", bg="white").pack(side=tk.LEFT)
    ttk.Entry(xm, textvariable=epoch_var, width=13).pack(side=tk.LEFT)
    ttk.Button(opt_f, text="Apply", command=lambda: redraw()).grid(row=5, column=0, columnspan=2, sticky="w", pady=(6, 0))

    def jd_limits():
        def f(txt):
            txt = txt.strip()
            return float(txt) if txt else None
        a, b = jd0_var.get().strip().lower(), jd1_var.get().strip().lower()
        k = current_key()
        last = st['summary'][k]['jd1'] if k else None
        if a.startswith('last') and last is not None:
            try:                                     # v5.23: 'last' alone (no number) no longer raises
                return last - float(a.split()[1]), None
            except (IndexError, ValueError):
                return None, None
        try:
            lo, hi = f(a), f(b)
        except ValueError:
            return None, None
        # JD-2400000 / -2450000 short forms. v5.23: values below 20000 are JD-2450000 (e.g. 11150.4;
        # before they became JD 2411150, 1890); 20000-99999 are JD-2400000 (e.g. 61150.4)
        def full(v):
            if v is None or v >= 100000:
                return v
            return v + (2450000 if v < 20000 else 2400000)
        return full(lo), full(hi)

    def selection(upper=None):
        k = current_key()
        if not k:
            return []
        bands = {c for c, v in band_vars.items() if v.get()}
        codes = obs_codes_in_list()
        observers = {codes[i] for i in obs_lb.curselection()}
        lo, hi = jd_limits()
        return ad.select(st['obs'], key=k, bands=bands, observers=observers, jd_min=lo, jd_max=hi,
                         upper=upper_var.get() if upper is None else upper)

    # ------------------------------------------------------------------ 3. own light curves
    f3 = tk.LabelFrame(box, text="3. Compare with own light curves (Calibra CSV)", bg="white",
                       font=("Segoe UI", 10, "bold"), fg="#1a3a5f")
    f3.pack(fill="x", pady=4)
    r3 = tk.Frame(f3, bg="white"); r3.pack(fill="x", padx=8, pady=4)
    own_lb = tk.Listbox(f3, height=2, font=("Consolas", 9), activestyle="none")
    own_lb.pack(fill="x", padx=8, pady=(0, 4))
    own_shift_var = V("aid_own_shift", False, bool)

    def load_own(paths_):
        from python import period_analysis as pam
        errs = []
        for p in paths_:
            if any(o['path'] == p for o in st['own']):
                continue
            try:
                lc = pam.read_light_curve(p)
                t, y, e = pam.extract_series(lc, 'mag' if 'mag' in lc['columns'] else lc['value_col'], 'auto')
                st['own'].append({'path': p, 'name': lc['name'], 't': t, 'y': y, 'e': e,
                                  'time_col': lc['time_col'], 'value_col': lc['value_col'],
                                  'band': _own_band(p)})
            except Exception as ex:
                errs.append(f"{os.path.basename(p)}: {ex}")
        own_var.set(";".join(o['path'] for o in st['own']))
        own_lb.delete(0, tk.END)
        for o in st['own']:
            own_lb.insert(tk.END, f"{o['name']}   ({o['t'].size} points, {o['time_col']}, {o['value_col']}"
                                  + (f", band {o['band']}" if o.get('band') else "") + ")")
        if errs:
            messagebox.showwarning("AAVSO Data", "Not readable:\n" + "\n".join(errs))
        redraw()

    def on_own():
        fs = filedialog.askopenfilenames(title="Own light curve(s) (Calibra CSV)", initialdir=paths.output(),
                                         filetypes=(("CSV", "*.csv"), ("all files", "*.*")))
        if fs:
            load_own(list(fs))

    def on_own_clear():
        st['own'] = []; own_var.set(""); own_lb.delete(0, tk.END); redraw()

    ttk.Button(r3, text="Add Own Light Curve(s)...", command=on_own).pack(side=tk.LEFT, padx=2)
    ttk.Button(r3, text="Remove All", command=on_own_clear).pack(side=tk.LEFT, padx=2)
    ttk.Checkbutton(r3, text="shift own data to the AAVSO median of the same nights (zero-point comparison)",
                    variable=own_shift_var, command=lambda: redraw()).pack(side=tk.LEFT, padx=10)
    own_info_var = tk.StringVar(value="")
    tk.Label(f3, textvariable=own_info_var, bg="white", fg="#1a3a5f", font=("Segoe UI", 9), justify="left",
             wraplength=900).pack(anchor="w", padx=8, pady=(0, 4))

    # ------------------------------------------------------------------ plot
    f4 = tk.LabelFrame(box, text="Light curve", bg="white", font=("Segoe UI", 10, "bold"), fg="#1a3a5f")
    f4.pack(fill="both", expand=True, pady=4)
    fig = Figure(figsize=(9, 4.6), dpi=100)
    ax = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, master=f4)
    canvas.get_tk_widget().pack(fill="both", expand=True)
    tb_f = tk.Frame(f4, bg="white"); tb_f.pack(fill="x")
    NavigationToolbar2Tk(canvas, tb_f).update()

    def phase_of(t, e0=None):
        '''Phase of the times t. Epoch: the Epoch field, else e0 (v5.28: ONE default epoch for the whole
        plot - the earliest time of all data shown; before min(t) of each observer group, so every
        observer was folded with its own epoch), else min(t).'''
        try:
            P = float(period_var.get())
            E = float(epoch_var.get()) if epoch_var.get().strip() else (float(e0) if e0 is not None else float(np.min(t)))
        except ValueError:
            return None
        if P <= 0:
            return None
        return np.mod((t - E) / P, 1.0)

    def redraw():
        if st.get('hold'):              # v5.29: restore() draws once at the end (was three times)
            return
        ax.clear()
        rows = selection()
        st['sel'] = rows
        ra, dec = position()
        k = current_key()
        info = ""
        if rows:
            t, kind = ad.times(rows, ra, dec)
        else:
            t, kind = np.array([]), ('HJD' if ra is not None else 'JD')
        use_phase = xmode_var.get() == "phase"
        t_all = [t] + [o['t'] for o in st['own'] if o['t'].size]
        e0 = min(float(np.min(x_)) for x_ in t_all if x_.size) if any(x_.size for x_ in t_all) else None
        ph = phase_of(t, e0) if (use_phase and t.size) else None
        if use_phase and ph is None and t.size:
            status_var.set("Phase plot: enter the period P in days (epoch optional).")
        t0 = 2400000.0
        def X(tt):
            if use_phase and ph is not None:
                return phase_of(tt, e0)
            return tt - t0
        me = obs_code()
        by = color_var.get()
        groups = {}
        for i, r in enumerate(rows):
            groups.setdefault(r['observer'] if by == 'observer' else r['code'], []).append(i)
        order = sorted(groups, key=lambda g: -len(groups[g]))
        for j, g in enumerate(order):
            ii = np.array(groups[g])
            col = 'black' if (by == 'observer' and g == me) else _OBS_COLORS[j % len(_OBS_COLORS)]
            up = np.array([rows[i]['upper'] for i in ii], bool)
            mag = np.array([rows[i]['mag'] for i in ii])
            xx = X(t[ii])
            lbl = f"{g} ({len(ii)})" + (" - you" if (by == 'observer' and g == me) else "")
            if np.any(~up):
                ax.plot(xx[~up], mag[~up], '.', ms=3 if len(rows) > 3000 else 4, color=col,
                        label=lbl if j < 12 else None, alpha=0.8)
            if np.any(up):
                ax.plot(xx[up], mag[up], 'v', ms=4, color=col, alpha=0.5, mfc='none')
        # own light curves
        own_lines = []
        for m, o in enumerate(st['own']):
            tt, yy = o['t'], o['y'].copy()
            if tt.size == 0:
                continue
            shift = 0.0
            # v5.29 (D-R9): compared only with AAVSO points of the band of the own curve (from the
            # 'filter=' line of the Calibra CSV); before, all selected bands were mixed (e.g. B against own V)
            ob = o.get('band')
            good = np.array([(not r['upper']) and (not ob or r['code'] == ob) for r in rows], bool)
            sel_bands = {r['code'] for r in rows if not r['upper']}
            if rows and not ob and len(sel_bands) > 1:
                own_lines.append(f"{o['name']}: band of the own curve unknown and several bands selected - "
                                 f"no shift computed (select one band).")
            elif rows and not good.any():
                own_lines.append(f"{o['name']}: no AAVSO point in band {ob} selected - no shift computed.")
            elif rows:
                # v5.23: a JD day starts at 12 UT, so floor(JD) keeps a European (or American) night
                # together; floor(JD - 0.5) split every night at 0 UT
                nights_own = np.floor(tt)
                nights_a = np.floor(t[good])
                ma = np.array([r['mag'] for r in rows])[good]
                common = np.intersect1d(np.unique(nights_own), np.unique(nights_a))
                if common.size:
                    d = [np.median(ma[nights_a == n]) - np.median(yy[nights_own == n]) for n in common]
                    shift = float(np.median(d))
                    own_lines.append(f"{o['name']}: {common.size} night(s) also in the AAVSO selection"
                                     + (f" (band {ob})" if ob else "") + " - AAVSO "
                                     f"median - own median = {shift:+.3f} mag"
                                     + (" (applied)" if own_shift_var.get() else ""))
                else:
                    own_lines.append(f"{o['name']}: no night in common with the AAVSO selection.")
            if own_shift_var.get():
                yy = yy + shift
            ax.plot(X(tt), yy, '*', ms=6, color=['red', 'darkred', 'magenta', 'crimson'][m % 4],
                    mec='k', mew=0.3, label=f"own: {o['name']} ({tt.size})", zorder=5)
        own_info_var.set("\n".join(own_lines))
        if rows or st['own']:
            ax.invert_yaxis()
            ax.set_ylabel("magnitude")
            ax.set_xlabel("phase" if (use_phase and ph is not None) else f"{kind} - 2400000")
            name = st['summary'][k]['name'] if k else ""
            bands = ", ".join(sorted({r['code'] for r in rows}))
            ax.set_title(f"{name}  {bands}  (AAVSO International Database)", fontsize=10)
            ax.legend(fontsize=7, loc='best', markerscale=2, ncol=2)
            ax.grid(alpha=0.3)
            if rows:
                span = (t.max() - t.min()) if t.size else 0
                info = (f"{len(rows)} observations selected ({sum(r['upper'] for r in rows)} upper limits), "
                        f"{len({r['observer'] for r in rows})} observer(s), span {span:.1f} d, time {kind}")
                if kind == 'JD' and hjd_var.get():
                    info += " - enter RA/Dec (or 'Look up') for HJD"
                status_var.set(info)
        else:
            ax.text(0.5, 0.5, "No data selected", ha='center', va='center', transform=ax.transAxes, color='#888')
        fig.tight_layout()
        canvas.draw_idle()

    # ------------------------------------------------------------------ actions
    f5 = tk.Frame(box, bg="white"); f5.pack(fill="x", pady=4)

    def on_to_pa():
        rows = selection(upper=False)
        if len(rows) < 5:
            messagebox.showinfo("AAVSO Data", "Select at least 5 observations (no upper limits).")
            return
        ra, dec = position()
        if ra is None and not messagebox.askyesno(
                "AAVSO Data", "The star's position is not known, so the times stay JD (not HJD).\n"
                "Calibra's own light curves use HJD (difference up to +-8 min).\n\nSend with JD anyway?"):
            return
        k = current_key()
        sets = ad.to_light_curve_sets(rows, split_var.get(), ra, dec, name=st['summary'][k]['name'])
        hooks['to_period_analysis'](sets, split_var.get() != 'none')
        status_var.set(f"{len(sets)} data set(s) with {len(rows)} observations sent to Period Analysis.")

    def on_save():
        rows = selection()
        if not rows:
            messagebox.showinfo("AAVSO Data", "Nothing selected.")
            return
        k = current_key()
        name = st['summary'][k]['name'].replace(' ', '_')
        os.makedirs(paths.output(), exist_ok=True)
        p = filedialog.asksaveasfilename(title="Save selection", initialdir=paths.output(),
                                         initialfile=f"AAVSO_{name}_selection.csv", defaultextension=".csv",
                                         filetypes=(("CSV", "*.csv"),))
        if not p:
            return
        ra, dec = position()
        n = ad.write_csv(rows, p, ra, dec)
        status_var.set(f"{n} observations saved: {p}")

    tk.Button(f5, text="Send to Period Analysis", command=on_to_pa, bg="#00796b", fg="white",
              font=("Arial", 10, "bold"), padx=10).pack(side=tk.LEFT, padx=4)
    tk.Label(f5, text="as", bg="white").pack(side=tk.LEFT)
    ttk.Combobox(f5, textvariable=split_var, state="readonly", width=14,
                 values=["observer_band", "band", "none"]).pack(side=tk.LEFT, padx=2)
    tk.Label(f5, text="(one data set per observer and band: offsets between observers are removed with "
                      "'subtract the mean of each file')", bg="white", fg="#666", font=("Segoe UI", 8)).pack(side=tk.LEFT)
    ttk.Button(f5, text="Save Selection as CSV...", command=on_save).pack(side=tk.RIGHT, padx=4)
    tk.Label(box, textvariable=status_var, bg="white", fg="#1a3a5f", font=("Segoe UI", 9, "bold"),
             anchor="w", justify="left", wraplength=900).pack(fill="x", pady=(2, 6))

    # ------------------------------------------------------------------ restore last files
    def restore():
        # v5.29: cloud-only OneDrive files are not opened at start (that downloaded them on the GUI thread);
        # they stay in the session and are loaded with the next restore once they are on this disk
        saved_files, saved_own = files_var.get(), own_var.get()
        all_fs = [p for p in saved_files.split(";") if p and os.path.exists(p)]
        all_own = [p for p in saved_own.split(";") if p and os.path.exists(p)]
        fs = [p for p in all_fs if not paths.is_cloud_only(p)]
        own = [p for p in all_own if not paths.is_cloud_only(p)]
        skipped = (len(all_fs) - len(fs)) + (len(all_own) - len(own))
        st['hold'] = True
        st['restoring'] = True
        try:
            if fs:
                ra_s, dec_s, tgt = ra_var.get(), dec_var.get(), target_var.get()
                load(fs, add=False)
                if ad.target_key(tgt) == current_key() and ra_s and dec_s:
                    ra_var.set(ra_s); dec_var.set(dec_s)
            if own:
                load_own(own)
        finally:
            st['hold'] = False
            st['restoring'] = False
        redraw()
        if skipped:
            files_var.set(saved_files); own_var.set(saved_own)
            status_var.set(f"{skipped} file(s) of the last session not loaded: OneDrive, not on this disk "
                           f"(open them with 'Open AAVSO File(s)...' / 'Add Own Light Curve(s)...' when needed).")
        k = current_key()
        if k and not (ra_var.get().strip() and dec_var.get().strip()):
            # v5.29: the position is looked up in a worker (possibly online); before on the GUI thread at start
            name = st['summary'][k]['name']

            def work():
                try:
                    c = hooks['resolve'](name)
                except Exception:
                    return

                def apply():
                    if current_key() == k and not (ra_var.get().strip() and dec_var.get().strip()):
                        ra_var.set(c.ra.to_string(unit='hour', sep=':', precision=1, pad=True))
                        dec_var.set(c.dec.to_string(unit='deg', sep=':', precision=0, alwayssign=True, pad=True))
                        redraw()
                try:
                    root.after(0, apply)
                except Exception:
                    pass
            threading.Thread(target=work, daemon=True).start()

    vars_dict['aid_restore'] = restore
    vars_dict['aid_load'] = load
    redraw()
    return {'load': load, 'load_own': load_own, 'selection': selection, 'state': st, 'redraw': redraw}
