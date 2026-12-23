"""
'Cluster CMD' tab (v5.10): colour-magnitude (Hertzsprung-Russell) diagrams of star clusters.
The measurement and calibration live in cluster_cmd.py, the globular-cluster fit in globular_fit.py.

Work flow: frames of two bands -> Measure (worker thread: aperture or PSF photometry, combined per band,
calibrated with the setup's transformation coefficients) -> member selection (Gaia DR3 query, a
Cantat-Gaudin 2020 / Gaia DR2 list or a member file; distance from the centre, error cuts) -> fit:
main-sequence fit (E(B-V), distance; optional PARSEC isochrone age) or the globular-cluster fit
(horizontal branch, red-giant branch, turn-off). The fit runs in a worker thread on copies of the stars;
a newer fit (generation counter) discards older results, and fits are cached per settings (at most 32).
The Gaia check uses the parallax zero point of the member list's Gaia release. (v5.29: docstring.)

build(parent, root, vars_dict, hooks) with hooks:
  'loaded_files'() -> [paths]  - the FITS files loaded in the File Manager
  'band_of'(filter) -> band    - U/B/V/R/I/L or None (Settings filter keywords)
  'resolve'(name) -> SkyCoord  - star/cluster name -> position
  'setup'() -> name            - active instrument setup (transformation coefficients)
"""
import os
import threading
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np

from python import cluster_cmd as cc
from python import paths as _paths

_HDR_CACHE = {}     # v5.29: path -> (mtime, header) of the frame list (refresh_files ran at every start)

BG = "white"
HEAD = ("Segoe UI", 10, "bold")


def _num(text, default=None):
    """v5.29: number of an entry field, a decimal comma accepted; empty -> default (ValueError if None)."""
    t = str(text if text is not None else '').strip().replace(',', '.')
    if not t:
        if default is None:
            raise ValueError("empty field")
        return float(default)
    return float(t)


def build(parent, root, vars_dict, hooks):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

    box = tk.Frame(parent, bg=BG)
    box.pack(fill="both", expand=True, padx=20, pady=10)
    tk.Label(box, text="Cluster CMD (Hertzsprung-Russell diagram)", font=("Segoe UI", 16, "bold"), fg="#1a3a5f",
             bg=BG).pack(anchor="w")
    tk.Label(box, bg=BG, fg="#444", font=("Segoe UI", 9), justify="left", wraplength=980,
             text="Plate-solved frames of a star cluster in two bands (e.g. B and V): Calibra measures every star "
                  "inside the chosen circle, calibrates the magnitudes with the reference catalogue stars of the "
                  "field (zero points and colour coefficients) and plots the colour-magnitude diagram. Cuts and a "
                  "member list (Gaia, from VizieR or a local file) separate the cluster from the field stars."
             ).pack(anchor="w", pady=(0, 6))

    def V(key, default, kind=str):
        if key in vars_dict:
            return vars_dict[key][0]
        v = {bool: tk.BooleanVar, int: tk.IntVar, str: tk.StringVar}.get(kind, tk.DoubleVar)(value=default)
        vars_dict[key] = (v, kind)
        return v

    def setting(key, default):
        try:
            return float(vars_dict[key][0].get())
        except (KeyError, tk.TclError, ValueError):
            return default

    st = {'files': [], 'bands': {}, 'stars': [], 'info': None, 'members': [], 'mask': None, 'busy': False,
          'meta': {}, 'fit_on': False, 'fit': None}
    files_var = V("cmd_files", "")                     # ';'-separated, restored at the next start
    name_var = V("cmd_cluster", "")
    ra_var = V("cmd_ra", ""); dec_var = V("cmd_dec", "")
    rad_var = V("cmd_radius", "8.0")
    b1_var = V("cmd_band1", "B"); b2_var = V("cmd_band2", "V")
    cat_var = V("cmd_catalog", "")
    coef_var = V("cmd_coeff_mode", "setup")
    sig_var = V("cmd_detect_sigma", "5.0")
    calerr_var = V("cmd_cal_err", "0.05")
    smallap_var = V("cmd_small_aperture", True, bool); smallfac_var = V("cmd_small_aperture_factor", "1.2")
    method_var = V("cmd_phot_method", "aperture")
    stackeq_var = V("cmd_stack_equal", True, bool)
    joint_var = V("cmd_joint_list", True, bool)          # v5.19: one star list for both bands
    conf_var = V("cmd_confirm_sigma", "")                # v5.19: fainter detections confirmed in both bands
    magband_var = V("cmd_mag_band", "red")
    mmin_var = V("cmd_mag_min", ""); mmax_var = V("cmd_mag_max", "")
    cmin_var = V("cmd_col_min", ""); cmax_var = V("cmd_col_max", "")
    emax_var = V("cmd_err_max", "0.10"); rmax_var = V("cmd_r_max", "")
    rmin_var = V("cmd_r_min", "")                        # v5.18: leave the core out of the diagram
    calr_var = V("cmd_cal_r_min", "")                    # v5.18: calibration stars only beyond this radius
    nosat_var = V("cmd_no_sat", True, bool); noblend_var = V("cmd_no_blend", True, bool)
    memonly_var = V("cmd_members_only", False, bool); pmin_var = V("cmd_prob_min", "0.5")
    showrem_var = V("cmd_show_removed", True, bool); err_bars_var = V("cmd_error_bars", False, bool)
    msrc_var = V("cmd_member_source", "HR23")
    mcl_var = V("cmd_member_cluster", "")
    efit_var = V("cmd_fit_reddening", True, bool); efix_var = V("cmd_ebv_fixed", "")
    seqfile_var = V("cmd_sequence_file", "")
    seqkind_var = V("cmd_sequence_kind", "mean")
    robust_var = V("cmd_fit_robust", True, bool)
    sptlo_var = V("cmd_fit_spt_from", ""); spthi_var = V("cmd_fit_spt_to", "")
    iso_on_var = V("cmd_iso_on", False, bool)           # v5.16: isochrone overlay and age
    iso_fit_var = V("cmd_iso_fit", True, bool); iso_age_var = V("cmd_iso_age", "")
    iso_file_var = V("cmd_iso_file", "")
    iso_mh_var = V("cmd_iso_mh", "0.0 (solar)")
    fitkind_var = V("cmd_fit_kind", "ms")                # v5.19: 'ms' main sequence, 'gc' globular cluster
    gcfeh_var = V("cmd_gc_feh", ""); gcvhb_var = V("cmd_gc_vhb", "")          # v5.19: fixed [Fe/H], HB level
    status_var = tk.StringVar(value="Add frames (two bands), set the area and press 'Measure and plot'.")

    def log(msg):
        print(msg)

    def ui(fn, *a):
        root.after(0, lambda: fn(*a))

    # ------------------------------------------------------------------ 1. frames
    f1 = tk.LabelFrame(box, text="1. Frames (plate-solved, two or more bands)", bg=BG, font=HEAD, fg="#1a3a5f")
    f1.pack(fill="x", pady=4)
    r1 = tk.Frame(f1, bg=BG); r1.pack(fill="x", padx=8, pady=4)
    lb = tk.Listbox(f1, height=5, font=("Consolas", 9), activestyle="none", selectmode="extended")
    lb.pack(fill="x", padx=8, pady=(0, 4))
    bands_lbl = tk.StringVar(value="")
    tk.Label(f1, textvariable=bands_lbl, bg=BG, fg="#1a3a5f", font=("Segoe UI", 9)).pack(anchor="w", padx=8)

    def band_of_file(p, read_cloud=True):
        """Band of a frame; None for a cloud-only OneDrive file when read_cloud is False (v5.29: not
        downloaded just to show the list; headers are remembered per file and modification time)."""
        try:
            mt = os.path.getmtime(p)
            ent = _HDR_CACHE.get(p)
            if ent and ent[0] == mt:
                h = ent[1]
            else:
                if not read_cloud and _paths.is_cloud_only(p):
                    return None
                from astropy.io import fits
                h = fits.getheader(p)
                if h.get('NAXIS', 0) == 0:
                    h = fits.getheader(p, 1)
                _HDR_CACHE[p] = (mt, h)
            return cc.frame_band(h, hooks.get('band_of'))
        except Exception:
            return '?'

    def refresh_files(read_cloud=False):
        lb.delete(0, 'end')
        st['bands'] = {}
        for p in st['files']:
            b = band_of_file(p, read_cloud)
            cloud = b is None
            b = '?' if cloud else b
            st['bands'][p] = b
            lb.insert('end', f"[{b:>2}]  {os.path.basename(p)}" + ("  (OneDrive, not on this disk - read at Measure)"
                                                                  if cloud else ""))
        st['cloud_files'] = [p for p in st['files'] if st['bands'][p] == '?' and _paths.is_cloud_only(p)]
        files_var.set(';'.join(st['files']))
        have = sorted({b for b in st['bands'].values() if b != '?'}, key=cc.band_sort_key)
        cnt = {b: sum(1 for v in st['bands'].values() if v == b) for b in have}
        bands_lbl.set("Bands: " + (", ".join(f"{b} ({n})" for b, n in cnt.items()) or "-"))
        b1_cb['values'] = have; b2_cb['values'] = have
        if have and (b1_var.get() not in have or b2_var.get() not in have):
            p = cc.default_pair(have)
            if p:
                b1_var.set(p[0]); b2_var.set(p[1])

    def add_files(paths):
        for p in paths:
            if p and p not in st['files']:
                st['files'].append(p)
        refresh_files()

    def browse():
        ps = filedialog.askopenfilenames(parent=root, title="Plate-solved frames of the cluster",
                                         filetypes=[("FITS", "*.fit *.fits *.fts *.FIT *.FITS *.FTS"), ("All", "*.*")])
        add_files(list(ps))

    def from_manager():
        try:
            ps = hooks['loaded_files']()
        except Exception:
            ps = []
        if not ps:
            messagebox.showinfo("Cluster CMD", "No files are loaded in the File Manager.")
            return
        add_files(ps)

    def remove_sel():
        for i in sorted(lb.curselection(), reverse=True):
            del st['files'][i]
        refresh_files()

    def clear():
        st['files'] = []
        refresh_files()

    for t, c in (("Add files...", browse), ("Add files loaded in File Manager", from_manager),
                 ("Remove selected", remove_sel), ("Clear", clear)):
        ttk.Button(r1, text=t, command=c).pack(side="left", padx=(0, 6))

    # ------------------------------------------------------------------ 2. area and photometry
    f2 = tk.LabelFrame(box, text="2. Area and photometry", bg=BG, font=HEAD, fg="#1a3a5f")
    f2.pack(fill="x", pady=4)
    g = tk.Frame(f2, bg=BG); g.pack(fill="x", padx=8, pady=4)

    def lab(row, col, text):
        tk.Label(g, text=text, bg=BG).grid(row=row, column=col, sticky="e", padx=(8, 2), pady=2)

    lab(0, 0, "Cluster:")
    ttk.Entry(g, textvariable=name_var, width=16).grid(row=0, column=1, sticky="w")
    lab(0, 2, "RA:")
    ttk.Entry(g, textvariable=ra_var, width=14).grid(row=0, column=3, sticky="w")
    lab(0, 4, "Dec:")
    ttk.Entry(g, textvariable=dec_var, width=14).grid(row=0, column=5, sticky="w")
    lab(0, 6, "Radius (arcmin):")
    ttk.Entry(g, textvariable=rad_var, width=7).grid(row=0, column=7, sticky="w")
    bt = tk.Frame(g, bg=BG); bt.grid(row=1, column=1, columnspan=8, sticky="w", pady=(2, 4))
    lab(2, 0, "Bands (colour):")
    bb = tk.Frame(g, bg=BG); bb.grid(row=2, column=1, columnspan=3, sticky="w")
    b1_cb = ttk.Combobox(bb, textvariable=b1_var, width=4, state="readonly"); b1_cb.pack(side="left")
    tk.Label(bb, text=" - ", bg=BG).pack(side="left")
    b2_cb = ttk.Combobox(bb, textvariable=b2_var, width=4, state="readonly"); b2_cb.pack(side="left")
    tk.Label(bb, text="  magnitude axis:", bg=BG).pack(side="left")
    ttk.Combobox(bb, textvariable=magband_var, values=["red", "blue"], width=6, state="readonly").pack(side="left")
    lab(2, 4, "Catalogue:")
    cats = ["(Settings)", "ATLAS refcat2", "APASS DR9", "Stetson Standard Fields", "GAIA_DR3",
            "Landolt Standard Star Catalogue", "(none - instrumental)"]
    if not cat_var.get():
        cat_var.set(cats[0])
    ttk.Combobox(g, textvariable=cat_var, values=cats, width=26, state="readonly").grid(row=2, column=5,
                                                                                       columnspan=3, sticky="w")
    lab(3, 0, "Colour coefficients:")
    coef_cb = ttk.Combobox(g, width=34, state="readonly",
                           values=["from the instrument setup", "fitted in this field", "none (zero points only)"])
    coef_cb.grid(row=3, column=1, columnspan=3, sticky="w")
    _cmodes = ['setup', 'field', 'none']
    coef_cb.current(_cmodes.index(coef_var.get()) if coef_var.get() in _cmodes else 0)
    coef_cb.bind("<<ComboboxSelected>>", lambda e: coef_var.set(_cmodes[coef_cb.current()]))
    lab(3, 4, "Detection (sigma):")
    ttk.Entry(g, textvariable=sig_var, width=6).grid(row=3, column=5, sticky="w")
    lab(3, 6, "Calib. stars max error:")
    ce = tk.Frame(g, bg=BG); ce.grid(row=3, column=7, columnspan=3, sticky="w")
    ttk.Entry(ce, textvariable=calerr_var, width=6).pack(side="left")
    tk.Label(ce, text="  only beyond (arcmin):", bg=BG).pack(side="left")      # v5.18
    ttk.Entry(ce, textvariable=calr_var, width=5).pack(side="left", padx=2)
    tk.Label(ce, text="(globular clusters: core out)", bg=BG, fg="#666").pack(side="left")
    lab(4, 0, "Photometry:")
    sa = tk.Frame(g, bg=BG); sa.grid(row=4, column=1, columnspan=7, sticky="w", pady=(2, 0))
    ttk.Radiobutton(sa, text="aperture", value="aperture", variable=method_var).pack(side="left")
    ttk.Radiobutton(sa, text="PSF (globular clusters, dense cores)", value="psf",
                    variable=method_var).pack(side="left", padx=(6, 14))
    ttk.Checkbutton(sa, text="small aperture (crowded fields):", variable=smallap_var).pack(side="left")
    ttk.Entry(sa, textvariable=smallfac_var, width=5).pack(side="left", padx=2)
    tk.Label(sa, text="x FWHM, with aperture correction from isolated stars of each frame", bg=BG).pack(side="left")
    ttk.Checkbutton(g, text="series: frames with the same exposure time are summed (stars detected on the stack, "
                            "signal of all frames weighted)", variable=stackeq_var).grid(
        row=5, column=1, columnspan=7, sticky="w")
    jl = tk.Frame(g, bg=BG); jl.grid(row=6, column=1, columnspan=8, sticky="w")
    ttk.Checkbutton(jl, text="one star list for both bands (every star found in one stack is measured in both)",
                    variable=joint_var).pack(side="left")
    tk.Label(jl, text="   fainter, if found in both stacks, down to (sigma):", bg=BG).pack(side="left")
    ttk.Entry(jl, textvariable=conf_var, width=5).pack(side="left", padx=2)
    tk.Label(jl, text="(e.g. 3; empty = off)", bg=BG, fg="#666").pack(side="left")
    tk.Label(f2, bg=BG, fg="#666", font=("Segoe UI", 8), justify="left", wraplength=980,
             text="PSF: an empirical PSF from isolated stars of each frame is fitted to every star with all "
                  "neighbours subtracted, on a smooth background map, refined from the residual image where the unresolved light of a cluster core rises (v5.19; for globular clusters and dense cores; "
                  "slower, needs >= 5 isolated bright stars per frame, falls back to the aperture otherwise). "
                  "Aperture = 'FWHM factor' x FWHM of each frame (Settings, Camera & Photometry), gain and "
                  "saturation from Settings; the small aperture (1-1.5 FWHM) takes less light from neighbours and "
                  "is better for faint stars. Stars are separated down to ~1.2 FWHM; a star with a neighbour whose "
                  "light reaches the aperture (within aperture + 1.5 FWHM) and that is at most 2.5 mag fainter is a "
                  "'close pair' (not used for the calibration). "
                  "Series: frames of one band with the same exposure time are stacked (WCS-aligned) for the "
                  "detection, every frame is measured at the stack positions and the signal is summed with "
                  "frame weights (noise level; transparency changes corrected), so stars below the single-frame "
                  "limit are measured too. "
                  "One star list (v5.19, with series): the detections of the stacks of both bands are merged and "
                  "every star is measured in both bands - a faint red giant found only in V gets its B magnitude "
                  "(M 2: 30-40 % more stars with B-V errors < 0.2). Fainter detections down to the given sigma are "
                  "added only if both stacks show them (noise rarely coincides; 3 sigma alone gives mostly noise). "
                  "Groups of different exposure times are combined (offset to the deepest, weighted mean). The circle "
                  "should contain enough catalogue stars for the zero points.").pack(
        anchor="w", padx=8)

    def set_centre(ra, dec):
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        c = SkyCoord(ra * u.deg, dec * u.deg)
        ra_var.set(c.ra.to_string(unit=u.hourangle, sep=':', precision=1, pad=True))
        dec_var.set(c.dec.to_string(unit=u.deg, sep=':', precision=0, alwayssign=True, pad=True))

    def centre():
        """(ra, dec) in deg from the entries."""
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        a, d = ra_var.get().strip(), dec_var.get().strip()
        try:
            return float(a), float(d)
        except ValueError:
            c = SkyCoord(a, d, unit=(u.hourangle, u.deg))
            return c.ra.deg, c.dec.deg

    def find_cluster():
        nm = name_var.get().strip()
        if not nm:
            messagebox.showinfo("Cluster CMD", "Enter a cluster name (e.g. NGC 7790, M 67, Berkeley 58).")
            return
        status_var.set(f"Looking up {nm}...")

        def work():
            msg = None
            try:
                info = cc.cluster_info(nm, log=log)
            except Exception as e:
                info, msg = None, str(e)
            if info:
                def done():
                    set_centre(info['ra'], info['dec'])
                    rad_var.set(f"{min(max(2 * info['r50'], 3.0), 30.0):.1f}")
                    mcl_var.set(info['name'])
                    status_var.set(f"{info['name']}" + (f" (= {nm})" if cc.name_key(nm) != cc.name_key(info['name']) else "")
                                   + f": centre from Hunt & Reffert 2023, r50 = {info['r50']:.1f}', "
                                   f"tidal radius {info['rt']:.1f}', distance {info.get('dist_pc', '?')} pc. "
                                   f"Radius set to 2 x r50.")
                ui(done)
                return
            try:
                c = hooks['resolve'](nm)
                ui(lambda: (set_centre(c.ra.deg, c.dec.deg),
                            status_var.set(f"{nm}: position from the name resolver"
                                           + (f" (Hunt & Reffert not reachable: {msg[:80]})" if msg else
                                              " (not in Hunt & Reffert 2023)") + "; set the radius yourself.")))
            except Exception as e:
                # v5.23: e bound as a default - Python deletes 'e' after the except block, so the
                # message (shown later on the GUI thread) raised a NameError and never appeared
                ui(lambda e_=e: status_var.set(f"{nm} not found ({e_}). Enter RA/Dec, or use the image centre."))
        threading.Thread(target=work, daemon=True).start()

    def image_centre():
        if not st['files']:
            messagebox.showinfo("Cluster CMD", "Add frames first.")
            return
        c = cc.image_centre(st['files'][0])
        if c is None:
            messagebox.showerror("Cluster CMD", "The first frame has no WCS (plate-solve it first).")
            return
        set_centre(*c)
        status_var.set("Centre set to the centre of the first frame.")

    ttk.Button(bt, text="Find cluster (centre, radius)", command=find_cluster).pack(side="left", padx=(0, 6))
    ttk.Button(bt, text="Use image centre", command=image_centre).pack(side="left", padx=(0, 6))

    # ------------------------------------------------------------------ run
    rr = tk.Frame(box, bg=BG); rr.pack(fill="x", pady=4)
    run_btn = ttk.Button(rr, text="Measure and plot")
    run_btn.pack(side="left")
    prog = ttk.Progressbar(rr, length=220, mode="determinate")
    prog.pack(side="left", padx=8)
    tk.Label(rr, textvariable=status_var, bg=BG, fg="#1a3a5f", font=("Segoe UI", 9), wraplength=700,
             justify="left").pack(side="left", fill="x")

    def catalogue_name():
        c = cat_var.get()
        if c.startswith("(none"):
            return None
        if c.startswith("(Settings"):
            try:
                return vars_dict["reference_catalog"][0].get()
            except (KeyError, tk.TclError):
                return "ATLAS"
        return c

    def run():
        if st['busy']:
            return
        b1, b2 = b1_var.get().strip().upper(), b2_var.get().strip().upper()
        if not b1 or not b2 or b1 == b2:
            messagebox.showerror("Cluster CMD", "Choose two different bands.")
            return
        if st.get('cloud_files'):           # v5.29: cloud-only frames are read now (the measurement needs them)
            refresh_files(read_cloud=True)
        files = [p for p in st['files'] if st['bands'].get(p) in (b1, b2)]
        if not any(st['bands'][p] == b1 for p in files) or not any(st['bands'][p] == b2 for p in files):
            messagebox.showerror("Cluster CMD", f"Frames in both bands are needed ({b1} and {b2}).")
            return
        try:
            if not ra_var.get().strip():
                image_centre()
            ra0, dec0 = centre()
            R = _num(rad_var.get())
        except Exception as e:
            messagebox.showerror("Cluster CMD", f"Centre/radius not valid: {e}")
            return
        try:
            small = _num(smallfac_var.get()) if smallap_var.get() else 0.0
        except ValueError:
            small = 0.0
        try:
            det_sig = _num(sig_var.get(), 5.0)
        except ValueError:                  # v5.29: a typo raised an uncaught error (nothing happened)
            messagebox.showerror("Cluster CMD", f"Detection (sigma) not valid: '{sig_var.get()}'.")
            return
        prm = dict(detect_sigma=det_sig, detect_fwhm=setting('detect_fwhm', 3.5),
                   small_aperture=small, method=method_var.get() or 'aperture',
                   fwhm_factor=setting('aperture_fwhm_factor', 2.5),
                   annulus_gap=setting('annulus_inner_gap', 2.0), annulus_width=setting('annulus_width', 5.0),
                   aperture_radius=setting('aperture_radius', 5.0), annulus_inner=setting('annulus_inner', 8.0),
                   annulus_outer=setting('annulus_outer', 13.0), gain=setting('ccd_gain', 1.0),
                   saturation=setting('saturation_limit', 60000.0), sky_noise_factor=setting('sky_noise_factor', 1.0))
        try:
            prm['stack_mode'] = vars_dict['stack_mode'][0].get()
        except (KeyError, tk.TclError):
            prm['stack_mode'] = 'average'
        cat = catalogue_name()
        mode = coef_var.get() if cat else 'instrumental'
        try:
            calerr = _num(calerr_var.get())
        except ValueError:
            calerr = 0.05
        try:
            cal_rmin = float(calr_var.get().replace(',', '.')) if calr_var.get().strip() else None
        except ValueError:
            cal_rmin = None
        setup = ''
        try:
            setup = hooks['setup']() or ''
        except Exception:
            pass
        st['busy'] = True
        run_btn.state(['disabled'])
        prog['value'] = 0

        # v5.29: GUI values read here in the main thread; the worker reads no Tk variables
        stackeq_on, joint_on, mcl_name = bool(stackeq_var.get()), bool(joint_var.get()), mcl_var.get()
        conf_txt = conf_var.get()
        band_of_ = hooks['band_of_snapshot']() if hooks.get('band_of_snapshot') else hooks.get('band_of')

        bands_ = dict(st['bands'])          # v5.29: snapshot (refresh_files replaces st['bands'] in the main thread)

        def work():
            try:
                frames = {b1: [], b2: []}
                # v5.15: frames of one band with the same exposure time -> detection on their stack, forced
                # photometry on every frame, signal summed (weighted); other frames one by one
                groups = {}
                for p in files:
                    groups.setdefault((bands_.get(p), round(cc.frame_exptime(p), 3)), []).append(p)
                done_n = 0
                try:
                    conf_sig = float(conf_txt.replace(',', '.')) if conf_txt.strip() else None
                except ValueError:
                    conf_sig = None
                # detection on the stacks first (all groups), then optionally one joint list (v5.19)
                dets = {}
                for (gb, gt), grp in groups.items():
                    if stackeq_on and len(grp) >= 2:
                        ui(status_var.set, f"Stacking {len(grp)} x {gt:g} s {gb} for the detection...")
                        try:
                            det = cc.stack_detect(grp, ra0, dec0, R, detect_sigma=prm['detect_sigma'],
                                                  detect_fwhm=prm['detect_fwhm'])
                        except Exception as e:
                            det = None
                            log(f"  stack of {len(grp)} x {gt:g} s {gb} not possible ({e}) - frames one by one")
                        if det is not None and len(det[0]):
                            dets[(gb, gt)] = det
                            log(f"  {len(grp)} x {gt:g} s {gb}: {det[2]['n_stars']} stars detected on the stack")
                joint = None
                if joint_on and len({k[0] for k in dets}) == 2:
                    order = sorted(dets, key=lambda k: (k[0] != b2, -k[1]))      # magnitude band, longest first
                    confirm, sep = None, 6.0
                    if conf_sig and conf_sig < prm['detect_sigma']:
                        ui(status_var.set, f"Detections down to {conf_sig:g} sigma in both bands...")
                        best = {}
                        for k in order:
                            best.setdefault(k[0], k)
                        lo = {}
                        for b_, k in best.items():
                            try:
                                lo[b_] = cc.stack_detect(groups[k], ra0, dec0, R, detect_sigma=conf_sig,
                                                         detect_fwhm=prm['detect_fwhm'])
                            except Exception:
                                lo[b_] = None
                        if all(lo.get(b_) is not None for b_ in (b1, b2)):
                            confirm = [(lo[b1][0], lo[b1][1]), (lo[b2][0], lo[b2][1])]
                            i2 = lo[b2][2]
                            if i2.get('fwhm') and i2.get('scale'):
                                sep = 2.0 * i2['fwhm'] * i2['scale']
                    jra, jde, jinfo = cc.joint_positions([(dets[k][0], dets[k][1]) for k in order], ra0, dec0,
                                                         confirm=confirm, sep_arcsec=sep)
                    joint = (jra, jde)
                    log(f"  one star list for both bands: {jinfo['n_union']} stars (stacks: "
                        + ", ".join(f"{k[0]} {n}" for k, n in zip(order, jinfo['n_in'])) + ")"
                        + (f" + {jinfo['n_confirmed']} fainter ones found in both stacks down to {conf_sig:g} sigma"
                           if confirm is not None else ""))
                for (gb, gt), grp in groups.items():
                    pos = None
                    if (gb, gt) in dets:
                        pos = joint if joint is not None else (dets[(gb, gt)][0], dets[(gb, gt)][1])
                    ms = []
                    for p in grp:
                        done_n += 1
                        ui(status_var.set, f"Measuring {os.path.basename(p)} ({done_n}/{len(files)})...")
                        ms.append(cc.measure_frame(p, ra0, dec0, R, band_of=band_of_, log=log,
                                                   positions=pos, **prm))
                        ui(prog.configure, {'value': 80.0 * done_n / len(files)})
                    ms = [m for m in ms if m]
                    if pos is not None and len(ms) >= 2:
                        ms = [cc.combine_equal(ms, log=log)]
                    for m in ms:
                        if m and m['band'] in frames:
                            frames[m['band']].append(m)
                if not frames[b1] or not frames[b2]:
                    raise RuntimeError("no frame of one of the bands could be measured (WCS? circle on the image?)")
                ui(status_var.set, "Combining frames and matching the bands...")
                s1, s2 = cc.combine_band(frames[b1], log=log), cc.combine_band(frames[b2], log=log)
                stars = cc.pair_bands(s1, s2)
                if not stars:
                    raise RuntimeError("no star was measured in both bands")
                notes = []
                coeffs = None
                if cat:
                    ui(status_var.set, f"Reference catalogue {cat}...")
                    from python.calibration import fetch_online_catalog
                    refs = fetch_online_catalog(ra0, dec0, radius_arcmin=R * 1.05, catalog_name=cat, verbose=False)
                    ncat = cc.match_catalogue(stars, refs or [], b1, b2)
                    log(f"Cluster CMD: {len(refs or [])} catalogue stars, {ncat} matched with {b1} and {b2}")
                    if mode == 'setup':
                        from python import two_band as tb
                        t1, t2, note = cc.setup_pair_coeffs(tb.setup_coefficients(setup), b1, b2)
                        coeffs = (t1, t2)
                        if note:
                            notes.append(note)
                info = cc.calibrate(stars, b1, b2, mode=mode, coeffs=coeffs, err_max=calerr, r_min=cal_rmin)
                info['notes'] = notes + info['notes']
                info.update(catalogue=cat or 'none', setup=setup if info['mode'] == 'setup' else '',
                            ra0=ra0, dec0=dec0, radius=R, n_frames={b: sum(f.get('n_frames', 1) for f in frames[b]) for b in (b1, b2)},
                            n1=len(s1), n2=len(s2), n_paired=len(stars),
                            fwhm={b: [round(f['fwhm'], 2) for f in frames[b] if f['fwhm']] for b in (b1, b2)},
                            apcorr={b: [round(f['apcorr'], 3) for f in frames[b] if f.get('n_apcorr')]
                                    for b in (b1, b2)},
                            n_close=sum(1 for s_ in stars if s_['blend']),
                            n_psf=sum(f.get('n_frames', 1) for b in (b1, b2) for f in frames[b] if f.get('method') == 'psf'),
                            nn_px={b: round(float(np.median([f['nn_median_px'] for f in frames[b]])), 1)
                                   for b in (b1, b2)})
                if st['members']:
                    cc.mark_members(stars, st['members'], mcl_name)

                def done():
                    st['stars'], st['info'] = stars, info
                    prog['value'] = 100
                    show_info()
                    replot()
                ui(done)
            except Exception as e:
                import traceback
                traceback.print_exc()
                ui(status_var.set, f"Failed: {e}")
            finally:
                def fin():
                    st['busy'] = False
                    run_btn.state(['!disabled'])
                ui(fin)
        threading.Thread(target=work, daemon=True).start()

    run_btn.configure(command=run)

    # ------------------------------------------------------------------ 3. cuts and members
    f3 = tk.LabelFrame(box, text="3. Selection (cuts) and cluster members", bg=BG, font=HEAD, fg="#1a3a5f")
    f3.pack(fill="x", pady=4)
    c3 = tk.Frame(f3, bg=BG); c3.pack(fill="x", padx=8, pady=4)

    def cl(row, col, text):
        tk.Label(c3, text=text, bg=BG).grid(row=row, column=col, sticky="e", padx=(8, 2), pady=2)

    cl(0, 0, "Magnitude from:"); ttk.Entry(c3, textvariable=mmin_var, width=7).grid(row=0, column=1, sticky="w")
    cl(0, 2, "to:"); ttk.Entry(c3, textvariable=mmax_var, width=7).grid(row=0, column=3, sticky="w")
    cl(0, 4, "Colour from:"); ttk.Entry(c3, textvariable=cmin_var, width=7).grid(row=0, column=5, sticky="w")
    cl(0, 6, "to:"); ttk.Entry(c3, textvariable=cmax_var, width=7).grid(row=0, column=7, sticky="w")
    cl(1, 0, "Max colour error:"); ttk.Entry(c3, textvariable=emax_var, width=7).grid(row=1, column=1, sticky="w")
    cl(1, 2, "Distance (arcmin) from:")                 # v5.18: min distance leaves a crowded core out
    dr = tk.Frame(c3, bg=BG); dr.grid(row=1, column=3, sticky="w")
    ttk.Entry(dr, textvariable=rmin_var, width=5).pack(side="left")
    tk.Label(dr, text=" to ", bg=BG).pack(side="left")
    ttk.Entry(dr, textvariable=rmax_var, width=5).pack(side="left")
    ttk.Checkbutton(c3, text="without saturated", variable=nosat_var).grid(row=1, column=4, columnspan=2, sticky="w",
                                                                          padx=8)
    ttk.Checkbutton(c3, text="without close pairs", variable=noblend_var).grid(row=1, column=6, columnspan=2, sticky="w")
    cl(2, 0, "Member list:")
    msrc_cb = ttk.Combobox(c3, width=34, state="readonly", values=[cc.MEMBER_SOURCES[k]['label']
                                                                   for k in cc.MEMBER_SOURCES])
    msrc_cb.grid(row=2, column=1, columnspan=4, sticky="w")
    _mkeys = list(cc.MEMBER_SOURCES)
    msrc_cb.current(_mkeys.index(msrc_var.get()) if msrc_var.get() in _mkeys else 0)
    msrc_cb.bind("<<ComboboxSelected>>", lambda e: msrc_var.set(_mkeys[msrc_cb.current()]))
    mb = tk.Frame(c3, bg=BG); mb.grid(row=2, column=5, columnspan=6, sticky="w")
    cl(3, 0, "Cluster:")
    mcl_cb = ttk.Combobox(c3, textvariable=mcl_var, width=22)
    mcl_cb.grid(row=3, column=1, columnspan=3, sticky="w")
    ttk.Checkbutton(c3, text="members only, probability >=", variable=memonly_var).grid(row=3, column=4,
                                                                                         columnspan=3, sticky="e")
    ttk.Entry(c3, textvariable=pmin_var, width=6).grid(row=3, column=7, sticky="w")
    mem_lbl = tk.StringVar(value="No member list loaded.")
    tk.Label(f3, textvariable=mem_lbl, bg=BG, fg="#666", font=("Segoe UI", 8), justify="left",
             wraplength=980).pack(anchor="w", padx=8)
    c4 = tk.Frame(f3, bg=BG); c4.pack(fill="x", padx=8, pady=(2, 6))
    ttk.Checkbutton(c4, text="show removed stars (grey)", variable=showrem_var).pack(side="left")
    ttk.Checkbutton(c4, text="error bars", variable=err_bars_var).pack(side="left", padx=10)
    ttk.Button(c4, text="Reset cuts", command=lambda: reset_cuts()).pack(side="left", padx=10)

    def members_loaded(members, origin):
        st['members'] = members
        st['members_origin'] = origin                    # v5.28: Gaia DR2 or DR3 parallaxes (zero point)
        names = cc.cluster_names(members)
        mcl_cb['values'] = [n for n, _ in names]
        want = cc.name_key(mcl_var.get() or name_var.get())
        pick = next((n for n, _ in names if cc.name_key(n) == want), names[0][0] if names else '')
        if names and (not mcl_var.get() or cc.name_key(mcl_var.get()) not in [cc.name_key(n) for n, _ in names]):
            mcl_var.set(pick)
        txt = ", ".join(f"{n} {k}" for n, k in names[:6]) + (" ..." if len(names) > 6 else "")
        mem_lbl.set(f"{len(members)} members from {origin}: {txt}. Choose the cluster; stars within 2\" of a member "
                    f"are marked red.")
        remark()

    def remark():
        if st['stars']:
            n = cc.mark_members(st['stars'], st['members'], mcl_var.get())
            if st['members']:
                status_var.set(f"{n} measured stars are members of {mcl_var.get() or 'the listed clusters'}.")
            replot()

    def fetch_members():
        try:
            ra0, dec0 = centre()
            R = _num(rad_var.get())
        except Exception as e:
            messagebox.showerror("Cluster CMD", f"Centre/radius not valid: {e}")
            return
        src = msrc_var.get()
        status_var.set(f"Retrieving members ({cc.MEMBER_SOURCES[src]['label']})...")

        def work():
            try:
                mem, fn = cc.fetch_members(ra0, dec0, R, src, log=log)
                ui(members_loaded, mem, f"{cc.MEMBER_SOURCES[src]['label']} ({os.path.basename(fn)})")
            except Exception as e:
                ui(status_var.set, f"Member list not available: {e}. A local file (CSV with RA/Dec) can be loaded "
                                   f"instead.")
        threading.Thread(target=work, daemon=True).start()

    def load_members():
        p = filedialog.askopenfilename(parent=root, title="Member list (CSV/TSV with RA, Dec in degrees; "
                                                          "optional probability and cluster name)",
                                       filetypes=[("Tables", "*.csv *.tsv *.txt *.dat"), ("All", "*.*")])
        if not p:
            return
        try:
            # v5.29: the origin includes the file's first comment line - Calibra's member cache names the Gaia
            # release there ('(Gaia DR2)' for CG20), which selects the parallax zero point (DR3 was assumed)
            head_ = ''
            try:
                with open(p, encoding='utf-8', errors='replace') as fh_:
                    l0_ = fh_.readline()
                head_ = l0_.strip().strip('"').lstrip('#').strip() if l0_.lstrip().lstrip('"').startswith('#') else ''
            except OSError:
                pass
            org_ = os.path.basename(p) + (f" [{head_}]" if head_ else '')
            if 'CG20' in os.path.basename(p).upper() and 'DR2' not in org_:
                org_ += ' (Gaia DR2)'
            members_loaded(cc.read_member_file(p), org_)
        except Exception as e:
            messagebox.showerror("Cluster CMD", str(e))

    def clear_members():
        st['members'] = []
        mcl_cb['values'] = []
        mem_lbl.set("No member list loaded.")
        remark()

    ttk.Button(mb, text="Retrieve (VizieR)", command=fetch_members).pack(side="left", padx=(8, 4))
    ttk.Button(mb, text="Load file...", command=load_members).pack(side="left", padx=4)
    ttk.Button(mb, text="Clear", command=clear_members).pack(side="left", padx=4)
    mcl_cb.bind("<<ComboboxSelected>>", lambda e: remark())
    mcl_cb.bind("<Return>", lambda e: remark())

    # ------------------------------------------------------------------ 5. main-sequence fit (v5.11)
    f5 = tk.LabelFrame(box, text="4. Fit: main sequence (open clusters) or horizontal + giant branch (globular "
                                 "clusters) - reddening, distance, age", bg=BG, font=HEAD, fg="#1a3a5f")
    f5.pack(fill="x", pady=4)
    gk = tk.Frame(f5, bg=BG); gk.pack(fill="x", padx=8, pady=(4, 0))
    tk.Label(gk, text="Fit type:", bg=BG).pack(side="left", padx=(0, 4))
    ttk.Radiobutton(gk, text="main sequence", value="ms", variable=fitkind_var).pack(side="left")
    ttk.Radiobutton(gk, text="globular cluster (HB + giant branch, B-V):", value="gc",
                    variable=fitkind_var).pack(side="left", padx=(10, 2))
    tk.Label(gk, text="[Fe/H] fixed =", bg=BG).pack(side="left")
    ttk.Entry(gk, textvariable=gcfeh_var, width=6).pack(side="left", padx=2)
    tk.Label(gk, text=" HB level V =", bg=BG).pack(side="left")
    ttk.Entry(gk, textvariable=gcvhb_var, width=6).pack(side="left", padx=2)
    tk.Label(gk, text="(empty: from the giant branch / automatic)", bg=BG, fg="#666").pack(side="left")
    g5 = tk.Frame(f5, bg=BG); g5.pack(fill="x", padx=8, pady=4)
    tk.Label(g5, text="Reddening:", bg=BG).grid(row=0, column=0, sticky="e", padx=(0, 4))
    ttk.Radiobutton(g5, text="fit E(B-V)", variable=efit_var, value=True).grid(row=0, column=1, sticky="w")
    ttk.Radiobutton(g5, text="fixed E(B-V) =", variable=efit_var, value=False).grid(row=0, column=2, sticky="w",
                                                                                   padx=(10, 2))
    ttk.Entry(g5, textvariable=efix_var, width=7).grid(row=0, column=3, sticky="w")
    tk.Label(g5, text="Main sequence:", bg=BG).grid(row=1, column=0, sticky="e", padx=(0, 4), pady=2)
    sq = tk.Frame(g5, bg=BG); sq.grid(row=1, column=1, columnspan=6, sticky="w")
    ttk.Radiobutton(sq, text="mean dwarfs (Pecaut & Mamajek)", value="mean", variable=seqkind_var).pack(side="left")
    ttk.Radiobutton(sq, text="ZAMS (PARSEC) - young clusters", value="zams", variable=seqkind_var).pack(
        side="left", padx=(8, 0))
    ttk.Radiobutton(sq, text="file:", value="file", variable=seqkind_var).pack(side="left", padx=(8, 0))
    ttk.Entry(sq, textvariable=seqfile_var, width=34).pack(side="left", padx=2)

    def browse_seq():
        p = filedialog.askopenfilename(parent=root, title="Main sequence table (CSV: spt, bv, mv[, vr, vi])",
                                       filetypes=[("CSV", "*.csv *.txt"), ("All", "*.*")])
        if p:
            seqfile_var.set(p)
            seqkind_var.set("file")
    ttk.Button(sq, text="...", width=3, command=browse_seq).pack(side="left")
    tk.Label(g5, text="Fit:", bg=BG).grid(row=2, column=0, sticky="e", padx=(0, 4))
    ttk.Checkbutton(g5, text="robust (peak of the distribution - many field stars)", variable=robust_var).grid(
        row=2, column=1, columnspan=3, sticky="w")
    sr = tk.Frame(g5, bg=BG); sr.grid(row=2, column=4, columnspan=3, sticky="w", padx=(10, 0))
    tk.Label(sr, text="only spectral types", bg=BG).pack(side="left")
    ttk.Entry(sr, textvariable=sptlo_var, width=5).pack(side="left", padx=2)
    tk.Label(sr, text="to", bg=BG).pack(side="left")
    ttk.Entry(sr, textvariable=spthi_var, width=5).pack(side="left", padx=2)
    tk.Label(sr, text="(e.g. A0 to F9; blank = all)", bg=BG, fg="#666").pack(side="left")
    tk.Label(g5, text="Isochrone:", bg=BG).grid(row=3, column=0, sticky="e", padx=(0, 4), pady=2)
    ir = tk.Frame(g5, bg=BG); ir.grid(row=3, column=1, columnspan=6, sticky="w")
    ttk.Checkbutton(ir, text="show and determine the age", variable=iso_on_var).pack(side="left")
    ttk.Radiobutton(ir, text="fit age", variable=iso_fit_var, value=True).pack(side="left", padx=(10, 0))
    ttk.Radiobutton(ir, text="fixed age (Myr) =", variable=iso_fit_var, value=False).pack(side="left", padx=(8, 2))
    ttk.Entry(ir, textvariable=iso_age_var, width=7).pack(side="left")
    tk.Label(ir, text="  PARSEC [M/H]:", bg=BG).pack(side="left")                 # v5.18
    ttk.Combobox(ir, textvariable=iso_mh_var, width=10, state="readonly",
                 values=[("0.0 (solar)" if m == 0 else f"{m:+.1f}") for m in cc.builtin_metallicities()]).pack(side="left")
    tk.Label(ir, text=" or file:", bg=BG).pack(side="left")
    ttk.Entry(ir, textvariable=iso_file_var, width=26).pack(side="left", padx=2)

    def browse_iso():
        p = filedialog.askopenfilename(parent=root, title="Isochrone table (CMD 3.x output of the PARSEC web "
                                                          "interface, UBVRI; one metallicity)",
                                       filetypes=[("Tables", "*.dat *.txt *.csv"), ("All", "*.*")])
        if p:
            iso_file_var.set(p)
    ttk.Button(ir, text="...", width=3, command=browse_iso).pack(side="left")
    b5 = tk.Frame(f5, bg=BG); b5.pack(fill="x", padx=8, pady=(0, 4))
    fit_txt = tk.Text(f5, height=15, font=("Consolas", 9), wrap="word", bg="#f7f9fb", relief="flat")
    tk.Label(f5, bg=BG, fg="#666", font=("Segoe UI", 8), justify="left", wraplength=980,
             text="The fit uses the stars selected in 3 (best: members only, saturated stars removed): it shifts the "
                  "main sequence along the reddening vector (R_V = 3.1) and in magnitude; stars far from it "
                  "(evolved, binaries, non-members) are clipped. 'Robust' takes the reddening and distance at which "
                  "most stars line up on the sequence (peak) instead of the median - field stars, which lie mostly "
                  "below the sequence, and binaries above it no longer pull it. A spectral-type range (e.g. A0-F9) "
                  "fits only that part; it pins the distance well with a fixed E(B-V), but alone it hardly "
                  "constrains the reddening (the A-F sequence runs nearly parallel to the reddening vector). Young "
                  "clusters (< ~300 Myr) lie on the ZAMS, 0.3-0.6 mag below the mean dwarfs for B-F stars: use "
                  "'ZAMS' with the unevolved part, e.g. Pleiades A0-F9 with E(B-V) 0.04: 135 pc = Gaia (mean dwarfs: "
                  "160 pc). Distant clusters where only already evolving B/A stars are measured: mean dwarfs. "
                  "The diagram below gets a second panel with the "
                  "fitted sequence, the absolute-magnitude scale (right) and the spectral classes (top); the fit "
                  "follows changes of the cuts. "
                  "Isochrone (v5.16): with the reddening and distance of the fit, every selected star is compared "
                  "with PARSEC isochrones of 1 Myr - 11 Gyr; the age with the smallest summed distance (outliers "
                  "capped) is the cluster age, shown as green line (dotted: +-0.1 dex) with its turn-off. Include the "
                  "turn-off and the giants (members only, no magnitude cut at the top). The age is also given for "
                  "E(B-V) +- its error - reddening and age are coupled. Built-in isochrones (v5.18): solar (1 Myr - 11 Gyr) "
                  "and [M/H] -0.4 to -2.2 (1 - 12.6 Gyr, scaled-solar; for alpha-enhanced globular clusters take "
                  "[M/H] ~ [Fe/H] + 0.2); other sets: a CMD 3.x table (stev.oapd.inaf.it/cmd, UBVRI) as file. "
                  "Globular cluster (v5.19): the horizontal branch gives the distance (M_V(HB) = 0.16 [Fe/H] + 0.84), "
                  "the red-giant branch compared with the built-in metal-poor isochrones gives [Fe/H] (with E(B-V) "
                  "fixed) or E(B-V) (with [Fe/H] fixed); with both given both are kept and only the distance and age "
                  "are fitted; with both free the slope of the giant branch decides (weak). "
                  "The age needs the turn-off (~3.5 mag below the HB); if it is not reached, the expected turn-off "
                  "and the exposure needed are given. Select the stars outside the core (Distance from).").pack(anchor="w", padx=8)
    fit_txt.pack(fill="x", padx=8, pady=(2, 8))

    _FIT_FIELDS = ('C0', 'M_abs', 'eM_abs', 'spt', 'ms_res', 'fit_used', 'hb')
    fit_gen = {'n': 0}

    def _fit_params():
        """v5.29: all settings of the fit, read here in the main thread (the fit itself runs in a worker
        thread). Raises ValueError with the text for the result box."""
        i = st['info']
        P = {'i': i, 'kind': fitkind_var.get(), 'name': name_var.get().strip(),
             'origin': str(st.get('members_origin', '')), 'stars_id': id(st['stars'])}
        if P['kind'] == 'gc':                           # v5.19: globular-cluster fit
            try:
                P['ef'] = None if efit_var.get() else float(efix_var.get().replace(',', '.'))
                P['fe'] = float(gcfeh_var.get().replace(',', '.').replace('\u2212', '-')) if gcfeh_var.get().strip() else None
                P['vh'] = float(gcvhb_var.get().replace(',', '.')) if gcvhb_var.get().strip() else None
                P['mb'] = i['band1'] if magband_var.get() == 'blue' else i['band2']
            except Exception as e:
                raise ValueError(f"Globular-cluster fit not possible: {e}")
            return P
        try:
            P['ef'] = None if efit_var.get() else float(efix_var.get().replace(',', '.'))   # v5.23: '0,3'
            kind = seqkind_var.get()
            P['seqsrc'] = 'ZAMS' if kind == 'zams' else (seqfile_var.get().strip() or None) if kind == 'file' else None
            P['mb'] = i['band1'] if magband_var.get() == 'blue' else i['band2']
            P['rng'] = (sptlo_var.get().strip(), spthi_var.get().strip())
            P['est'] = 'mode' if robust_var.get() else 'median'
        except Exception as e:
            raise ValueError(f"Main-sequence fit not possible: {e}")
        P['iso'] = bool(iso_on_var.get())
        if P['iso']:
            try:
                P['age_fixed'] = None if iso_fit_var.get() else float(iso_age_var.get().replace(',', '.'))
                P['ifile'] = iso_file_var.get().strip() or None
                P['imh'] = None if P['ifile'] else cc.parse_mh(iso_mh_var.get())
            except Exception as e:
                P['iso_error'] = str(e)
        return P

    _FIT_CACHE_MAX = 32
    fit_cache_lock = threading.Lock()

    def _cache_put(cache, key, val):
        """v5.29: the fit cache keeps the last _FIT_CACHE_MAX fits (it grew with every cut edit)."""
        with fit_cache_lock:
            cache.pop(key, None)
            cache[key] = val
            keys = [k_ for k_ in cache if k_ != '_stars']
            for k_ in keys[:max(0, len(keys) - _FIT_CACHE_MAX)]:
                cache.pop(k_, None)

    class _Overtaken(Exception):
        pass

    def _fit_compute(stars, mask, P, cache, alive=lambda: True):
        """Worker part of the fit (no Tk): fits on `stars` (copies of the star dicts) -> dict with fit, plx,
        text. Fits already done for this measurement and these settings are reused (v5.13.1: switching
        cuts back and forth, e.g. members only <-> all, is instant). v5.29: alive() is checked between the
        steps - a fit overtaken by a newer edit stops early (its result would be dropped anyway)."""
        i = P['i']
        if P['kind'] == 'gc':
            try:
                key = ('gc', P['stars_id'], np.asarray(mask, bool).tobytes(), P['ef'], P['fe'], P['vh'], P['mb'],
                       i['band1'], i['band2'])               # v5.29: band of the magnitude axis in the key
                hit = cache.get(key)
                if hit is not None:
                    fit, vals = hit
                    for s_, v_ in zip(stars, vals):
                        s_.update(v_)
                else:
                    from python import globular_fit as gf
                    fit = gf.fit_globular(stars, mask, i['band1'], i['band2'], P['mb'],
                                          E_fixed=P['ef'], feh_fixed=P['fe'], v_hb=P['vh'])
                    _cache_put(cache, key, (fit, [{k: s_.get(k) for k in _FIT_FIELDS if k in s_} for s_ in stars]))
            except Exception as e:
                return {'fit': None, 'text': f"Globular-cluster fit not possible: {e}"}
            return {'fit': fit, 'plx': None, 'text': "\n".join(cc.fit_lines(fit, stars, mask, None, P['name']))}
        ef, rng, est, mb = P['ef'], P['rng'], P['est'], P['mb']
        try:
            seq = cc.read_sequence(P['seqsrc'])
            key = (P['stars_id'], np.asarray(mask, bool).tobytes(), i['band1'], i['band2'], mb, ef,
                   str(P['seqsrc']), est, rng)
            hit = cache.get(key)
            if hit is not None:
                fit, vals_ = hit
                for s_, v_ in zip(stars, vals_):
                    s_.update(v_)
            else:
                fit = cc.fit_main_sequence(stars, mask, i['band1'], i['band2'], mb, E_fixed=ef,
                                           seq=seq, estimator=est, spt_range=rng if any(rng) else None)
                vals_ = [{k: s_.get(k) for k in _FIT_FIELDS if k in s_} for s_ in stars]
                _cache_put(cache, key, (fit, vals_))
        except Exception as e:
            return {'fit': None, 'text': f"Main-sequence fit not possible: {e}"}
        if not alive():
            raise _Overtaken()
        if P['iso']:
            try:
                if P.get('iso_error'):
                    raise ValueError(P['iso_error'])
                age_fixed, ifile, imh = P['age_fixed'], P['ifile'], P['imh']
                ikey = key + (age_fixed, ifile, imh)
                iso_ = cache.get(ikey)
                if iso_ is None:
                    isos = cc.read_isochrones(ifile, mh=imh)
                    alts = []
                    if age_fixed is None and ef is None and fit.get('eE_BV', 0) > 0:
                        for e_ in (fit['E_BV'] - fit['eE_BV'], fit['E_BV'] + fit['eE_BV']):
                            if not alive():
                                raise _Overtaken()
                            try:
                                alts.append(cc.fit_main_sequence(
                                    stars, mask, i['band1'], i['band2'], mb, E_fixed=max(e_, 0.0),
                                    seq=seq, estimator=est, spt_range=rng if any(rng) else None, nboot=0))
                            except Exception:
                                pass
                        for s_, v_ in zip(stars, vals_):      # the alt fits overwrite per-star values
                            s_.update(v_)
                    if not alive():
                        raise _Overtaken()
                    iso_ = cc.fit_age(stars, mask, fit, isos, age_fixed=age_fixed, alt_fits=alts)
                    _cache_put(cache, ikey, iso_)
                fit = dict(fit, iso=iso_)
            except _Overtaken:
                raise
            except Exception as e:
                fit = dict(fit, iso_error=str(e))
        # v5.28: the parallax zero point of the member list's Gaia release (CG20 = DR2: -0.029 mas, Lindegren et al.
        # 2018, A&A 616, A2; DR3: -0.017 mas, Lindegren et al. 2021); before always the DR3 value
        plx = cc.parallax_distance(stars, mask, plx_zero=-0.029 if 'DR2' in P['origin'] else -0.017)
        text = "\n".join(cc.fit_lines(fit, stars, mask, plx, P['name']))
        if fit.get('iso_error'):
            text += "\nIsochrone age not possible: " + fit['iso_error']
        return {'fit': fit, 'plx': plx, 'text': text}

    def do_fit(then):
        """Fit with the current selection -> st['fit'] (None on failure), then then(fit) in the main thread.
        v5.29: the fit runs in a worker thread on copies of the star dicts (1-3 s were spent on the GUI
        thread after every cut edit); a result that is overtaken by a newer edit is dropped."""
        st['fit'] = None
        fit_gen['n'] += 1                   # first: a fit still running is dropped also after an early return
        gen = fit_gen['n']
        if not st['stars'] or st['mask'] is None:
            return then(None)
        if st['info']['mode'] == 'instrumental':
            fit_txt.delete('1.0', 'end')
            fit_txt.insert('end', "Not calibrated (instrumental magnitudes) - a main-sequence fit needs a catalogue.")
            return then(None)
        try:
            P = _fit_params()
        except ValueError as e:
            fit_txt.delete('1.0', 'end')
            fit_txt.insert('end', str(e))
            return then(None)
        stars_live, mask = st['stars'], np.array(st['mask'], copy=True)
        copies = [dict(s_) for s_ in stars_live]
        cache = st.setdefault('fit_cache', {})
        if cache.get('_stars') is not stars_live:
            with fit_cache_lock:
                cache.clear(); cache['_stars'] = stars_live
        if not st['busy']:
            status_var.set("Fitting ...")

        def work():
            try:
                res = _fit_compute(copies, mask, P, cache, alive=lambda: gen == fit_gen['n'])
            except _Overtaken:
                return                                         # v5.29: a newer fit runs
            except Exception as e:
                res = {'fit': None, 'text': f"Fit not possible: {e}"}

            def apply():
                if gen != fit_gen['n'] or st['stars'] is not stars_live:
                    return                                    # overtaken by a newer edit / new measurement
                for s_, c_ in zip(stars_live, copies):        # per-star results of the fit
                    s_.update({k: c_[k] for k in _FIT_FIELDS if k in c_})
                st['fit'] = res['fit']
                if res['fit'] is not None:
                    st['plx'] = res.get('plx')
                fit_txt.delete('1.0', 'end')
                fit_txt.insert('end', res['text'])
                then(res['fit'])
            try:
                root.after(0, apply)
            except Exception:
                pass
        threading.Thread(target=work, daemon=True).start()

    def fit_button():
        if not st['stars']:
            messagebox.showinfo("Cluster CMD", "Measure the frames first.")
            return
        st['fit_on'] = True
        replot()

    def fit_off():
        st['fit_on'] = False
        st['fit'] = None
        fit_gen['n'] += 1                  # v5.29: a fit still running is dropped
        fit_txt.delete('1.0', 'end')
        replot()

    def save_fit_csv():
        if not st.get('fit'):
            messagebox.showinfo("Cluster CMD", "Fit first.")
            return
        p = filedialog.asksaveasfilename(parent=root, initialfile=os.path.basename(out_base()) + ("_gcfit.csv" if st['fit'].get('kind') == 'gc'
                                                                              else "_msfit.csv"),
                                         initialdir=os.path.dirname(out_base()), defaultextension=".csv",
                                         filetypes=[("CSV", "*.csv")])
        if not p:
            return
        meta = dict(st['meta'], plx=st.get('plx'))
        n = cc.write_fit_csv(p, st['stars'], st['mask'], st['fit'], meta, name_var.get().strip())
        status_var.set(f"{n} stars saved: {p}")

    ttk.Button(b5, text="Fit", command=fit_button).pack(side="left", padx=(0, 6))
    ttk.Button(b5, text="Remove fit", command=fit_off).pack(side="left", padx=(0, 6))
    ttk.Button(b5, text="Save included stars with absolute magnitudes (CSV)...", command=save_fit_csv).pack(
        side="left", padx=(0, 6))

    # ------------------------------------------------------------------ 4. result
    f4 = tk.LabelFrame(box, text="5. Diagram", bg=BG, font=HEAD, fg="#1a3a5f")
    f4.pack(fill="both", expand=True, pady=4)
    info_txt = tk.Text(f4, height=7, font=("Consolas", 9), wrap="word", bg="#f7f9fb", relief="flat")
    info_txt.pack(fill="x", padx=8, pady=4)
    fig = Figure(figsize=(11, 6.2))
    canvas = FigureCanvasTkAgg(fig, master=f4)
    tb_frame = tk.Frame(f4, bg=BG); tb_frame.pack(fill="x", padx=8)
    NavigationToolbar2Tk(canvas, tb_frame)
    canvas.get_tk_widget().pack(fill="both", expand=True, padx=8, pady=4)
    sv = tk.Frame(f4, bg=BG); sv.pack(fill="x", padx=8, pady=(0, 8))

    def cuts():
        r = rmax_var.get().strip()
        return {'mag_min': mmin_var.get(), 'mag_max': mmax_var.get(), 'col_min': cmin_var.get(),
                'col_max': cmax_var.get(), 'err_max': emax_var.get(), 'r_max': r, 'r_min': rmin_var.get().strip(),
                'no_sat': nosat_var.get(), 'no_blend': noblend_var.get(),
                'members_only': memonly_var.get(), 'prob_min': pmin_var.get(),
                'mag_band': 1 if magband_var.get() == 'blue' else 2}

    def show_info():
        i = st['info']
        if not i:
            return
        b1, b2 = i['band1'], i['band2']
        L = [f"{i['n_paired']} stars measured in {b1} and {b2} ({i['n1']} in {b1}, {i['n2']} in {b2}; frames "
             f"{i['n_frames'][b1]} + {i['n_frames'][b2]}; FWHM px {b1} {i['fwhm'][b1]}, {b2} {i['fwhm'][b2]})."]
        ap = "; ".join(f"{b} {v}" for b, v in i.get('apcorr', {}).items() if v)
        L.append(f"Crowding: median nearest-neighbour distance {i.get('nn_px')} px; {i.get('n_close', 0)} of "
                 f"{i['n_paired']} stars in close pairs (not used for the calibration)."
                 + (f" PSF photometry in {i['n_psf']} of {sum(i['n_frames'].values())} frames." if i.get('n_psf') else "")
                 + (f" {'PSF' if i.get('n_psf') else 'Small aperture'}, aperture corrections: {ap}." if ap else ""))
        if i['mode'] == 'instrumental':
            L.append("Not calibrated: instrumental magnitudes (per second) and colour.")
        else:
            mtxt = {'setup': f"coefficients of setup '{i.get('setup')}'", 'field': "coefficients fitted in the field",
                    'none': "no colour coefficients"}[i['mode']]
            L.append(f"Catalogue {i['catalogue']}: {i['n']} calibration stars (of {i['n_cand']}); {mtxt}: "
                     f"T{b1.lower()} = {i['T1']:+.4f}, T{b2.lower()} = {i['T2']:+.4f}.")
            L.append(f"Zero points: {b1} {i['Z1']:.3f} +- {i['eZ1']:.3f}, {b2} {i['Z2']:.3f} +- {i['eZ2']:.3f}. "
                     f"Residuals (calibrated - catalogue), rms: {b1} {i['rms1']:.3f}, {b2} {i['rms2']:.3f}, "
                     f"{b1}-{b2} {i['rmsC']:.3f} (median {i['offC']:+.3f}).")
        for n in i.get('notes', []):
            L.append("Note: " + n)
        info_txt.delete('1.0', 'end')
        info_txt.insert('end', "\n".join(L))

    def replot(*_):
        if not st['stars'] or not st['info']:
            return
        c = cuts()
        mask = cc.select(st['stars'], c)
        st['mask'] = mask
        i = st['info']
        try:
            rmax = float(c['r_max'].replace(',', '.')) if c['r_max'] else None    # v5.29: '4,5' (circle was missing)
        except ValueError:
            rmax = None
        try:
            rmin = float(c['r_min'].replace(',', '.')) if c['r_min'] else None
        except ValueError:
            rmin = None
        meta = dict(i, mag_band=c['mag_band'], r_max=rmax, r_min=rmin)
        st['meta'] = meta
        if st['fit_on']:
            do_fit(lambda fit_: _draw(fit_, mask, meta))    # v5.29: fit in the background, then drawn
        else:
            _draw(None, mask, meta)

    def _draw(fit, mask, meta):
        h = 11.0 if fit else 6.2
        if abs(fig.get_size_inches()[1] - h) > 0.1:
            fig.set_size_inches(11, h)
            canvas.get_tk_widget().configure(height=int(h * fig.dpi))
        ttl = (name_var.get().strip() or "Cluster") + f": {int(mask.sum())} of {len(mask)} stars selected"
        try:
            cc.plot(fig, st['stars'], mask, meta, show_removed=showrem_var.get(), show_errors=err_bars_var.get(),
                    title=ttl, fit=fit)
            canvas.draw_idle()
        except Exception as e:
            status_var.set(f"Plot failed: {e}")
        if not st['busy']:
            nm = int(sum(1 for s, k in zip(st['stars'], mask) if k and s.get('member')))
            status_var.set(f"{int(mask.sum())} of {len(mask)} stars selected" +
                           (f", {nm} of them members" if st['members'] else "") + ".")

    _pending = {'id': None}

    def schedule(*_):
        if _pending['id']:
            try:
                root.after_cancel(_pending['id'])
            except Exception:
                pass
        _pending['id'] = root.after(400, replot)

    for v in (mmin_var, mmax_var, cmin_var, cmax_var, emax_var, rmax_var, nosat_var, noblend_var, memonly_var,
              pmin_var, showrem_var, err_bars_var, magband_var, efit_var, efix_var, robust_var, sptlo_var,
              spthi_var, seqkind_var, iso_on_var, iso_fit_var, iso_age_var, iso_file_var, rmin_var, iso_mh_var,
              fitkind_var, gcfeh_var, gcvhb_var):
        v.trace_add('write', schedule)

    def reset_cuts():
        for v in (mmin_var, mmax_var, cmin_var, cmax_var, rmax_var, rmin_var):
            v.set("")
        emax_var.set("0.10")
        nosat_var.set(True); noblend_var.set(True); memonly_var.set(False)

    def out_base():
        from python import paths
        d = paths.output('cluster_cmd')
        os.makedirs(d, exist_ok=True)
        nm = (name_var.get().strip() or "cluster").replace(' ', '_')
        i = st['info']
        return os.path.join(d, f"cmd_{nm}_{i['band1']}{i['band2']}")

    def save_csv():
        if not st['stars']:
            return
        p = filedialog.asksaveasfilename(parent=root, initialfile=os.path.basename(out_base()) + ".csv",
                                         initialdir=os.path.dirname(out_base()), defaultextension=".csv",
                                         filetypes=[("CSV", "*.csv")])
        if not p:
            return
        meta = dict(st['meta'])
        meta['cluster'] = name_var.get().strip()
        meta['cuts'] = {k: v for k, v in cuts().items() if v not in ('', False, None)}
        meta['member_list'] = mem_lbl.get() if st['members'] else 'none'
        meta['frames'] = "; ".join(os.path.basename(p_) for p_ in st['files']
                                   if st['bands'].get(p_) in (meta['band1'], meta['band2']))
        cc.write_csv(p, st['stars'], st['mask'], meta, fit=st.get('fit') if st.get('fit_on') else None)
        status_var.set(f"Saved {p}")

    def save_png():
        if not st['stars']:
            return
        p = filedialog.asksaveasfilename(parent=root, initialfile=os.path.basename(out_base()) + ".png",
                                         initialdir=os.path.dirname(out_base()), defaultextension=".png",
                                         filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg")])
        if p:
            fig.savefig(p, dpi=150)
            status_var.set(f"Saved {p}")

    ttk.Button(sv, text="Save table (CSV)...", command=save_csv).pack(side="left", padx=(0, 6))
    ttk.Button(sv, text="Save diagram...", command=save_png).pack(side="left")

    # restore the file list of the last session
    saved = [p for p in files_var.get().split(';') if p and os.path.exists(p)]
    if saved:
        st['files'] = saved
    refresh_files()

    def files_changed(*_):          # session loaded after the tab was built
        ps = [p for p in files_var.get().split(';') if p and os.path.exists(p)]
        if ps != st['files']:
            st['files'] = ps
            refresh_files()
    files_var.trace_add('write', files_changed)
