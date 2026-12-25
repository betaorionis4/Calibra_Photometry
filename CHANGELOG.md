# Calibra Changelog

All notable code changes are listed here, newest first. Earlier history (v3.0–v4.13) is summarised at the end of this file.

---

## [5.34] — 2026-12-23 — Comparison stars checked over the whole run

Changed files: `python/ensemble_check.py` (new), `python/saturation_level.py` (new), `python/instruments.py`, `python/neighbours.py`, `python/time_series.py`, `python/faint_target.py`, `gui.py`, `python/version.py`, `tests/test_v534.py` (new), `docs/user_manual.md` (section 6.3), `docs/references.md`, `README.md`.

- **Run-level comparison-star check** (Light Curves, calibrated mode, 3 or more comparison stars; option *Check comparison stars over the whole run*, on by default). Since 5.23, stars more than 3σ from the median were clipped frame by frame. A star whose catalogue value is off was therefore left out in some frames and kept in others, so the zero point jumped.
  - Example: AE UMa, 2026-04-11/13. AAVSO sequence stars 000-BJS-566 to 569 were measured 0.10–0.15 mag brighter than their sequence values (consistent with ATLAS refcat2). They were left out in 91–108 of 177 frames, which moved the zero point by 0.007 mag rms.
  - `ensemble_check.check_run`: each star's offset (measured − catalogue) against the zero point of the other stars, averaged over the run with an error. It is tested with t = |o| / √(σ_o² + σ_cat² + σ_cat,rest²); the catalogue errors are those of the AAVSO sequence in the band (0.02 mag assumed and marked when not known).
  - The worst star with t > 3 is left out for the whole run, then everything is computed again. With two stars left that disagree, both are kept with a warning.
  - Single-frame outliers: a star more than 4 robust σ from the median zero-point estimate of the frame is left out in that frame only.
  - New zero points in every frame; target, check and comparison magnitudes and the errors follow.
  - Also for faint-target runs (`faint_target.combine`).
- Report table (n, offset ± error, scatter, catalogue error, t, kept/excluded): run log, top of the *Analysis Summary*, and `#` lines of the light-curve CSV.
- The AAVSO notes (`Ensemble of n- …`, also Field Variables), the stars-used record for autofill and the `# catalogue scale` line now use only the stars that calibrate the points. Before, they listed all selected stars.
- Result on AE UMa (same 177 frames, 5.33 → 5.34): scatter of the check star 000-BJS-565 0.0169 → 0.0153 (04-11) and 0.0161 → 0.0142 mag (04-12); 0.0329 unchanged on 04-13. Median error of the target 0.0096 → 0.0089 mag.
- **Target colour belongs to the target:** Calibra remembers which target the assumed colour was set for (session key `ts_target_bv_for`). A light-curve run with transformation asks first when the colour was set for another target. Before, *Use Selected in Light Curves Tab* (Field Variables), the Planner and Data Mining set a new target and silently kept the previous target's colour. A *Fetch* without a catalogue colour within 10″ now says in the status line that the colour was not changed.
  - Found on AE UMa: B−V 0.101 of a field variable instead of 0.255. With the coefficient −0.0139 that shifts every point by +0.002 mag.
- **Saturation limit of comparison stars per instrument setup:** new setup field *Linear up to (ADU, measured)* with its source (setup editor). When set, comparison stars count as saturated from that peak (calibrated frame), without the 95 % margin; else as before 95 % of header `SATURATE`/`DATAMAX` or of *Saturation limit*. The rule used is printed once per run and written as a `#` line of the light-curve CSV (`time_series.saturation_rule`, `instruments.comparison_limit`; also used by the neighbour subtraction).
  - ED102 1×1 gain 0: 63 000 ADU, measured on AE UMa (177 V frames, 14 stars): no flux deficit up to the 65 535 clip (raw peak 50–65k: +0.0000 ± 0.0012 mag, n = 46); clipped stars read 0.034 mag (median) too faint, and none of them has a calibrated peak below 63 000. Before, the cut was 59 850 and removed 46 values, 11 of them good; now 41, 6 good.
  - ED102 1×1 gain 100 and 2×2: 63 000 by user decision (not measured at that gain/binning).
  - MWT: not set. The saturation level of the MaxIm-calibrated frames depends on the night (4×4: 32 900–36 500 ADU on 2026-11-27/28, 63 800–69 700 on other nights) with identical headers, so no single value can be given. Below it no flux deficit was found (±0.02–0.03 mag).
- **Saturation level found from the frames** (setups without a measured limit): `saturation_level.frame_plateaus` finds flat-topped (saturated) stars in every frame - at least 5 connected pixels within 1 % of the maximum, at most 8× as many above half maximum (a smooth unsaturated profile has ~69×), maximum ≥ 5× sky and not on the flank of a brighter star. The lowest flat top of the run × 0.95 becomes the comparison-star limit when it is below the setting; the stars above it are left out and the zero points recomputed (also in faint-target runs and for the PSF/neighbour masks). Run log and CSV give the limit and how it was found.
  - Tested on all 1476 local MWT frames and 677 ED102 frames: every flat top found lies at a saturation level, none on unsaturated stars, cluster cores or galaxies.
  - TW Cep V 2026-11-27 (4 frames) with two saturated 7–8 mag stars in the ensemble: limit 31 375 ADU (0.95 × 33 026), both stars left out in every frame. Before, the 3σ clip caught them in 3 of 4 frames, and the fourth frame was 0.011 mag off.
  - See `Calibra_dev/verification/2026-12-23_linearity_MWT`.
- Fix (same version): on a repeat run in the same session the saturation limit came from the cached header, which lacks the keys that identify the instrument setup - the ED102 limit would have fallen back to 59 850. The rule (and the flat tops) are now stored with the frame.
- Tests: `tests/test_v534.py` (11). GUI drives: AE UMa 04-11 (75 frames; report, CSV, AAVSO notes) and the colour question (10 frames; No = no run, Yes = run).

---

## [5.33.1] — 2026-12-23 — FITS viewer opens again

Changed files: `python/gui_utils.py`, `python/version.py`, `tests/test_v5331.py` (new), `docs/period_analysis_guide.md` (section 7.6), `docs/user_manual.md`, `README.md`.

- **Fixed (regression since 5.29):** the FITS viewer failed to open with `unknown option "-padx"`. `SelectableLabel` is a read-only `tk.Entry`, which has no `padx`/`pady`. The parameters that absorbed them were removed in the 5.29 clean-up as unused, but the status bar of the viewer passes `padx=10`. They are now dropped in the constructor (padding belongs to `pack`/`grid`). The status bar is built on every viewer start, so from 5.29 to 5.33 the viewer failed for every frame; a GUI started before the 5.29 update still had the old code in memory. No GUI drive had opened the viewer since then. Tests: `tests/test_v5331.py` (also builds the whole viewer on a synthetic frame; both tests fail without the fix; 177 tests pass).
- **Corrected (guide 7.6):** the shift between the two NSVS 4892894 minima (04-11 egress vs. 04-13) is 2.95 ± 0.58 min (bootstrap) and therefore significant. Either the minima differ in shape, or P = 0.31364 ± 0.00006 d if they are identical. Before, it was called "within precision", without an error.

---

## [5.33] — 2026-12-23 — Times of minimum (Kwee–van Woerden), extremum fit for any light curve, predicted minima in the planner

Changed files: `gui.py`, `python/period_analysis.py`, `python/planner.py`, `python/planner_tab.py`, `python/version.py`, `tests/test_v533.py` (new; 175 tests pass), `docs/period_analysis_guide.md` (section 7.6), `docs/references.md`, `docs/user_manual.md`, `README.md`.

- **Period Analysis, section 4 "Times of maximum / minimum and O-C":** new button *Times of Minimum (KvW)* and field *half-width* (empty = 0.1 P or 0.03 d).
  - `period_analysis.kwee_van_woerden`: method of Kwee & van Woerden (1956) with the light curve reflected about trial times, a parabola through S(T), and the KvW error. A bootstrap error is also computed, and the larger of the two is used (KvW errors are often too small, Deeg 2021).
  - `period_analysis.times_of_minimum`: without an ephemeris, minima are searched in every night; with a given ephemeris (T0 = primary minimum), the predicted primary and secondary minima are used, with cycle numbers E (.5 = secondary). Only minima with both branches observed are used. A minimum at the start or end of a night is reported as "minimum only partly observed".
  - O − C diagram for minima: filled symbols for primary, open for secondary minima; line or parabola fit as for maxima. Without an ephemeris the bottom plot shows each minimum centred on its time with the mirrored points; the times are also marked in the light curve.
  - *Save Maxima / Minima (CSV)* writes `minima_<name>.csv`: E, type, HJD, error, KvW and bootstrap error, O − C, n, depth.
  - The parsing of the given ephemeris is shared by maxima and minima (`_pa_given_ephemeris`).
- **Extremum of any light curve or part of it** (Period Analysis, section 4; `period_analysis.fit_extremum`):
  - Minimum or maximum light in a time range, selected by dragging over the light curve (SpanSelector) or typed as HJD from/to; no period needed.
  - Methods: polynomial (degree 2–8; any shape, extremum = root of the derivative inside the data), symmetric polynomial (even powers about a fitted T; eclipses, also with one branch partly covered), Kwee–van Woerden.
  - Errors from the fit (σ_T = σ(p′)/|p″| or the χ²(T) curvature, scaled with the reduced χ²) and from a bootstrap; the larger is given. The brightness at the extremum also gets an error. A warning is given when one branch covers less than a quarter of the other.
  - Results are listed and marked in the light curve; a new bottom plot *Extremum fit*; *Save Extrema (CSV)…* writes `extrema_<name>.csv`.
- **Fixed (since v5.29): short HJD forms for dates after 2023.** Times below 10000 were read as HJD − 2450000 and everything up to 2400000 as HJD − 2400000. A current short time such as 11144.4 (HJD 2461144.4) was therefore taken as HJD 2411144.4, 135 years off. The limit is now 30000 (HJD − 2450000 until 2068; HJD − 2400000 for dates after 1941). One helper `_pa_full_hjd` is used for the O − C ephemeris, the literature-model ephemeris and the extremum range.
- **Observation Planner: predicted minima / maxima** (`planner.event_kind`, `predicted_events`, `jd_from_hjd`, `row_events`):
  - New column *Min / Max (GCVS)* with the events while the star is observable, in local time: Min I and Min II (half a period later, circular orbit assumed) for eclipsing binaries; Max for short-period pulsators (P ≤ 5 d).
  - The GCVS epoch (HJD) is converted to the geocentric JD (light time, up to 8.3 min).
  - Option *only targets with a predicted minimum / maximum while observable*; the CSV list gets a column `events`.
  - Check: for W UMa on 2026-04-04, Min II is predicted at 01:57 UT; the partly observed Vespera minimum was at 01:56 UT. With EW, V 6–11, 113 stars on that night have a minimum while observable.
- Tests:
  - NSVS 4892894 (ED102, V, 2026-04-11..13): one complete minimum at HJD 2461144.38616 ± 0.00034, depth 0.65 mag, stable within 0.4 min for half-widths 0.02–0.04 d; two partly observed minima rejected.
  - NSVS 4892894 with the VSX period 0.313326 d as given ephemeris: Min I, O − C +0.03 min; the two partly observed minima are rejected. Predicted minima in the daytime gaps are now skipped without a message.
  - W UMa (Vespera II, TG, 2026-04-04): the minimum at the end of the run is rejected as partly observed.
  - Synthetic eclipses: no bias, and the errors agree with the true scatter.

---

## [5.32] — 2026-12-23 — Vespera II and other colour (OSC) cameras

Changed files: `gui.py`, `python/osc_splitter.py`, `python/filters.py`, `python/time_series.py`, `python/instruments.py`, `python/version.py`, `tests/test_v532.py` (new; 167 tests pass), `docs/user_manual.md`, `README.md`. New instrument setup *Vespera II* in the user's `config/instruments` folder (not in the repository).

- **OSC Channel Split** (Pre-processing):
  - Bayer pattern *auto (header)* (default): from `BAYERPAT` / `COLORTYP`, `ROWORDER = BOTTOM-UP` taken into account (Vespera II: GBRG, checked on the W UMa frames: the two green sub-pixels agree to 0.5 %, blue is the faintest).
  - Option *FILTER keyword*: AAVSO tricolour codes `TG` / `TB` / `TR` (default; files `…_SP_TG.fits`) or plain `G` / `B` / `R`.
  - Missing `EXPTIME`, `FOCALLEN` and `XPIXSZ` are written from the Vespera keywords `EXPOSURE`, `FOCAL` and `PIXSZ` (superpixel: 2 × pixel size); `BAYERPAT` is removed from the split files; `OSCCHAN` and `OSCPAT` record the channel and pattern.
  - 12-bit cameras (Vespera II, `INSTRUME = vespera…`): `SATURATE = 4095` is written, so saturated stars are flagged (the 63000 ADU default would never flag).
  - SIP distortion is rescaled to the half-resolution grid and kept (A'pq = Apq·2^(p+q−1)); before it was dropped. For the Vespera II the distortion is up to 14″ (3 superpixels) at the corners; the split WCS now gives the same sky position as the original to < 0.001″.
- **TG / TB / TR in the photometry** (`filters.photometric_band`):
  - Light Curves and Field Variables offer TG, TB, TR. They are calibrated as V, B, R (comparison-star magnitudes, transformation coefficient, extinction), while the AAVSO report keeps `FILT = TG` etc. (AAVSO DSLR Observing Manual).
  - The light-curve CSV records `filter=V, filter_code=TG`.
  - The Light Curves file selection and the multiband counts keep TG / TB / TR apart from V / B / R.
- **Airmass computed when the header has none** (`time_series.computed_airmass`): from the site (header, else the setup), the target position and the mid-exposure time (Hardie 1962 polynomial). Vespera frames have no `AIRMASS`; the AAVSO `AMASS` column was `na`.
- `instruments.from_header` also reads `PIXSZ`.
- Test: 354 Vespera II frames of W UMa (2026-04-04, 10 s), split + Light Curves in TG with the AAVSO sequence (2 comparison stars): 7.76–8.51 mag (GCVS 7.75–8.48), maximum at HJD ≈ 2461135.50 and a minimum near 2461135.58 at the end of the run, typical error 0.013 mag, airmass 1.09–1.45.

---

## [5.31] — 2026-12-23 — Period Analysis: given ephemeris, literature models, fixed frequencies

Changed files: `gui.py`, `python/literature_model.py` (new), `python/version.py`, `tests/test_v531.py` (new; 161 tests pass), `examples/literature_models/` (new: AE UMa, Hintz et al. 1997 Table 2; Niu et al. 2017 Table 4, 2009–2012), `docs/period_analysis_guide.md` (section 7.5), `docs/user_manual.md`, `docs/references.md`, `README.md`.

- **Phase plot with a given ephemeris** (Period Analysis, new section 5):
  - T₀, P and an optional quadratic term Q (T = T₀ + P·E + Q·E²), entered by hand or taken from the ephemerides stored in a literature model.
  - The data are folded with phase 0 = the predicted maximum. A Fourier fit of the folded points gives the observed maximum and O − C.
  - Saves the figure and a CSV. *Use for O-C* copies T₀ and P to section 4.
- **Literature models:** a published multi-frequency solution in a small CSV file (terms as combinations of base frequencies, amplitudes, phases with their convention, epoch, ephemerides) is compared with the data in one of three modes:
  - *amplitudes and phases fitted*: the frequencies are kept; only the terms the data can separate are fitted (resolution 1/T, ±1/±2 c/d aliases for single-site data, ≥ 6 points per parameter), and the left-out terms are listed;
  - *published shape, phases fitted*: one phase shift per base frequency plus one common amplitude factor;
  - *as published*: zero point only.
  - Base frequencies come from the table or from f1, f2 … of section 3. The window shows the data with the model, the residuals and a phase plot per mode, with a table of the published and fitted amplitudes; it saves PNG and CSV.
- **Example models for AE UMa:**
  - Hintz et al. 1997, Table 2 (typed from the page image; the phase convention m = a₀ + Σ aᵢ sin(2πfᵢ(t − t₀) − φᵢ) was inferred from the 2026 data, because the paper does not print it).
  - Niu et al. 2017, Table 4, 2009–2012 (no phases published; two mislabelled terms corrected: No. 16 = 3f0 − f1, No. 31 = 5f0 − f1). Several printed frequencies are 1 c/d aliases of their combinations, so the combinations are used.
  - The raw tables are in Calibra_dev/literature_tables.
- **Frequencies (section 3):**
  - *keep frequencies fixed (no refinement)* fits given frequencies without changing them.
  - *Add Frequency…* accepts several values (e.g. `11.62558, 15.03117`).
- **AE UMa, 2026 April 11–13:**
  - Niu 2012 model with fitted amplitudes and phases: rms 0.010 mag; f0 amplitude 0.210 mag (2012: 0.218).
  - Niu quadratic ephemeris: O − C = +0.2 min. Hintz quadratic ephemeris: O − C = +15 min (the period decrease of 1997 did not continue).

---

## [5.30] — 2026-12-23 — five open cases of the third code review

Changed files: `python/aavso_tab.py`, `python/faint_target.py`, `python/local_catalogs.py`, `python/neighbours.py`, `python/time_series.py`, `python/version.py` (156 tests pass), `README.md`, `docs/user_manual.md`.

- **C-R4, neighbour correction (PSF):** when the header has no SATURATE / DATAMAX, the saturation level for the PSF fit is now the saturation limit from the Pre-processing settings (× N for a summed stack), as for the comparison-star saturation test. Before, it was 0.95 × the frame's highest pixel, so the core of the brightest star was always masked, saturated or not.
- **C-R7, comparison stars with the same label:** Light Curves and Faint target keep results per comparison star by name (saturation and clipping counts, reference fluxes and magnitudes; in Faint target the measurements themselves). Two stars with the same label (e.g. two AAVSO stars "120") overwrote each other there. The second now becomes "120 (2)" (`time_series.unique_star_names`).
- **D-R7, local catalogues near the pole:** the radius cut uses the exact angular distance (haversine) instead of a flat cos(dec) of the field centre. The search for candidate catalogue files uses the cos of the largest |dec| of the circle, and all RA within 1° of the pole. Away from the pole, the selected stars are the same (checked against astropy on 20,000 random stars at Dec 0°, 30°, +88.5° and −89.3°).
- **D-R9, AAVSO Data shift of your own curve:** the AAVSO median is now taken from the AAVSO points of your own curve's band only. The band is read from the "filter=" line of the Calibra CSV (e.g. "Vmag" becomes V). If the band is unknown and several bands are selected, no shift is computed and a message says so. Before, all selected bands were mixed (e.g. B points against your V).
- **D-K4, local catalogue configuration:** it is read under a lock, and "loaded" is set only after the file was read. Before, a second thread could see an empty configuration (no local catalogues) for a moment.
- Still open from the third review: C-S3 (an option only, because it changes results), D-K5, D-K6 (plausible thread races without effect on results).

---

## [5.29] — 2026-12-23 — GUI, threads, clean-up, speed and references (second code review, sections 2–6; third code review)

Changed files: `gui.py`, `calibra.py`, `python/aavso_data.py`, `python/aavso_tab.py`, `python/apass_dr10.py`, `python/aavso_sequences.py`, `python/aperture_phot.py`, `python/calibration.py`, `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/color_calibration.py`, `python/data_mining.py`, `python/diff_photometry.py`, `python/faint_target.py`, `python/fastphot.py`, `python/field_variables.py`, `python/fits_viewer.py`, `python/globular_fit.py`, `python/gui_utils.py`, `python/instruments.py`, `python/lc_autofill.py`, `python/local_catalogs.py`, `python/master_frames.py`, `python/multiframe.py`, `python/neighbours.py`, `python/nina_export.py`, `python/noise.py`, `python/online.py`, `python/paths.py`, `python/period_analysis.py`, `python/planner.py`, `python/planner_tab.py`, `python/plate_solve.py`, `python/psf_fitting.py`, `python/psf_phot.py`, `python/shift_analysis.py`, `python/spectra.py`, `python/spectra_field.py`, `python/spectrum_window.py`, `python/star_detection.py`, `python/time_series.py`, `python/transforms.py`, `python/two_band.py`, `python/version.py`, `tests/test_calibra.py`, `tests/test_v529.py` (156 pass), `docs/references.md`, `docs/user_manual.md`, `README.md`.

### GUI (section 2)
- Differential Photometry: any failure of the name look-up falls back to the local catalogues (before only NameResolveError).
- Pipeline settings: the "Run Star Detection" and "Display Matplotlib Plots" check boxes are gone (they had no effect); `psf_fitting` no longer calls `plt.show()`.
- Period Analysis: results of an older light curve are dropped when a new one has been loaded meanwhile; invalid numbers in the entries no longer raise errors (`_pa_int`).
- FITS viewer: profile fit of a star with NaN pixels (only finite pixels are fitted).
- Cluster CMD: decimal commas in all number fields.
- Colour coefficients: `color_coefficients.json` is used if it is newer than the instrument setup.
- Data Mining: "cancelled - nothing saved" after a cancel.
- Light Curves: the observer name goes into the CSV header (`observer`, `obscode`).

### Threads and risks (section 3)
- Light Curves, pipeline, faint target and Cluster CMD read all GUI values in the main thread before the worker starts (snapshots: filter keywords, neighbour options, forced-photometry settings, catalogue radius).
- The VSX status line shows the right position (late-binding lambda).
- "Combine selected" in faint-target mode measures missing frames in a worker thread.
- Calibration: a second click while a batch is running is refused.
- Master frames: changing the calibration settings while frames are being calibrated no longer raises KeyError (caches replaced, not cleared).
- FITS viewer: the background threads no longer use the WCS object or Tk.
- Atomic writes: session file, planner priority list; `write_json_atomic` uses a unique temporary file per thread.
- Cloud-only OneDrive files are not opened by the master-frame scan, the File Manager header view or the automatic catalogue radius.
- `cluster_cmd.frame_exptime` closes the FITS file.

### Clean-up (section 4)
- Removed: unused parameters (`coeff_color`, `filter_name`, `observer_name` of the time-series functions; `get_hjd(time_str)`; `read_noise/dark_current/exptime` of `perform_aperture_photometry`; `amplitude_spectrum(e)`; `write_combined_csv(mag_cal)`; `find_hb(v_bright)`; `_rgb_offsets(E_start, it)`; `stored_aavso_sequence(cat_name)`; `do_save(quiet)`; SelectableLabel padx/pady), unused config keys (`calibration_settings`, `flat_already_bias_subtracted` in the pipeline config), `_NEEDS`, `failed_msg`, `ref_markers`, `spectra_field.profile`, unreachable branches in the Period Analysis refit, an always-true `elif`, re-imports, a wrapper function, the second VSX cross-match in Data Mining, the second gain check in the pipeline, the duplicated Stetson URL.
- The FITS viewer computes its zero point in one place (`_zp_sets`); the `_location.peak` function attribute became a return dictionary; `checked_iids()` everywhere.

### Speed (section 5) - identical results unless noted
- Local catalogue rows: column look-up once per file layout, names without a SkyCoord per row, AUID file read once: 0.59 → 0.06 s for 1485 rows.
- Aperture sums with `do_photometry` instead of `aperture_photometry` (Light Curves, faint target, Data Mining): 0.68 → 0.013 ms per call.
- Neighbour PSF: new option "fast PSF" (central 2048 × 2048 px, 25 stars, oversampling 2): 12.2 → 3.6 s per frame; fluxes change slightly, therefore off by default.
- Cluster CMD: the fit runs in the background (on copies of the star data); edits during a fit discard the older result.
- AAVSO Data: HJD computed once per position (20 000 rows: 2.0 → 0.002 s on a redraw); one redraw at start instead of three.
- Data Mining: windowed centroid with separable weights and vectorised sums: 0.39 → 0.27 ms per star (differences ≤ 1e-12 px).
- Differential Photometry: the accuracy pop-out copies the plot instead of running the analysis again.
- Spectra "All stars": only the deblended main order per star: 2.4× faster.
- Two-band transformation: partner search by binary search: 3.4× faster.
- Master flats: normalised once per flat (not per frame).
- Local catalogues near the pole: only the RA tiles of the field (0.3° at Dec 89.5°: 74 instead of 360 tiles).
- Shift analysis and calibration report: one SkyCoord for all stars.

### Fixed after the third review (before the commit)
- Two-band AAVSO reports with ONE comparison star wrote CMAG = KMAG = na (since 5.28): `two_band.solve` now keeps `comp_inst` / `check_inst` (new test).
- Cluster CMD: an early return (e.g. empty "fixed E(B-V)") no longer lets an older fit overwrite the message.
- Light Curves: an invalid latitude no longer leaves the busy flag set ("still in progress" until restart).
- Differential Photometry: the accuracy pop-out no longer leaves a figure in pyplot per opening.
- "Load Last Coefficients": compares with the date of the setup's coefficients (the setup file is rewritten by every session save).

### Comments and references (section 6)
- `docs/references.md`: corrected (Honeycutt, Bevington/Numerical Recipes now cited in the code), added Press & Rybicki 1989, Baluev 2008, Horne 1986, Howell ch. 4, Berry & Burnell, Cantat-Gaudin 2020, Hunt & Reffert 2023, Harris 2010, Lindegren 2018, Pecaut & Mamajek 2013, Bressan 2012, Salaris 1993, the Astronomical Almanac; a list of values without a published source (B polynomial of `gaia_to_vb`).
- Docstrings: FITS viewer (no more "StarID", references), `match_and_calibrate` return values, `combine_processed` tuples, planner Moon accuracy (geocentric), diff_photometry (local copies first).
- In-app texts: About (all tools), Help ("Markdown"), Light Curves (all bands), pipeline (flexible aperture factor), Data Mining (10″).


### Third code review (code_review_2026-12-23.md), done inside 5.29

**Results (planned as 5.30)**
- Light Curves: an import that finds no star clears the old rows and the check-star index; a fixed-position measurement uses the band and catalogue of the run (a multiband run had reset them); the neighbour radius handles RA 0/360; the AAVSO cross-match uses the circular-mean centre and a radius covering all stars; the CSV header lists the calibration files of the run.
- Globular-cluster fit: with E(B-V) and [Fe/H] both given, both are kept (mode "both"; E(B-V) was refitted).
- Cluster CMD: the stack counter of a frame no longer wraps (int32); a Cantat-Gaudin 2020 member file loaded from disk gets the Gaia DR2 parallax zero point (it got DR3); the fit cache key includes the magnitude band.
- FITS cubes: Light Curves, faint target, star detection and shift analysis use the 2-D part of the WCS (every star of a cube failed).
- Light Curves: the FWHM cache key includes the calibration state and the stars (the flexible aperture depended on the run order); the header cache keeps DATE_OBS and the alternative site keys (a cached rerun could give JD instead of HJD).
- Transformations: standards matched one-to-one (a close pair got the same measurement).
- GCVS: a "min" smaller than "max" is read as an amplitude (6.7 % of the SAAF list); stars in several GCVS files are listed once (planner, viewer markers); 'V0533 Cas' = 'V533 Cas' (stored AAVSO sequences under the old name are still found).
- NINA plan: the exposure is computed for every filter, the shortest is used (V,L saturated in L); the "ZP V" field is a magnitude (label fixed; a flux is converted instead of crashing).
- Planner: a manual start before noon belongs to the night of the date; "Add to Priority List" works again (AttributeError); RA "01:60.0" is written as "02:00.0".
- Online: VizieR gets the 20 s timeout (it kept 60 s), the Sesame timeout is no longer raised from 10 to 20 s.
- Local catalogues: duplicate removal treats RA 0 and 360 as the same.

**GUI, threads and files (planned as 5.31)**
- Data Mining: a cancel after phase 3 says that the results were saved.
- Period Analysis: period limits 0 or negative are refused (ZeroDivisionError), decimal commas and "d" accepted, the refit catches invalid limits.
- Combine/regroup is refused while a fixed-position measurement runs (its result replaced the newer groups).
- Worker threads no longer read Tk variables (master library) or index the file list after a slow look-up (plate solving); the Field Variables worker hands its results to the main thread.
- Cloud-only OneDrive files are not opened by: the VSX list, the instrument check after loading, the master list (NCOMBINE, now cached), the master scan, the Cluster CMD frame list (read at Measure), the AAVSO Data session restore.
- Pipeline: image data from the first HDU with data (cubes: first plane); a text AIRMASS works, a missing one is written as empty (was 1.0000); shift analysis message.
- Cluster CMD: a typo in Detection (sigma) shows a message; r_max "4,5" accepted; overtaken fits stop early; the fit cache keeps 32 fits; the measure worker uses a snapshot of the bands.
- Period Analysis: `harmonic_family` with equal frequencies no longer raises.
- Spectrum window: results of an overtaken extraction are dropped; one field model at a time.
- AAVSO Data: session restore resolves the name in a worker; quoted column names recognised.
- Atomic writes (temporary file + replace): catalogue and VSX caches, masters, calibrated frames, color_coefficients.json, cluster caches, table index, AAVSO sequences, star history, instrument setups (new helper `paths.atomic_open`).

**Clean-up, speed, references (planned as 5.32)**
- Removed: `stack_detect(log)`, `calibrate(log)`, `plot_gc(meta)`, `save_aavso_report(check_mag)` and `kmag_ref` (KMAG is the measured check magnitude of each row), `display_plots` (gui → calibra → psf_fitting), `build_epsf(log)`, `_find_for_flat(results)`, `run_differential_photometry(Tb_bv_err)`, `globular_fit.at(E_)`, the `__main__` test block of calibration.py, `online.status`, `lc_autofill.is_offline` (uses `paths.is_cloud_only`), the unused 'validation' column alias, `vars_dict['cmd_refresh']`, the Data Mining `catalog_match` flag, unused `vtype`, local re-imports, the repeated `sys.path.insert`; `checked_iids()` in the last two places; 3.26156 → `LY_PER_PC`.
- Speed: File Manager refreshed once per burst during batch calibration / plate solving (was rebuilt per file); VSX list queries a field once; Data Mining reads the image size from the header; viewer VSX/AAVSO markers in one WCS call (1 s → ms for 3000 variables); planner cluster variables vectorised; Light Curves rerun from the session cache locks the stars at the cached centroid (3 frames: 0 instead of 3 frames read again, identical results); pipeline shift analysis reuses the reference stars of the calibration step and stars are VSX-marked once; Cluster CMD robust fit computes only the peak per E(B-V) (2.65 → 1.45 s, identical), isochrone age with the tree queries done once (0.93 → 0.23 s, identical); local catalogue lines split without csv when they have no quotes (1.5×, 1.34 million lines compared: identical).
- References and texts: master_frames (Howell; Berry & Burnell), psf_phot (Stetson 1987), two_band (AAVSO guide), YBC (Chen et al. 2019), globular fit (Buonanno et al. 1998, Sarajedini 1994 - checked after the commit); time_series module docstring; Data Mining (what Sokolovsky 2017 is cited for); `amplitude_spectrum`, plate_solve, FITS viewer Cluster CMD tab and cluster_cmd work-flow docstrings; Gaia zero-point text (DR2/DR3); help texts (local or online catalogues, Stetson, "Load Last Coefficients"); O-C T0 in short forms (HJD−2450000, HJD−2400000); diff_photometry without the Python-tutorial comments.

---

## [5.28] — 2026-12-22 — Result bugs from the second code review

Changed files: `gui.py`, `python/faint_target.py`, `python/time_series.py`, `python/calibration.py`, `python/plate_solve.py`, `python/planner.py`, `python/planner_tab.py`, `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/globular_fit.py`, `python/aavso_tab.py`, `python/aavso_sequences.py`, `python/color_calibration.py`, `python/fits_viewer.py`, `python/data_mining.py`, `python/spectrum_window.py`, `python/version.py`, `tests/test_calibra.py` (9 new tests, 152 pass), `docs/user_manual.md`, `README.md`.

### Fixed - faint-target / fixed-position mode (two 5.23 fixes had only gone into time_series)
- Frame time from `time_series.frame_start_time`: a date-only DATE-OBS (with TIME-OBS) gave midnight for JD, date and UT (0.9 d off, night groups not split); a header with only MJD-OBS gave JD = NaN (`X,nan,...` in the AAVSO file). Frames without a time are skipped with a message.
- Saturation check: the peak in the aperture is returned by `_forced_flux`; a saturated reference star still gives the position offset, but its flux is not used in that frame (logged per star).
- Relative mode: when a reference star is missing (or saturated) in a group, the summed reference flux is scaled by the share of the missing stars (median over complete frames), as in time_series `_finalise` - the ratio jumped before.
- AIRMASS below 1 or not a number -> NaN, as in Light Curves.

### Fixed - Light Curves
- `ts_publish` used the target, filter, colour, transformation, coefficient, chart, observer and catalogue from the GUI at the time of writing. A Combine / regroup after a multiband run (or after changing filter or target) wrote e.g. R data as the V light curve and overwrote the V files. The values are now taken when the run starts (`_ts_meta_now`) and kept with the run.
- `run_multi_target_photometry` changed the caller's comparison/check-star dicts (frame-1 centroids, `locked`): later fixed-position runs measured against the centroids and the CSV `# star:` lines listed them. It now works on copies.
- Multiband: Cancel during a band ends the whole run without two-band and submission files (the next band's run cleared the flag before).
- "Toggle SUSPECT / OK" writes the CSV, AAVSO report and plot again (before only the plot changed; Period Analysis reads the flag from the CSV).
- `saturation_adu`: summed stacks (stack mode 'sum') without SATURATE/DATAMAX get N x the single-frame limit.
- The header cache keeps JD_SOBJ, so a cached re-run takes the HJD from the same time as the first run.

### Fixed - other
- Field Variables: colour coefficient of the Field Variables band from the instrument setup (the Light Curves value only for the same band); TRANS follows.
- AAVSO data tab: one default phase epoch for all observers (each observer group had its own `min(t)`).
- Period Analysis: the tab keeps the same harmonic frequencies as the phase window (`harmonic_family`).
- AAVSO chart (web): a '&mdash;' in V, B or B-V no longer drops the star; `resolve_auid` finds stars with Dec < 0 (regex without sign); `_num_or_nan` accepts a leading '+'.
- Plate solving: `merge_wcs_cards` removes the WCS keywords of an earlier solution (PC/CD, CDELT, CROTA, SIP) before writing the new one.
- Planner: without a time-zone setting the computer's zone with its daylight-saving rules is used (was today's fixed offset: summer plans made in winter 1 h off); with dusk after midnight the plan is made for the right night.
- Cluster CMD: `combine_equal` frame weights include the transparency scale; the parallax distance uses the zero point of the member list's Gaia release (DR2 -0.029 mas, DR3 -0.017 mas); globular fit: the distance error uses the same R_V = 3.1 as A_V, and a metallicity without isochrone overlap falls back to the nearest grid value (was a TypeError).
- Colour calibration: B/V detections matched one-to-one.
- AAVSO sequences: the repair of pre-5.23 fill-ins only for files without the new format stamp (a real star with B = V lost its B on every load).
- FITS viewer: a VSX name only for a match within 5" (was the nearest variable within 1'); RA wrap at 0h; the frame is calibrated on the fly like everywhere else; cubes use the celestial WCS.
- Data Mining: "Clear Measurement Cache" (ImportError); at least 2 valid frames per star; CST stars are not "Known" and stay usable as comparison stars; cubes use the celestial WCS.
- Spectra: deblended response with the Balmer-refined dispersion.
- AAVSO files with ONE comparison star: CMAG and KMAG are now the instrumental magnitudes (-2.5 log10 net flux) of the comparison and check star, as the AAVSO Extended Format defines them (before: catalogue CMAG, calculated KMAG). The rows carry `comp_inst` / `check_inst` (also in the CSV, combined points and two-band files). Ensembles are not affected.

### Not changed (checked)
- `apass_dr10.already_downloaded`: the cos(dec) handling is consistent (box in coordinate degrees, request radius on the sky).
- Ensemble AAVSO files: CNAME = ENSEMBLE, CMAG = na, KMAG = calculated magnitude of the check star - as the format's ensemble section asks (https://archive.aavso.org/aavso-extended-file-format/#ensemble); unchanged.
- Points flagged SUSPECT stay in the AAVSO file; the flag is visible and the user decides.

---

## [5.27] — 2026-12-22 — Duplicated code merged (code review, section 4)

Changed files: `gui.py`, `python/period_analysis.py`, `python/version.py`, `docs/user_manual.md`, `README.md`.

### Changed (same behaviour, one place each)
- `_info_popup()`: the seven "What does this do?" windows (pipeline, colour, differential photometry, calibration, plate solving, light curves, data mining) - texts, titles and sizes unchanged.
- `_name_checker()` and `_radec_boxes()`: 'Check' of the reference-star and target names and the RA/Dec boxes of Differential Photometry (same widgets, same session keys `ref_*` / `target_*`); the result is passed to the window with `_later` (thread-safe).
- `_diff_position()`: position of the reference star and the target when Differential Photometry starts (manual boxes, name, or id in the catalogue file).
- `checked_iids()`: the ticked files of the File Manager (11 copies of the same list).
- `draw_dm_scatter()` / `set_dm_headings()`: Data Mining RMS diagram and sort arrows (2 copies each).
- `period_analysis.phase_binned()`: median phase curve of the phase-plot window and the Period Analysis tab.
- `run_faint_target` uses `_measure_forced` (the same measurement call was written out twice).
- gui.py: 11 534 -> 11 135 lines.

### Fixed
- Differential Photometry: a manually entered target with the reference star on 'auto' (the default) stopped with UnboundLocalError - a local `SkyCoord` import in the reference-star branch made the name local to the whole function.
- Data Mining: after 'remove suspect' the redrawn diagram had lost the expected-noise curve.

### Not merged (deliberately)
- RA/Dec text formatting: the places use different formats (`hms` / `:` separators, 1 or 2 decimals) for different outputs; they are single astropy calls.
- Colour calibration from a B/V pair and transformation coefficients from a standard field already share the fit (`perform_robust_fit`); the two workflows stay separate.

---

## [5.26] — 2026-12-22 — Speed (remaining items of the code review), shorter manual intro

Changed files: `python/psf_fitting.py`, `python/period_analysis.py`, `python/time_series.py`, `python/spectra_field.py`, `python/calibration.py`, `python/globular_fit.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Changed (all with the same results as before - checked number by number)
- `psf_fitting.refine_coordinates_psf`: the Gaussian fit calls `scipy.optimize.leastsq` directly with astropy's own `Gaussian2D.evaluate` / `fit_deriv` and the settings of `LevMarLSQFitter` (maxfev 100, xtol 1e-7, sigma bound) - same positions and FWHM to the last digit on real frames, 1.3 -> 0.6 ms per star. Used by the pipeline, Light Curves (FWHM per frame) and the faint-target mode.
- `period_analysis.spectral_window`: on regular grids with many points the sums come from astropy's `trig_sum` (extirpolation + FFT; the start frequency in complex weights, because the FFT path is wrong for a negative start) - 3.5 s -> 0.05 s for 7000 points x 30 000 frequencies, equal to 1e-12.
- `time_series.get_hjd` takes arrays; the HJD of all targets of a frame is computed in one call (4 ms instead of 4 ms per target - Field Variables with 30 targets: 0.13 s less per frame).
- `spectra_field.extract`: profile table and expected signals of each neighbour computed once instead of in every column - 0.33 -> 0.19 s per star in a crowded field, identical spectra.
- `calibration.mark_variable_stars`: one array comparison instead of a Quantity per star.
- `globular_fit.fit_globular`: the E(B-V) of the first pass is passed to the second pass as an argument instead of through a module global.

### Documentation
- User manual: the intro paragraph with every version since v1.5 (one 13 000-character line, header still "4.46") replaced by a short table of the development and a pointer to CHANGELOG.md; header shows the current version.

### Tests
- 3 new: Gaussian fit = astropy LevMarLSQFitter, fast spectral window = exact sum, HJD array = scalar calls (143 pass).

---

## [5.25] — 2026-12-22 — Clean-up and references (code review, sections 4 and 6)

Changed files: `calibra.py`, `gui.py`, most modules in `python/`, `tools/catalog_overview.py`, `tests/test_calibra.py`, `docs/references.md` (new), `docs/user_manual.md`, `README.md`; removed: `python/image_calibration.py`.

### Removed
- Unused functions: `master_frames.is_precalibrated`, `plate_solve.plate_solvem` / `plate_solve_files`, `gui_utils.add_treeview_copy_menu`, `planner.compass`, `field_variables.image_field`, `period_analysis.peak_snr` and `ERR_SUFFIX`, `time_series.load_session_cache` / `save_session_cache` / `is_fwhm_cached` / `is_standalone`.
- `time_series_cache_v2.json` is no longer written (about 1 MB after every light-curve run, never read back); `clear_session_cache` still deletes an old one.
- The manual bias/flat branch in `calibra.process_file` (`calibration_settings.enable` was always False) and `python/image_calibration.py` with its test; calibration is done by the master frames (`master_frames.apply_on_the_fly`). The bias/flat path fields stay - the master-frame manual mode uses them.
- The 'L' branch in the light-curve coefficient loader that could not be reached; the dummy pipeline at the end of `gui.py` (running `gui.py` alone now says to start `calibra.py`).
- About 40 unused imports, 36 unused variables, 38 f-strings without placeholders (pyflakes clean apart from intentional tuple unpacks).

### Changed
- All bare `except:` (41) are `except Exception:` - Ctrl+C and exit are no longer swallowed. VizieR rows that cannot be read are counted and reported instead of being dropped silently.
- Windows AppUserModelID `calibra.photometry` (was `google.calibra.v3`).
- About tab: the "Recent changes" list (stopped at v4.46) is read from the version headings of CHANGELOG.md.
- Calibration info pop-up: inputs and outputs describe the master frames and the two modes (on the fly / write files).
- Section comments in `gui.py` name the tabs instead of old tab numbers; the second part of the Settings widgets has a heading; an overview comment at the top of `run_config_gui` (threads, `vars_dict`, tab order, start-up).
- The "Fix #N" labels in `fits_viewer.py` (an issue list that is not in the repository) are removed; the comments stay.

### Documentation
- Docstrings: `process_file`, `run_pipeline`, `match_and_calibrate`, `detect_stars`, `refine_coordinates_psf`, the time-series helpers (`get_cached_measurement`, `_process`, `_finalise`); module docstrings for `plate_solve.py`, `osc_splitter.py`, `gui_utils.py`, `data_mining.py`; `cluster_cmd.isochrone_curve` returns 5 values (docstring corrected).
- Literature references in the code (CCD equation, DAOFIND, ePSF, Moffat, XWIN, catalogues, conversions, transformation and extinction, statistics, period-search methods, Pickles, CCM, Lindegren, Meeus, Bessell, Honeycutt, Sokolovsky, AAVSO Extended Format, BJD_TDB) and the new list `docs/references.md`.
- README main features: Cluster CMD and grating spectra added.

---

## [5.24.1] — 2026-12-22 — No more frozen window during catalogue and AAVSO look-ups

Changed files: `gui.py`, `python/diff_photometry.py`, `python/data_mining.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Changed
- These now run in a worker thread; the window stays responsive and the results (tables, plots, pop-ups) are built in the main thread afterwards. A second click while one is running gives a message instead of a second run.
  - *Colour Calibration* (catalogue look-up),
  - *Differential Photometry* (look-up and calculation; `run_differential_photometry(plot_later=[...])` hands the drawing back),
  - *Get AAVSO Ref Stars* (AAVSO query and catalogue cross-match),
  - *Fetch* of the light-curve target (name resolution, colour from the catalogue; a newer fetch replaces an older one),
  - *Compute Transformation Coefficients*,
  - the list of master frames (at start-up and after each folder change).
- Data Mining: frame zero points as one matrix, the clipped statistics per star without astropy's overhead (same numbers), and the coordinate strings of the table made once instead of on every sort.

### Not changed (checked)
- Light-curve auto-fill after loading frames stays in the main thread (it searches local files and may ask for a folder).
- Grating extraction and PSF photometry: a faster version would change the fit per column or the results.

### Tests
- `test_v5241_diff_photometry_plot_later`. 141 tests pass. GUI driven with copies of the settings: *Fetch* and *Get AAVSO Ref Stars* return at once, the AAVSO window opens when the data arrive, a second click gives the message, the master list fills in.

---

## [5.24] — 2026-12-22 — Thread safety, speed, Stetson fields near the equator

Changed files: `gui.py`, `python/faint_target.py`, `python/local_catalogs.py`, `python/master_frames.py`, `python/multiframe.py`, `python/period_analysis.py`, `python/plate_solve.py`, `python/shift_analysis.py`, `python/spectrum_window.py`, `python/star_detection.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

Items of section 3 (risks) and 5 (speed) of the code review of 2026-12-22.

### Fixed
- **Stetson fields near the equator**: `.pos` files that write the declination with a space after the sign (`+ 0.665…`) lost all those stars - L92 (SA 92), L104 (SA 104), NGC7089 (M 2) and NGC2264 had no standards at all. Now 788, 970, 1445 and 998.
- **Plate solving** writes only the header (`mode='update'`; before the whole file was written anew from HDU 0 - with an empty suffix the raw frame itself) and reads ASTAP's `.wcs` with astropy's card parser (T/F, `1E-04`, `/` inside strings). The fixed 1 s pause per frame is gone (short retries only while Windows still holds the file).
- **Light Curves, worker thread**: settings are read before the run starts (changes during a run no longer affect it); the plot, table and files are made in the main thread (`_in_main`), status lines via `root.after`; an invalid number in the settings gives a message instead of leaving the run "busy".
- **Plate solving / OSC split** change the File Manager list only in the main thread, and find the entry by path (before: by its index at the start of the run).
- **Session load** reads no FITS headers for files it knows (File Manager values with size and time stored in the session) and never opens a cloud-only OneDrive file (it is listed as "cloud-only - not read", or with the values of an earlier read).
- Pop-up plots (plot customiser, accuracy, raw light curve) no longer stay in memory after the window is closed; grating spectra keep at most 2 field models (about 240 MB each) and don't remember failed builds.

### Faster
- Star detection: sky coordinates of all stars in one call, coordinate strings formatted directly (identical to astropy's); same in combined star lists and the shift analysis.
- Faint target: each frame read and calibrated once (up to 1 GB kept between the two passes), FWHM remembered for the session.
- Local catalogues: table index kept in memory (folder checked for new files; before: index file read and every file stat-ed on each query); exact RefCat2 tile range; the readability check of a tile only once per file.
- Master frames: frame headers remembered per session (size and time); calibration settings saved 0.5 s after the last change (before: on every keystroke).
- Output window: queued text inserted in blocks; the log file stays open.
- PDM: frequencies in blocks (same theta).

### Not changed (checked)
- A session memo of catalogue queries was tried and dropped: the answer depends on several settings (local copies, APASS field files of fixed radius, online access), so a cached answer could come from the wrong source.
- Detection itself: photutils' peak finder and the clipped image statistics take about 8 s of a 6248×4176 frame; an exact faster clipping gave only 10 %.

### Tests
- `test_v524_*` (6): Stetson declination with space, coordinate strings vs astropy, `.wcs` merge header-only, PDM, tile range, catalogue index sees a new file. 140 tests pass.

---

## [5.23] — 2026-12-22 — Bug fixes from the code review (results and GUI)

Changed files: `gui.py`, `python/aavso_sequences.py`, `python/aavso_tab.py`, `python/apass_dr10.py`, `python/calibration.py`, `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/data_mining.py`, `python/diff_photometry.py`, `python/faint_target.py`, `python/fits_viewer.py`, `python/globular_fit.py`, `python/instruments.py`, `python/local_catalogs.py`, `python/master_frames.py`, `python/neighbours.py`, `python/noise.py`, `python/osc_splitter.py`, `python/paths.py`, `python/planner.py`, `python/planner_tab.py`, `python/psf_fitting.py`, `python/spectra.py`, `python/time_series.py`, `python/version.py`, `tests/test_calibra.py`, `tools/catalog_overview.py`, `docs/user_manual.md`, `README.md`.

All items of the code review of 2026-12-22 (`R1`–`R26`, `G1`–`G18`).

### Fixed - results
- **Missing magnitudes**: a reference CSV or AAVSO chart star without B−V (or without B) no longer gets B = V (colour 0); a missing V is no longer read as V = 0.0. Stored AAVSO sequences are repaired on loading.
- **RA near 0h/24h**: catalogue matches, the VSX cache distance, field centres (colour calibration, Differential Photometry) and the local-catalogue index test wrap RA correctly.
- **Matching one-to-one**: each reference star keeps only its nearest detection (zero points), and B and V detections are paired both ways (Differential Photometry).
- **Frame times**: `JD`, `MJD-OBS`, `MJD`, `DATE-OBS` (with `T` or space) or a date-only `DATE-OBS` plus `TIME-OBS`/`UT`/`UTSTART`; a frame without a time is skipped with a message instead of getting JD 0. Time-zone offsets in `DATE-OBS` are respected (master selection by date).
- **Airmass**: a frame without `AIRMASS` gives "na" in the AAVSO report (was 1.0); the extinction term still uses 1.0.
- **HJD**: when the HJD cannot be computed the JD is used with a message (was None).
- **Saturated comparison stars** (peak ≥ 95 % of `SATURATE`/`DATAMAX` or of the setup's saturation level) are left out of the ensemble for that frame.
- **Ensemble zero point** (calibrated mode, faint target): weighted mean with an error floor of 0.01 mag and 3σ (MAD) clipping from 3 stars on; the error is never below the scatter/√N.
- **Faint target, combined points**: the zero-point error is no longer divided by √n (it is the same in all frames of a group).
- **AAVSO report**: `KMAG` "na" when the check star was not measured; `#DATE=JD` when HJD is not used.
- **Neighbour subtraction** removes the neighbour's light inside the aperture, not its total light.
- **PSF photometry**: saturation is tested inside the aperture only; a fit that moves the star by more than max(1.5 px, FWHM/2) keeps the detected position.
- **Master frames**: flats with median ≤ 0 are left out; the cache tag includes darks and "flat already bias-subtracted"; filter from file name needs a separator for single letters (`_V_`, not any `V`).
- **Globular-cluster fit**: A_V = 3.1·E(B−V) (Harris catalogue convention); HB peak threshold corrected.
- **Debayer**: R/B fill identical for all four Bayer patterns.
- **Grating spectra**: the cut-out is sized from the tilt guess.
- **Planner**: time grid and transit in UTC (nights across a DST change were off by one hour).
- **AAVSO Data**: short JD forms (< 20000 → +2450000), nights grouped by whole JD; "last" without a number no longer fails.

### Fixed - GUI
- *Run Analysis Pipeline* no longer fails on an invalid field that the run does not use.
- Differential Photometry: min S/N and check-star fields stay editable; target coordinates saved in the session.
- *Load Session* (button and at start) restores everything (instrument setup, calibration, local catalogues, AAVSO IDs, file table).
- *Clear AAVSO Cache & Re-fetch* really re-fetches.
- Period Analysis: preparing new data resets fit, frequencies and plots; invalid harmonics or P ≤ 0 give a message.
- Data Mining: invalid settings give a message before anything changes; the Cancel button is removed after the run; frames without data or WCS are skipped with a message.
- Light Curves: a second click on *Generate Light Curve* or *Multiband Analysis* while a run is going shows a message instead of starting a second run; the Cancel button is hidden after errors too.
- FITS Viewer: files whose image is not in the first HDU, and cubes (first plane); the check star is demoted only if still marked; errors shown in a pop-up.
- Cluster CMD: the E(B−V) field accepts a comma; per-cluster buttons use their own value.
- JSON settings (instruments, master config, local catalogues, APASS log, AAVSO cross-match) are written atomically; renaming an instrument setup only in case works.
- `tools/catalog_overview.py --reduce` refuses the catalogue root itself.

### Tests
- 13 new tests `test_v523_*`; fixture `_star_field` with valid times. 134 tests pass.

---

## [5.22.2] — 2026-12-20 — Light Curves: colour term from the instrument setup

Changed files: `gui.py`, `python/version.py`, `docs/user_manual.md`, `README.md`.

### Fixed
- The *Color Term* field of Light Curves is itself stored per instrument setup. A value copied into a new setup (e.g. the MWT Tv_bv 0.018 in the ED102 setups) stayed there after new coefficients were saved for the setup, and a run with *Apply Color Transformation* used it (AE UMa, ED102: 0.018 instead of −0.0139).
  - Switching setups and *Save to Instrument Setup* (transformation coefficients) now set the field to the setup's coefficient of the light-curve band.
  - Before a run with transformation on, a pop-up asks when the field differs from the setup's coefficient (use setup value / keep / cancel).
- AAVSO comment *RefCat*: when the chosen reference catalogue has no stars in the field and a local copy of another catalogue answered (e.g. Stetson chosen, ATLAS used), the comment names the catalogue used.

---

## [5.22.1] — 2026-12-20 — Filter names Vmag/Bmag with any setup; flat masters per filter name

Changed files: `python/filters.py`, `python/master_frames.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Fixed
- `Vmag`, `Bmag` (and `Umag`, `Rmag`, `Imag`, also with `_`/`-`) are recognised as V, B, … whatever the filter keywords of the active setup are. Before, with a setup using the keywords V/B (MWT, Standard) active when frames were loaded, Light Curves offered "VMAG"/"BMAG" as unknown filters and no V/B frames were found.
- *Build / Update Masters* groups flats by **filter name** instead of band: flats `B` (RGB) and `Bmag` (Johnson) of the same binning and gain give two masters instead of one mixed master. New master flats are named after the filter (`master_flat_Vmag_…`); an existing master named by band (`master_flat_V_…`) with the same filter in its header is still reused, not built a second time.

### Tests
- `test_filter_mag_names_any_keywords`, `test_flat_groups_by_filter_name`; `test_build_masters_and_reuse` expects `master_flat_Vmag_…`.

---

## [5.22] — 2026-12-20 — Master library: masters of all nights in one place, chosen by date

Changed files: `gui.py`, `python/master_frames.py`, `python/instruments.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- **Master library** (*Pre-processing → Master Frames*, row *Master library*; stored per instrument setup): one folder with the masters of all nights, searched to any depth. Suggested layout `<library>/bin<b>_g<gain>/<bias|flats|darks>/<YYYY-MM-DD>/master_….fits`. *Build / Update Masters* copies every built or reused master into the library (copy only, never overwrites, never deletes).
- Masters carry the observing date: `DATE-OBS` = mean date of the input frames (new masters). For masters without it the date comes from `DATE-AVG`/`MJD-OBS`/`JD` or, failing that, from a date in the folder path (`…/2026-11-05/…`, 12 UT).
- **Selection by date**: of all masters that fit (size, binning, gain, offset, filter) the one nearest in time to the light frame is used; on a tie the earlier one. Notes when the flat is more than 3 days or the bias more than 365 days away, or when the flat has no date.
- Flats: an exact filter-name match first (`B` and `Bmag` are different filters on the same wheel), then the same band with a note.
- `master_frames.describe(paths)`: which masters a run uses, how many frames stay uncalibrated, how many have a far flat. Shown as a **pop-up before a light curve / Multiband Analysis** when frames have no master or only a far flat (*OK* runs, *Cancel* stops); written into the CSV header (`# calibration: …`) and the AAVSO report comment.

### Tests
- `test_master_library_nearest_date`: library copy, nearest flat chosen, `describe` counts, copy is idempotent.

---

## [5.21.2] — 2026-12-20 — Instrument setups: focal length and camera gain checked before a run

Changed files: `gui.py`, `python/instruments.py`, `python/noise.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- `instruments.mismatches(setup, header)`: what in the header contradicts a setup (focal length ≥ 8 % off or pixel scale ≥ 10 %, binning, camera gain setting > 2 apart, sensor size ≥ 1 %, camera name).
- Pop-up before *Generate Light Curve* / *Multiband Analysis* also when no other setup fits but the frames contradict the active setup: the differences are listed, *OK* runs, *Cancel* stops. The switch pop-up lists the differences too. Up to 10 frames spread over the list are checked (mixed loads), not only the first and last. A log note when frames are loaded.
- `match_score`: the camera gain setting (FITS `GAIN`) counts (+0.5 / −1.5). The ASI2600 was used at gain 0 (~0.7 e-/ADU) and gain 100 (~0.25 e-/ADU).

### Changed
- Sensor size in the match within 1 % instead of 2 px (binning drops a few columns: 3120 × 2 = 6240 for a 6248 px sensor).
- Gain check (`noise.check_header_gain`): no note when the setup gain is EGAIN × binning². The MWT (MaxIm) and the ASI2600 (NINA) average binned pixels, and EGAIN is given per unbinned pixel. Photon transfer from raw frame pairs: MWT 2x2 1.02, 4x4 4.07; ED102 2x2 1.0, 1x1 0.23–0.26 (gain 100) e-/ADU.
- Test `test_instrument_mismatches_gain_focal`; `test_header_gain_check` extended.

---

## [5.21.1] — 2026-12-19 — Instrument-setup warning before light curves; AAVSO note of combined runs

Changed files: `gui.py`, `python/instruments.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- Pop-up before *Generate Light Curve* and *Multiband Analysis* (once for all bands) when the first or last frame fits another instrument setup clearly better than the active one: *Yes* = switch and run, *No* = run with the active setup (log warning), *Cancel* = do not run. Before, only a note in the sidebar appeared when frames were loaded, and it was easily overlooked.

### Fixed
- `instruments.match_score`: the binning counts (+1 / −1). The 1x1 and 2x2 setups of one camera scored the same, so no hint appeared for V0555 And (ED102, 2x2 frames) run with the 1x1 setup: gain 1.27 instead of 0.25, fixed 5 px aperture. That run came out 0.026 mag fainter with 25 % larger errors. Checked on all indexed light frames: ED102 2x2 / 1x1 and MWT frames all get their own setup.
- Combined normal light curves: the AAVSO note "forced photometry at fixed position; fluxes … summed" was written on every point, also on averaged (centroided) points. Now it is written only on fixed-position points; faint-target runs keep it on all points.
- Tests `test_aavso_notes_per_row`, `test_instrument_match_binning`.

---

## [5.21] — 2026-12-19 — Light Curves: neighbouring stars (catalogue subtraction, PSF photometry)

Changed files: `python/neighbours.py` (new), `python/time_series.py`, `python/faint_target.py`, `python/psf_phot.py`, `gui.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- **Neighbouring stars** (box in the Light Curves tab; calibrated mode; normal and faint-target runs; target, comparison and check stars alike):
  - *Subtract catalogue neighbours*: catalogue stars (reference catalogue, light-curve band) within r_ap + 4 FWHM. Their light inside the aperture is subtracted: flux from the magnitude and the frame zero point, part inside the aperture from a Moffat profile (β = 3, measured FWHM). Neighbours > 5 mag fainter are ignored; 20 % of the subtracted light is added to the error.
  - *PSF photometry*: empirical PSF per frame (cached per frame and FWHM). Cutouts around each star are fitted with the detected stars plus the catalogue neighbours at their catalogue positions; neighbours < 2 FWHM keep their catalogue flux. The flux is the aperture flux with all other stars subtracted. Target and check star are fixed at the position predicted from the comparison stars.
  - Catalogue stars within 1 FWHM count as part of the star. WARNING when the target's centroid is > 1 FWHM from its catalogue position. Log line with the median correction; CSV column `nb_corr_mag` (normal run).
- `psf_phot.psf_photometry`: new options `fixed` (keep positions) and `fixed_flux` (keep fluxes).
- Test `test_neighbour_correction_catalogue_and_psf` (synthetic frame: target plus a neighbour at 1.2 FWHM).

### Fixed
- Faint target: WCS offset from the median of the comparison stars, then the weighted mean of those that agree. Comparison stars with wrong chart positions (two of V0464 Cep, 3–4 px off) put the target and check star 1.3 px off. The check star came out 0.3 mag too faint at 1.0 × FWHM.

### Checked (V0464 Cep, MWT 13 Dec 2026)
- Neighbours: V = 15.3 at 8.9″ and V = 17.4 at 3.8″ (FWHM 3.2″). The centroided run measured the 8.9″ star in B, V and R.
- V: aperture 16.48–16.60 (faint, 1.5 × FWHM); catalogue 16.90–17.07; PSF 16.84–17.03. Check star within 0.03 mag.
- R: catalogue and PSF within 0.02 mag. I: correction 0.01–0.02 mag.

---

## [5.20.1] — 2026-12-19 — Light Curves auto-fill: stars found after the reports were moved

Changed files: `gui.py`, `python/lc_autofill.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Fixed
- Loading CM Cas frames set the name but not the stars: the AAVSO files had been moved from the output folder to another folder, and no extra folder was set. Calibra then left the rows of the previous variable (V0530 Cep) in place. On the next load it kept them, because the name was already right.
  - Rows of another variable are now cleared when no stars are found.
  - "Same variable, rows filled" counts only if a row star is in the variable's stored AAVSO sequence.

### Added
- Calibra's own record of the stars used (`cache/lc_star_history.json`: ensemble and check star per variable and band, written with every calibrated AAVSO report). It is used together with the submission files, and the newer one wins. Moving the reports no longer matters.
- If nothing is found and no extra folder is set, Calibra asks once per session for the folder with the AAVSO reports, saves it in *also search:* and searches again.
- Test `test_lc_autofill_own_record`.

---

## [5.20] — 2026-12-19 — Light Curves auto-fill, multiband temp folder, CMD handbook Figure 1

Changed files: `gui.py`, `python/lc_autofill.py` (new), `python/cluster_tab.py` (comment), `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `docs/CMD_handbook.html`, `README.md`.

### Added
- **Light Curves auto-fill** (`python/lc_autofill.py`). When frames are loaded (File Manager, files or folder):
  - the variable's name from `OBJECT` (trailing band removed) or the file name `RAW-<name>-<exp>-<date>@...`; GCVS zero padding ignored when names are compared (V530 Cep = V0530 Cep);
  - the latest AAVSO submission file of that star (`aavso_*.txt`, output folder plus optional extra folders, recursive, cloud-only files skipped, submission files preferred) gives the ensemble (NOTES "Ensemble of n- ..." or CNAME) and the check star (KNAME);
  - values from the stored AAVSO sequence in the light-curve band; coordinates fetched as with *Fetch*.
  - Option in the *Target Star* box (on by default), with a field for extra folders.
- Test `test_lc_autofill_target_and_last_submission`.

### Changed
- **Multiband Analysis** writes its intermediate files (single-band and grouped light curves, their AAVSO reports and plots, two-band CSVs, reports and plots) to `output/temp`. The output folder receives only the submission file, the summary and the multiband plot.

### Fixed
- CMD handbook, Figure 1: the black-body figure suggested that B−V = 0 belongs to a 5 800 K spectrum. New figure with two panels (black bodies; spectra relative to a 9 700 K black body, with their B−V from Bessell passbands) and a paragraph: B−V = 0 is set by Vega, a flat spectrum has B−V ≈ +0.5.

### Checked
- Multiband I of very red Miras (MWT, 13 Dec 2026, 9 Miras): Calibra's I is 0.11–0.46 mag brighter than an untransformed observer with one comparison star. The difference grows with the colour (−0.13 mag per mag V−I, r = −0.85). A transformed observer shows the same sign against that observer. The comparison values agree (check stars: median −0.02 mag in I), and the I transformation is small (Ti_vi ≈ 0). No code change.

---

## [5.19] — 2026-12-16 — Cluster CMD: globular-cluster fit (HB distance, RGB metallicity, age), crowded cores, joint star list

Changed files: `python/psf_phot.py`, `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/globular_fit.py` (new), `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `docs/CMD_handbook.html`, `README.md`.

### Added
- **Globular-cluster fit** (`python/globular_fit.py`). GUI, section 4: *Fit type: main sequence / globular cluster (HB + giant branch, B-V)*, with *[Fe/H] fixed =* and *HB level V =*.
  - **Distance from the horizontal branch.** The HB level is found automatically (densest horizontal band below the RGB tip, refined from the stars with (B−V)0 ≥ 0) or entered by hand. M_V(HB) = 0.16 [Fe/H] + 0.84 (Harris 2010).
  - **Metallicity or reddening from the red giant branch.** The RGB ridge is compared with the built-in metal-poor PARSEC grid ([M/H] = [Fe/H] + 0.2, 12.6 Gyr):
    - E(B−V) fixed → [Fe/H];
    - [Fe/H] fixed → E(B−V);
    - both free → [Fe/H] from the RGB slope, with a note on the degeneracy.
    - Errors: statistical, plus systematic from ±0.03 mag colour calibration.
  - **Age by the vertical method** ΔV(TO − HB), if the turn-off is measured. Otherwise the fit gives the expected V(TO) and the exposure factor needed, 10^(0.8 (V_TO + 0.5 − V_lim)).
  - Annotated fit panel: HB stars, giants used, isochrone, HB level, (expected) turn-off, depth limit, M_V scale.
  - CSV: the fit text in the header; new column `hb_star`. The default file name is `_gcfit.csv`.
- **Crowded cores, PSF photometry** (`psf_phot.refine_background`):
  - The coarse background map (10 FWHM, stars masked) misses the unresolved core light. It is refined on the residual image (frame minus all fitted stars) with a 2.5 FWHM mesh, only where a coarse check shows a significant excess (3–6 σ).
  - The stars there are refitted; this is iterated twice after the first passes and twice after the residual-image detection.
  - The log gives the corrected area and the maximum correction.
  - Forced photometry (stack positions) now always iterates. New stars from the residual image are added only where the background was corrected.
- **One star list for both bands** (`joint_positions`; GUI section 2, on by default): union of the B and V stack detections (merged within 1.5″).
  - Optional *fainter, if found in both stacks, down to (sigma)*: lower-threshold detections are kept only if they appear in both stacks and lie more than 2 FWHM from listed stars.
- Tests: `test_psf_core_background_refinement_and_negative_flux_model`, `test_combine_equal_frame_weights`, `test_joint_positions`, `test_globular_cluster_fit` (synthetic cluster from the [M/H] −1.6 isochrone).

### Fixed
- PSF photometry, model bookkeeping: a star whose fitted flux became ≤ 0 was subtracted with its negative flux, which added a bright artefact. Neighbouring fits then ran away (fluxes of −6·10^5 in M 2).
- Summed exposures (`combine_equal`): weights per frame (noise ratio from stars with 3 < S/N < 30) instead of per star and frame. Per-star weights favoured low fluctuations and biased faint stars low (M 15 core: B 0.5 mag too faint).
- CMD axis limits from the 0.5–99.5 percentiles plus the selected stars. Single junk measurements no longer stretch the colour axis to −6 … 8.
- The info line counted combined frames for "PSF photometry in n of m frames" (M 15: "2 of 8" instead of "8 of 8").
- Isochrone systematics line: points globular clusters to the new fit type.

### Checked (MWT, 13 Dec 2026, 4 × 60 s in B and V)
- Core, against ATLAS. M 2: V within −0.07 and B within +0.07 mag at all radii (before: −0.71 / −0.97 at the centre). HB level at 1.25–1.75′ is 16.00 (before 15.64; outer 16.15). The radial check suggests 2.0′ (before 2.6′).
- M 15: V within 0.07 mag everywhere; B +0.27 only inside 0.75′. No radial note.
- Joint list, M 2, ring 2.5–10′: stars with σ(B−V) < 0.2 rise from 521 to 747 (detection 4 σ, confirmation 4 σ).
- Globular-cluster fit in the GUI, M 15, ring 2–10′, 635 stars (90 HB, 342 giants):

  | Mode | [Fe/H] | E(B−V) | Distance |
  |---|---|---|---|
  | E(B−V) fixed 0.10 | −2.40 ± 0.06 ± 0.40 | 0.10 | 10.6 ± 0.5 kpc |
  | [Fe/H] fixed −2.37 | −2.37 | 0.095 ± 0.004 | 10.7 kpc |
  | both free | −2.40 | 0.097 | 10.7 kpc |
  | Literature | −2.37 (Harris) | 0.10 | 10.71 ± 0.10 kpc (Baumgardt & Vasiliev 2021) |

  - The turn-off is expected at V ≈ 19.3; σ(B−V) = 0.1 is reached at V ≈ 18.3, so about 16 × the exposure time would be needed.
- M 2 (E fixed 0.06): 12.4 kpc (11.7), [Fe/H] −2.24 (−1.65; colour 0.03–0.05 mag too blue, within the ± 0.44 dex systematic error).
- M 79 (E fixed 0.01, airmass 2.35): 14.5 kpc (13.1), [Fe/H] −1.95 (−1.60).
- PSF time per frame 27 s instead of 16 s (M 15, 5 000 stars). Full test suite passed.

### Documentation
- CMD handbook:
  - Part IV *Globular clusters*: what the CMD shows, HB distance, RGB metallicity/reddening, age by the vertical method and the depth needed, crowded cores;
  - Part V *Walkthrough M 15*, with screenshots, outputs, the fit panel and an annotated CMD, plus M 2 and M 79 for comparison;
  - Tables 9–13, new references.

---

## [5.18] — 2026-12-15 — Cluster CMD: globular-cluster cores, metal-poor isochrones

Changed files: `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/data/isochrones/` (new, 10 files), `tools/make_isochrones.py` (new), `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Fixed
- Globular clusters: the stars of the unresolved core pulled the zero points.
  - In PSF mode only pairs closer than 1 FWHM count as blended, so the many bright core stars entered the calibration with small errors and dominated it.
  - Both the own photometry and the catalogue are blended there.
  - M 2 (MWT, 4 × 60 s B and V): V shifted by 0.16 mag and B by 0.25 mag, colours about 0.1 mag too red; M 15 by 0.05 mag.
- Fit text: the systematics line no longer says the built-in isochrones are only solar. It names the [M/H] choice and says the main-sequence fit does not handle globular-cluster giant branches.

### Added
- `calibrate(..., r_min=None)`: calibration stars only beyond r_min (arcmin). GUI: *only beyond (arcmin)* next to *Calib. stars max error*.
- `radial_check`: the residuals of the catalogue stars against the distance from the centre.
  - If the inner third differs from the outer half by more than 0.05 mag, a note gives the offsets and the radius from which they agree.
  - M 2: 2.7′, M 15: 3.2′ (by hand from the HB level: 2.5′ and 3′). M 38 (open cluster): 0.01 mag, no note.
- Selection: *Distance (arcmin) from … to …*; `select(..., r_min)` leaves the core out of the diagram. The field panel shows the inner circle dotted.
- Built-in **metal-poor PARSEC isochrones**:
  - v1.2S, [M/H] −0.4 to −2.2 in steps of 0.2, log(age) 9.0–10.1 (1–12.6 Gyr), scaled-solar, UBVRI (YBC, Vega);
  - reduced like the solar set: stages 1–7, points 0.01 mag apart along the curve; 10 files, 2.1 MB in `python/data/isochrones`;
  - `builtin_metallicities()`, `read_isochrones(mh=...)`, `parse_mh`; GUI: *PARSEC [M/H]* choice next to the isochrone file;
  - for α-enhanced globular clusters use [M/H] ≈ [Fe/H] + 0.2.
  - Generated with `tools/make_isochrones.py` (CMD 3.9 web interface; download and reduction).
- Test `test_cluster_cmd_core_calibration_and_metal_poor_isochrones`:
  - a synthetic cluster with a core measured too bright: detected, suggested radius 1.5–3′, zero points correct within 0.01 mag with r_min; no note for a field without a core;
  - the metal-poor sets read, and the giant branch of [M/H] −2.2 is 0.25 mag bluer than that of −0.4.

### Checked
- M 2 and M 15 (MWT 2026-12-13, PSF photometry; analysis with scripts outside Calibra). Calibrated beyond 3′, then compared with ATLAS stars beyond 3′: offsets within 0.02 mag, per star rms 0.025 (V) and 0.04 (B−V).
- From the HB level and the giant branch:

  | | V(HB) | Distance | [M/H] at the literature E(B−V) |
  |---|---|---|---|
  | M 2 | 16.15 (Harris 16.05) | 12.0 kpc (Baumgardt & Vasiliev 11.7) | −1.7 |
  | M 15 | 15.97 (15.83) | 11.0 kpc (10.7) | −2.2 |

## [5.17.2] — 2026-12-14 — Grating Classify: per-star fit mask

Changed files: `python/spectral_class.py`, `python/spectrum_window.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Changed
- *Classify* fits each star over its own mask (`classify(..., blend=None, masks=True)`):
  - wavelengths without data (other stars' zero orders masked by the deblending) and wavelengths blended with another spectrum (the deblending's `blend` flags) are left out;
  - each such gap is widened by 8 nm on both sides, where the deblending leaves steps and spikes;
  - up to 3 passes of 4σ clipping against the best template.
  - Before, the fit interpolated across the gaps and fitted the steps and spikes, which pulled some A/B stars to O9–B1 or to K.
- The result has `fit_mask`, `fit_frac` and `n_clipped`. The note "only N % of 388-755 nm fitted (gaps, blends, outliers)" appears below 60 %.
- `response()`: the field stars' gaps are left out (median over the stars with data) instead of interpolated. On M 38 this makes no measurable difference.
- `masks=False` gives the 5.17.1 fit.
- Spectrum window: *Classify* and *All stars (CSV)* pass the blend flags; the CSV header line names the mask.
- New `spectral_class.star_mask(lam, flux, grid, blend, widen_nm=8)`.
- Test `test_spectral_classification_star_mask`: B8 V, A0 V and F2 V with a flagged blend (+80 % light to the red), a masked gap with steps at its edges and a spike. Without the mask: 0.04–0.08 dex too cool; with it: exact; a clean spectrum keeps > 95 % of its points.

### Checked
- M 38 stack, members with SNR ≥ 20 against the own CMD (Calibra functions, the same spectra as for 5.17.1):

  | Neighbour light (n) | 5.17.1: offset, scatter | 5.17.1: within ±1 class | 5.17.2: offset, scatter | 5.17.2: within ±1 class |
  |---|---|---|---|---|
  | < 30 % (87) | −0.05, 0.15 dex | 88 % | −0.04, 0.11 dex | 90 % |
  | 30–100 % (14) | −0.13, 0.18 | 50 % | −0.05, 0.06 | 57 % |
  | > 100 % (9) | −0.23, 0.11 | 44 % | −0.11, 0.23 | 56 % |
  | Single frame, < 30 % (67) | −0.07, 0.11 | 93 % | −0.06, 0.12 | 97 % |

- The analysis fit of the M 38 report (same idea, outside Calibra) gave 86 %, 64 % and 67 %.
- Real spectrum window, *All stars (CSV)* on the stack (G ≤ 14.5, E(B−V) 0.315; 522 stars, 403 classified, 488 s as before). Stars with SNR ≥ 20, within ±1 class of the CMD type, 5.17.1 → 5.17.2:

  | Stars (n) | 5.17.1 | 5.17.2 | 5.17.2 offset |
  |---|---|---|---|
  | Members, clean (93) | 86 % | 94 % | −0.03 dex (scatter 0.16 → 0.12) |
  | Members, ≥ 30 % neighbour light (34) | 50 % | 65 % | −0.07 dex (was −0.17) |
  | Field, clean (94) | 88 % | 91 % | +0.01 dex |
  | Field, ≥ 30 % neighbour light (21) | 57 % | 71 % | −0.07 dex (was −0.17) |

  37 stars get the note "only N % fitted".

## [5.17.1] — 2026-12-14 — Grating Classify: field reddening

Changed files: `python/spectral_class.py`, `python/spectrum_window.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Fixed
- *Classify* in reddened fields gave types that were too cool. The instrument response divided the field stars by dwarf templates of their *observed* colour, so the field reddening was absorbed into the response, and the catalogue colour then fixed each template's reddening. The result essentially repeated the reddened catalogue colour. M 38 (E(B−V) 0.315), 87 clean members: Teff 0.14 dex below the CMD, same class 20 %.

### Added
- `spectral_class.response(..., ebv=0.0)`: the field stars are matched to the dwarf template of colour (B−V)cat − E and reddened by E.
- `spectral_class.classify(..., ebv=None)`: with a field E(B−V), the same reddening is used for every template, so the type comes from the spectrum. `ebv_source` is 'field value'. The catalogue colour is only checked: a note if it differs from template + E by more than 0.25 mag.
- Spectrum window:
  - entry *E(B-V) field* next to *Classify*; remembered per frame (`_FIELD_EBV`) and part of the response cache key;
  - used by *Classify* and *All stars (CSV)*; the summary CSV header records it;
  - notes when no field value is given and for deblended stars with ≥ 30 % neighbour light (`crowd_note`);
  - `parse_ebv`.
- `spectral_class.cmd_type(bv_cat, ebv, templates)`: the type a CMD suggests. (B−V)0 = catalogue B−V − E; the spectral type comes from the mean dwarf sequence (Pecaut & Mamajek, as in the Cluster CMD), Teff from the Pickles dwarfs.
  - *All stars (CSV)* has new columns `bv0_cmd`, `cmd_type`, `cmd_teff` and `dlogT_spec_minus_cmd`.
  - *Classify* adds "CMD suggests …" to the information line when a field E(B−V) is given.
- Test `test_spectral_classification_field_reddening`: field and targets reddened by 0.3 through a wavy response; B8 V, A0 V, F2 V and K0 III recovered within 0.05 dex; a wrong catalogue colour is flagged; entry parsing.

### Checked
- M 38 against the own B/V CMD (Calibra functions, deblended 5.17 spectra, members with SNR ≥ 20):

  | Frame, stars | Offset (dex), old → new | Within ±1 class, old → new |
  |---|---|---|
  | Stack, clean (n = 87) | −0.14 → −0.05 | 79 → 89 % |
  | Single frame, clean (n = 67) | −0.14 → −0.07 | 78 → 93 % |

- Stars with ≥ 30 % neighbour light do worse (stack, 23 stars: 48 % within ±1 class). The old method returned the catalogue colour, which neighbour light does not affect, so these stars now get a note.
- GUI on the M 38 frame:
  - E(B−V) 0.315 entered and remembered;
  - red giant K1 III;
  - *All stars* to G 11: 37 stars, header line with the field value, colour notes for deviating stars.
- *All stars* on the 5-frame stack (G ≤ 14.5, E(B−V) 0.315): 522 stars, 403 classified. Stars with SNR ≥ 20, spectral against CMD Teff:

  | Stars | n | Median Δlog T (dex) | Within ±1 class |
  |---|---|---|---|
  | Members, neighbour light < 30 % | 97 | −0.05 | 86 % |
  | Members, ≥ 30 % | 35 | — | 51 % |
  | Field stars, < 30 % | 90 | −0.00 (scatter 0.08) | 89 % |

- A narrower deblending window does not help. From ±40 to ±10 px the SNR halves and the colour scatter grows from 0.10 to 0.14 mag (single frame).
- All 106 tests pass.

---

## [5.17] — 2026-12-13 — Grating spectra in crowded fields: deblending

Changed files: `python/spectra_field.py` (new), `python/spectra.py`, `python/spectrum_window.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- `spectra_field.FieldModel(data, wcs, stars, px_per_nm, tilt, saturation=None).build(progress)`: the field model of a plate-solved grating frame. It places the catalogue stars (G ≤ 17.5) by WCS, applies a plane correction from ≤300 zero-order centroids, and finds the main side by votes. From bright isolated stars (no star < m+2 within 25 px of the zero or first order) it measures:
  - the trace geometry: a quadratic t(s) whose coefficients are planes in x, y;
  - empirical cross-dispersion profiles in 50 px bins (inverse-distance weighted from the 4 nearest stars);
  - the mean signal per unit 10^(−0.4(m−10)).
  It raises `RuntimeError` with fewer than 20 stars, 8 isolated, 6 traces or 4 profiles.
- `FieldModel.star_at(x, y)`: returns the nearest zero order within 10 px (a clearly brighter one wins), else the star whose main first order passes within 8 px (largest expected signal). Returns `(index, 'zero order' | 'first order')` or `(None, reason)`.
- `FieldModel.extract(i)`: row-wise least squares with the target free, neighbour first orders with ±50 % magnitude priors, m=−1/m=+2 orders with weak priors (0.04/0.015), and sky as constant + slope. Foreign zero orders are masked (radius 6+2.2(14−m), 5–25 px). Returns flux, `blend` (another first order within 4 px and >10 % of the target), `contam` (neighbour light within ±12 px / target) and the neighbours.
- `FieldModel.analyse_star(i)`: a result in the format of `spectra.analyse`, with the main order deblended, SNR from the high-pass noise, Balmer scale, lines, and saturation judged on the star's own trace only. Extra keys: `deblended`, `side`, `star`, `blend_frac`, `contam_med`, `neighbours`, `field_note`. Also added: `neighbour_traces`, `strip_image`, `isolated_with_colour`.
- Spectrum window:
  - checkboxes *deblend* (default on with WCS and catalogue) and *weighted*;
  - the field model is cached per frame/scale/tilt;
  - the click snaps to the catalogued star; falls back to the single-star extraction with a note;
  - middle panel with the image along the spectrum and the predicted neighbour traces;
  - blended wavelengths shaded; information line with neighbour count, blended share, neighbour light (caution above 100 %);
  - *Classify* uses a response from the deblended isolated stars;
  - new button *All stars (CSV)*: magnitude limit, optional classification, `<frame>_spectra_summary.csv` + `<frame>_spectra.csv`.
- `spectra.extract_weighted` and `analyse(weighted=False, tilt_span=0.3)`.

### Changed
- `spectra.analyse`: the tilt is searched within ±0.3° of the Settings tilt, and ±3° only if that fails. In M 38, ±3° locked onto a neighbour for 82 of 230 stars; ±0.3° reduced that to 40, and the flux scatter fell from 0.126 to 0.122 mag (colour 0.255 → 0.210).
- `spectra.write_csv`: new column `blended`, and header lines for deblended/weighted extraction.

### Checked
- M 38 (MWT, 120 s, 9576×6388, ATLAS-RefCat2 5772 stars): field model in 2.4 s from 35 (geometry) / 44 (profiles) stars, trace rms 0.78 px, about 1 s per star. Against Gaia (194 stars), flux / colour scatter:

  | Stars | Flux (mag) | Colour (mag) |
  |---|---|---|
  | All | 0.126 → 0.075 | 0.255 → 0.172 |
  | >30 % contaminated | 0.88 → 0.10 | 1.60 → 0.27 |
  | Clean | 0.071 → 0.080 | 0.150 → 0.142 |

- Profile-weighted extraction was worse in this field (0.190/0.326), so it is off by default.
- *All stars* to G 12: 91 stars, 82 ok and classified (mostly A/F, the red giants K III).
- Test `test_crowded_field_deblending`: a synthetic frame with a target 2 mag fainter than a spectrum 7 px beside it. Deblended flux within 12 % (the single-star gate collects > 1.5×), and clicks on the zero order and on either spectrum pick the right star. All 105 tests pass.

---

## [5.16] — 2026-12-13 — Cluster CMD: isochrones and age; Messier names; handbook

Changed files: `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/data/parsec_isochrones_z0152.csv` (new), `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `docs/CMD_handbook.html` (new), `README.md`.

### Added
- Isochrones and age: `cluster_cmd.read_isochrones(path=None)` reads the built-in PARSEC v1.2S table (Z = 0.0152, UBVRI, log t 6.0–10.05, labels 1–7, thinned; 650 kB) or a CMD 3.x output / CSV of one metallicity. Also added: `isochrone_curve`, and `isochrone_turnoff` (bluest MS point, or brightest below 50 Myr).
- `fit_age(stars, mask, fit, isos, age_fixed=None, alt_fits=None)` uses E(B−V) and (m−M)₀ of the main-sequence fit. For each isochrone it sums the capped squared CMD distance of the selected stars (colour ×4, in units of 0.15 mag, capped at 3). The minimum is refined by a parabola in log t, the error comes from a bootstrap over the stars (near the minimum, ~1 s), and the age is repeated for further fits (E(B−V) ± error). `age_lines()`; the age lines go into `fit_lines` right after the distance, and so into the fit CSV header.
- `plot_fit` draws the isochrone (green, ±0.1 dex dotted) and its turn-off (diamond).
- Tab, section 4: row *Isochrone* (`cmd_iso_on`, `cmd_iso_fit`, `cmd_iso_age`, `cmd_iso_file`); the results are cached with the fit; the text box is taller.
- `cluster_aliases(name)`, `MESSIER_CLUSTERS`, `COMMON_CLUSTER_NAMES`: *Find cluster* translates Messier numbers and common names (M 37 → NGC 2099, Pleiades → Melotte 22, …) for the cache and the VizieR query; the status line shows "NGC_2099 (= M 37)".
- Tests: `test_cluster_cmd_messier_names`, `test_cluster_cmd_isochrone_age` (synthetic 500 Myr cluster recovered within 0.08 dex; CMD 3.x file; plot legend).

### Documentation
- New `docs/CMD_handbook.html`: detailed handbook of the Cluster CMD feature. It covers the astrophysics of CMDs and HR diagrams, with tables of spectral class vs. B−V, T_eff, mass and lifetime, and of turn-off vs. age (PARSEC). It explains the observation and the corrections (calibration, atmospheric and interstellar extinction, error budget) and gives a step-by-step walkthrough with the M 37 sample frames (E(B−V) 0.37, 1 438 pc vs. Gaia 1 452 pc, turn-off age ≈ 0.4–0.55 Gyr). Linked from the README and manual chapter 7b3.


### Checked
- GUI, M 37 sample (3 × 30 s B, V; "M 37" typed; master bias and B/V flats applied on the fly): NGC 2099 found, r = 13.8′; 1,329 stars, 396 calibration stars; E(B−V) 0.365 ± 0.031, 1,429 pc (Gaia 1,452); age 382 Myr (log t 8.58 ± 0.02; 456 / 323 Myr for E ∓/± 0.031); fixed age 500 Myr shown; E(B−V) 0.27 fixed: 596 Myr.
- Bias and flats vs. none (M 37, 460 stars): ΔV +0.0004 (rms 0.0024), Δ(B−V) −0.0002 (rms 0.0013), no radial trend; the flats remove 12–20 % corner vignetting, but the cluster lies in the flat centre (±0.8 %) and the in-field zero points absorb the flat level.

---

## [5.15] — 2026-12-13 — Cluster CMD: series of equal exposures summed

Changed files: `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Changed
- Before, every frame was detected and measured on its own and the magnitudes per star were averaged (weighted mean, offset to the deepest frame). All frames were used, but a star had to be detected in a single frame: stars below the single-frame limit were lost, and faint stars were biased bright (only the frames where noise lifted them above the limit contributed).
- Now frames of one band with the same exposure time (EXPTIME) are a group: detection on their stack, forced photometry on every frame, inverse-variance combination of the fluxes. Groups of different exposure times are combined as before (`combine_band`). Option *series: frames with the same exposure time are summed* (session `cmd_stack_equal`, default on); without it, the old one-by-one mode.

### Added
- `cluster_cmd.stack_detect(paths, ra0, dec0, radius)`: frames reprojected onto the reference frame's circle region (coarse WCS map every 32 px, bilinear `map_coordinates`, in blocks), mean without the per-pixel maximum (>= 3 frames), DAOStarFinder at the detection FWHM and again at the frame FWHM; returns RA/Dec of the stars.
- `measure_frame(..., positions=(ra, dec))`: forced photometry at given positions (no detection; PSF mode without residual-image detections); stars carry `idx`.
- `cluster_cmd.combine_equal(frames)`: flux per second x aperture correction, transparency scale per frame (median ratio of good stars to the first frame), inverse-variance mean, error x sqrt(chi2) when > 2 frames, saturated measurements left out per frame; result is one frame `N x T s band (summed: ...)` with `n_frames`. `frame_exptime(path)`.
- Info text counts all frames of a summed group.

### Checked
- NGC 7790, MeleAstro ED102 2026-12-08, 10 B + 5 V x 60 s, R 4.6', Stetson, setup coefficients: B stack 249 stars vs 156 in one frame; paired 206 (one by one 183); calibration n 37, rms V 0.045 / B-V 0.039 (46, 0.050 / 0.041); bright common stars series - single -0.008 mag, errors equal (0.0149 vs 0.0148); faint stars one by one too bright by 0.03 (error 0.06-0.1) and 0.13 mag (0.1-0.25); transparency scales 0.988-1.019.
- `test_cluster_cmd_equal_exposure_series` (synthetic, 4 shifted frames, one at 85 % transparency: faint stars 0 found in one frame, 39 of 44 on the stack, bias +0.03 mag; scale 1.178 vs 1/0.85); 102 tests pass.

---

## [5.14] — 2026-12-12 — ZAMS for young clusters

Changed files: `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- `cluster_cmd.ZAMS_PARSEC`: zero-age main sequence, 34 rows B3-K7 (0.64-8 Msun), SpT, (B-V)0, M_V, (V-Rc)0, (V-Ic)0. Source: PARSEC v1.2S isochrones (Bressan et al. 2012), Z = 0.0152, YBC bolometric corrections, UBVRIJHK (Bessell), CMD 3.9 web interface (stev.oapd.inaf.it/cmd), retrieved 2026-12-12, log(age) 6.0-10.05 step 0.05; per initial mass (bins of 0.02 dex) the faintest point with label 1 (main sequence); masses > 8 Msun left out (labels mix evolved points), B-V > 1.32 left out (B-V saturates); monotonic; spectral types from B-V via the mean dwarf table.
- `read_sequence('ZAMS')`; GUI *Main sequence: mean dwarfs / ZAMS (PARSEC) - young clusters / file* (session `cmd_sequence_kind`); the systematics note in the fit text depends on the sequence.

### Checked
- ZAMS - mean dwarfs: B-V 0.0 +0.51, 0.3 +0.34, 0.5 +0.27, 0.65 +0.09, 0.9 +0.01, 1.2 +0.06 mag.
- Pleiades (M45, 85 HR23 members, E 0.04, robust): ZAMS A0-F9 135 +- 4 pc = Gaia 135; mean dwarfs A0-F9 160; ZAMS full range 155 (G/K members 0.3 mag below the ZAMS at the Gaia distance). At the Gaia distance the members lie vs ZAMS: B -0.47 (evolved), A -0.13, F -0.02, G/K +0.28 to +0.37.
- NGC 7790 (members): ZAMS 2,243 (E 0.52) / 2,564 pc (E fit), too short - only evolving B/A stars measured; mean dwarfs 2,879-2,901 pc (Gaia 3,269).
- `test_cluster_cmd_zams_sequence`; GUI run (ZAMS option, switching back uses the cached fit); 101 tests pass.

---

## [5.13.1] — 2026-12-12 — Cluster CMD speed

Changed files: `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Fixed
- Robust main-sequence fit slow: the smoothed residual distribution was one Gaussian per star and grid point, for each of 601 reddening values and 100 bootstrap samples - 69 s for M45 (646 stars), redone on every cut change in the GUI thread (window frozen). Now a binned histogram (0.01 mag) convolved with the Gaussian: 1.0 s, same results within ~1 % (M45 members 152 -> 150 pc, NGC 7790 members 2,950 -> 2,901 pc).

### Changed
- GUI: fits already done (same measurement, selection, reddening option, estimator, spectral range, sequence file) are reused - switching cuts back and forth is immediate.
- `fetch_members`: a cached list of the same source whose circle covers the requested one is used and filtered (before: only exactly the same centre and radius, otherwise a new VizieR query with long timeouts while CDS is down).

### Checked
- Timing M45: select 0.003 s, parallax check < 0.001 s, plot 0.2 s, member list from cache 0.00 s, fit median 0.6 s, robust 1.0 s (before 69 s).
- `test_cluster_cmd_member_cache_and_fit_speed`; 100 tests pass.

---

## [5.13] — 2026-12-12 — PSF photometry for globular clusters; robust main-sequence fit

Changed files: `python/psf_phot.py` (new), `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- `python/psf_phot.py`: background map (Background2D, stars masked; fallbacks for dense fields), ePSF from isolated stars with peak S/N >= 30 (oversampling 4/2/1 by number of stars), DAOPHOT/ALLSTAR-like fitter (flux + position per star in a ~3 FWHM box with all other models subtracted, 3 passes, stars from the residual image added with thresholds from the measured PSF residuals), flux in a small aperture on the neighbour-subtracted image, neighbour-light fraction. photutils' grouped PSFPhotometry was not used: it merges a cluster core into one giant group (> 10 min for 600x600 px; ours 1-10 s).
- Cluster CMD: *Photometry: aperture / PSF* (`measure_frame(method='psf')`): small-aperture flux on the neighbour-subtracted image, PSF-fit flux for crowded stars (neighbour light > 10 %), aperture correction to the normal aperture, close pair = neighbour within 1 FWHM, falls back to aperture photometry without 5 PSF stars.
- Main-sequence fit: `estimator='mode'` (GUI *robust*, default on) - peak of the residual distribution, E from the number of stars on the sequence; `spt_range` (GUI *only spectral types ... to ...*); `spt_number`.
- Table CSV (`write_csv(..., fit=)`): (B-V)0, M_abs, e_M_abs, spectral_class, ms_residual, used_in_fit after a fit.

### Fixed
- Systematics note: young clusters lie below the mean dwarf sequence, so their distance is too long (it said too short); manual likewise.

### Checked
- Synthetic: isolated 0.002 +- 0.019 mag; pair at 1.3 FWHM within 0.03 (aperture 0.45 too bright); hidden star 2.5 mag fainter at 1.06 FWHM found.
- NGC 7790 B+V 30+60 s, Stetson: PSF V/B-V residuals 0.013/0.021 (small aperture 0.014/0.020), 49 calibration stars, 68 members usable; E 0.52 -> 3,223 pc (Gaia 3,269). Frame-to-frame scatter (10/30 s vs 60 s) equal to the aperture (B 0.009-0.025, V 0.007-0.021). PSF-fit flux alone had 2-5x the scatter (undersampled FWHM ~2 px) -> small aperture on the neighbour-subtracted image.
- M 3 (ED102 raw 10/30 s, 600x600 px around the core), 10 s vs 30 s consistency: central 30 px bias 0.13 / scatter 0.08 (aperture 0.50 / 0.43); outer 0.00 / 0.05.
- M45 (2026-12-08, B+V 2/5/15 s, 60', ATLAS refcat2): all 646 stars, free E: robust 149 +- 14 pc, E 0.00 (median 242 pc); members 152 pc; Gaia 135 pc. NGC 7790 all stars: robust 2,813 pc (median 1,905).
- `test_cluster_cmd_psf_photometry`, `test_cluster_cmd_robust_fit_field_stars_and_csv`; 99 tests pass.

---

## [5.12] — 2026-12-12 — Crowded fields: close companions, blend flag, small aperture

Changed files: `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/star_detection.py`, `python/data_mining.py`, `python/aperture_phot.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Fixed
- photutils 3.0 changed the default `min_separation` of DAOStarFinder from 0 to 2.5 x fwhm (8.75 px with the 3.5 px kernel): every star within ~9 px of a brighter one was silently not detected, its light went into the neighbour's aperture or annulus. New `cluster_cmd.find_stars` (min separation max(1.2 x fwhm, 2.5 px), works with older photutils) used by `star_detection.detect_stars` (pipeline), `data_mining` and the Cluster CMD. NGC 7790 V 60 s: 6,264 instead of 5,165 stars.

### Changed
- `aperture_phot` blend flag: with detection fluxes, a neighbour counts if it lies within the inner annulus radius and is at most 5 mag fainter, or in the annulus and brighter than the star (before: any detection within the outer radius). Otherwise the extra detections would have flagged 52 % of the stars. NGC 7790 V: zero point unchanged (23.758), rms unchanged; the newly flagged standards were 0.044 mag too bright; standards used 31 instead of 40 (V), 8 instead of 12 (B).
- Cluster CMD: second detection pass with the measured FWHM; close-pair flag (neighbour within aperture + 1.5 FWHM, at most 2.5 mag fainter) replaces the annulus 'blended' flag - excluded from calibration, cut 'without close pairs' (default on); CSV column `close_pair`.

### Added
- Cluster CMD: small aperture (default on, 1.2 x FWHM) with an aperture correction per frame from isolated bright stars (no close pair, no neighbour in the annulus with >= 10 % of the peak, S/N > 30; fewer than 5 -> normal aperture). Info text: median nearest-neighbour distance, close pairs, aperture corrections.

### Checked
- Crowding test NGC 7790 V 60 s (m(2.5 FWHM) - m(1 FWHM) vs nearest neighbour): < 5 px -0.35 mag, 5-8 px -0.009 (tail -0.10), >= 8 px 0; sky annulus unbiased. Stetson standards are isolated (none with a neighbour < 10 px) and cannot test crowding.
- NGC 7790 B+V 30+60 s, members, close pairs removed: small aperture V/B-V residuals 0.014/0.020 (normal 0.016/0.024, 5.11 0.018/0.024); MS rms 0.38 (normal 0.48); distance with E(B-V) 0.52: 3,092 pc = 0.95 x Gaia (normal 2,947; 5.11 2,901).
- `test_cluster_cmd_close_pairs_and_small_aperture` (synthetic image: pair 6 px apart found and flagged, faint neighbour not, aperture correction reproduces the normal aperture within 0.005); GUI run OK; 97 tests pass.

---

## [5.11] — 2026-12-12 — Cluster CMD: main-sequence fit, distance, absolute magnitudes, spectral classes

Changed files: `python/cluster_cmd.py`, `python/cluster_tab.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- `fit_main_sequence`: built-in mean dwarf sequence (Pecaut & Mamajek 2013, rounded; SpT, (B-V)0, M_V, (V-Rc)0, (V-Ic)0) or own CSV (`read_sequence`); shifted along the reddening vector (A_X/E(B-V) = SFD98 Landolt values, R_V = 3.1) and in magnitude; grid in E(B-V) 0-3 (or fixed), true distance modulus = clipped median, score = clipped mean absolute deviation (penalised for clipped stars); 2.5 sigma clipping; bootstrap errors of E, (m-M)0 and distance. Colours B-V, V-R, V-I, R-I.
- Per star: dereddened colour, absolute magnitude + error, suggested spectral class (luminosity class V), residual from the sequence, used flag.
- `parallax_distance`: median Gaia parallax of the selected members (+0.017 mas zero point) - members now keep the parallax of the member list.
- `fit_lines`: results text (E(B-V), A_V, distance moduli, distance in pc and light years, stars used, rms, turn-off star, Gaia check, systematics, warning when E is poorly constrained).
- `write_fit_csv`: included stars with coordinates (deg + sexagesimal), measured and derived quantities.
- Plot: second row with the selected stars, dashed fitted sequence, absolute-magnitude axis (right) and spectral classes B0/A0/F0/G0/K0 (top). Tab: section "4. Main-sequence fit" (fit/fixed reddening, sequence file, fit, remove, save CSV, results window); the fit follows the cuts.

### Checked
- NGC 7790 members (8', B+V 30+60 s): E(B-V) 0.525 +- 0.12 (literature 0.52-0.53), (m-M)0 12.32 +- 0.29, 2,915 +- 364 pc = 9,509 ly; Gaia members 3,256 pc (ratio 0.90 - mean dwarf sequence above the ZAMS for B stars). E fixed 0.52: 2,901 +- 102 pc. Field stars within 3' without membership: ratio 0.76 (contamination).
- GUI run (4.6' circle from *Find cluster*): fit text, CSV (50 members with M_V and spectral class), fixed reddening after the change.
- `test_cluster_cmd_main_sequence_fit` (synthetic cluster E 0.45, (m-M)0 11.0 recovered; evolved stars clipped; CSV; own sequence file); 96 tests pass.

---

## [5.10] — 2026-12-12 — Cluster CMD: colour-magnitude diagrams of star clusters

Changed files: `python/cluster_cmd.py` (new), `python/cluster_tab.py` (new), `gui.py` (tab, sidebar button, build call), `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- Tab *Cluster CMD* (Section 7b3 of the manual): frames in two bands -> all stars in a circle (centre + radius; *Find cluster* from Hunt & Reffert 2023, name resolver or image centre) measured (DAOStarFinder, aperture = FWHM factor x FWHM per frame, local sky, noise model of `aperture_phot`), calibrated with the reference-catalogue stars of the field: X = b + Z + T C, C = (b1 - b2 + Z1 - Z2)/(1 - T1 + T2); T from the instrument setup (missing band coefficient derived from the colour coefficient; pairs B-V, V-R, V-I, U-B, R-I), fitted in the field (colour range >= 0.3) or none; instrumental if no catalogue. Zero points sigma-clipped; final zero points from the stars that pass both bands' clips.
- Frame series per band, also with different exposure times: union of the stars of all frames, offsets to the frame with the most stars from good common stars (S/N > 30, not blended, peak < 80 % of saturation), weighted mean. Saturated measurements are never used (a star saturated in the long frames keeps its short-exposure value; saturated in all frames -> left out, counted in the log); peak > 80 % of saturation used only as last resort and flagged. Saturation level = Settings limit, or `SATURATE`/`DATAMAX` from the header if lower.
- Cluster members: Hunt & Reffert 2023 (J/A+A/673/A114) or Cantat-Gaudin et al. 2020 (J/A+A/640/A1) via VizieR - main server, then the mirrors CfA, IUCAA, NAO (main CDS server answered 404 on 2026-12-12, CfA worked) - cached as CSV in `output/cluster_members`; or a local member file (CSV/TSV/semicolon, RA/Dec in deg or sexagesimal, optional probability and cluster name). Clusters in the area listed (most numerous first), members within 2" marked.
- Cuts (live): magnitude, colour, colour error, distance from the centre, saturated, blended, members only with minimum probability. CMD + field map; CSV with all stars, flags and the selection; diagram as PNG/PDF/SVG.

### Checked
- NGC 7790 (27 Nov, B+V 30 s + 60 s, 8', Stetson, setup MWT SAAF): 730 stars in both bands, 30 calibration stars, residuals V 0.018 / B-V 0.024 rms; 85 of 141 HR23 members measured; members' main sequence at B-V ~ 0.5, Cepheids CF Cas, CEa/CEb Cas at V 10-11. V-R from the same field: residuals V 0.018, R 0.031, V-R 0.028 (Tv_vr derived from Tvr).
- Scripted GUI run with the real main loop (13 frames 10/30/60 s B, V, R): file list restored from the session, *Find cluster*, measure, members, cuts, CSV and diagram saved, switch to V-R.
- `test_cluster_cmd_combine_saturation_and_exposures`, `test_cluster_cmd_calibration_members_and_cuts`; 95 tests pass.

---

## [5.9.3] — 2026-12-06 — Fix: comma in the notes of AAVSO submission files

Changed files: `python/time_series.py`, `python/two_band.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Fixed
- AAVSO rejected the multiband submission file: "Length of names argument (15) does not match number of table columns (16)". The note written by `two_band.submission_report` ("two-band B-V, target colour from the same night") contained a comma, the field delimiter. The note now uses a semicolon, and `save_aavso_report` cleans every text field (target name, filter, CNAME, CMAG, KNAME, KMAG, GROUP, CHART, NOTES: comma -> semicolon, line breaks -> space), so no text can break the format again.
- Stephan's three submission files (UW Cep, TW Cep, V0524 Cas, 27-28 Nov) repaired in place (only that comma replaced; backups kept).

### Checked
- `test_aavso_report_no_commas_in_fields` (commas in name, notes, comparison name, chart; upper limit): every data line has 15 fields. 93 tests pass.

---

## [5.9.2] — 2026-12-01 — Upper limits in the two-band transformation

Changed files: `python/two_band.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Fixed
- `two_band.read_lc` skipped upper-limit rows, so a limit of a faint band (e.g. UW Cep B on 28 Nov, S/N 1.4 with 'Upper limit when S/N <' 2) was in the single-band AAVSO file but missing from the two-band files and the multiband submission file. Limits are now read (mag = limit, no error), transformed like a measurement (dX/db > 0, so the transformed limit is valid), marked `upper_limit` / `mag_limit` and written as `<mag` (MERR na); they are never used as colour partners. Measured rows get `upper_limit=False` (the CSV text 'False' is no longer taken as true). Summary counts the limits; plots show them as open triangles.

### Checked
- Real UW Cep files: B 27 Nov 18.630 +- 0.320 (B+V), B 28 Nov `<18.149` (transformed limit, GROUP 61373) in the submission file; V from B+V only from the measured B.
- `test_two_band_upper_limits`; 92 tests pass.

---

## [5.9.1] — 2026-12-01 — Faint bands in the Multiband Analysis

Changed files: `gui.py`, `python/version.py`, `docs/user_manual.md`, `README.md`.

### Background
V0524 Cas in B (S/N 1-2 per frame): on 44 empty sky positions the centroided Light Curves run gave a point in 71 % of the frames (S/N >= 2 in 15 %) - the aperture drifts onto noise bumps and frames with negative flux are dropped, so a faint band's point is biased bright. Fixed-position fluxes are unbiased (sky S/N mean -0.05, sd 0.91).

### Added
- Box *Combine Frames*: "Multiband Analysis: measure a band at a fixed position when the target's median S/N per frame is below [5]" (`ts_mb_faint_auto`, `ts_mb_faint_snr`, saved with the session).
- `on_run_multiband`: after the normal run of a band, median target S/N per frame and lost frames are checked; below the threshold (or lost frames and median below twice the threshold) the band is run again with *Faint target* on (groups and upper-limit S/N of the Faint Target box), that file is used for the two-band transformations and the submission file, *Faint target* is restored. Summary: WARNING line with the reason and what was done (or a hint when the option is off).

### Checked
- Scripted GUI test V0524 Cas (all 18 frames, 6 chart stars, groups of 4, upper limit when S/N < 1): B flagged (median S/N 1.1) and measured at a fixed position (27 Nov 19.79 +- 0.47, 4 frames; 28 Nov 19.17 +- 0.53), V and R centroided and grouped, no warning for them; submission file B (B+V), V and R (V+R); Faint target off again - all checks passed. 91 unit tests pass.

---

## [5.9] — 2026-11-30 — Multiband Analysis

Changed files: `gui.py`, `python/two_band.py`, `python/two_band_window.py`, `python/time_series.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- **AAVSO submission file** of the multiband analysis (`two_band.submission_report`): the recommended version of every band in one AAVSO Extended file, TRANS=YES, GROUP = night (`night_groups`: points within 0.25 d, label = last 5 digits of the HJD). `save_aavso_report` accepts per-row FILT, GROUP, CNAME/CMAG, KNAME/KMAG and NOTES. The summary says to submit only this file.
- Light Curves: button **Multiband Analysis** (`on_run_multiband`). For every band of the checked frames (V, B, R, I, U, L): filter switched (comparison values and coefficient follow), light curve run, grouped with *Combine in groups of* (`comb_publish`); then two-band B+V, V+R, V+I with the setup coefficients (CSV, AAVSO, plot per pair); summary window + `multiband_<target>_<dates>.txt` + `plot_<target>_multiband_<dates>.png`; recommended version per band = pair with the smallest median colour error; filter restored.
- `on_run_ts(on_done=None)`: callback (Tk thread) when a run has finished or could not start - used to chain the runs.
- `two_band.aavso_reports`, `plot`, `save_plot`, `colour_quality` (moved from / added next to the dialog; the dialog uses them).

### Changed
- On a filter change the transformation coefficient of the new band is taken from the instrument setup (`_coeff_to_band`); without one and with transformation on it is set to 0 (status note). Before, the previous band's coefficient stayed.
- Two-band file names contain the pair: `light_curve_<t>_<band>_2band_<pair>_<dates>.csv`, `aavso_<t>_<band>_2band_<pair>_...` (V from B+V and from V+R no longer overwrite each other).

### Checked
- Scripted GUI test with the real Tk main loop (all CM Cas frames, 6 chart stars, groups of 2, transformation on): grouped V/B/R light curves, two-band B+V and V+R files, AAVSO report, summary file and plot; R run used chart Rc and Tr_vr, B run chart B and Tb_bv; filter restored; no online query; one submission file with B (from B+V), V and R (from V+R), 9 observations, GROUP 61372 (27 Nov, 6 points) and 61373 (28 Nov, 3 points), V values = V from V+R - all checks passed.
- `test_two_band_transformation` extended (pair in file names, AAVSO report TRANS=YES, plot, submission file: both filters, 5 nights -> 5 groups of 2). 91 tests pass.

---

## [5.8.2] — 2026-11-30 — Flag for chart values that disagree with the catalogue

Changed files: `gui.py`, `python/version.py` (also `VERSION_DATE` 2026-11-30, shown in *About Calibra*), `docs/user_manual.md`, `README.md`.

### Background
Comparison of ~100 chart stars in 9 Mira fields with RefCat2 (and RefCat2 with Stetson in NGC 7790): chart Rc/Ic of red stars are 0.05-0.10 mag too bright (slope about -0.1 per mag of V-R / V-I), and single chart values are off by 0.3-0.8 mag (e.g. V0727 Cas 000-BLW-493/494).

### Added
- `chart_cat_diff(star, band)`: chart minus catalogue value of a sequence star (B, V, R, I; L -> V); `AAVSO_FLAG_LIMIT = 0.10`.
- *Get AAVSO Ref Stars*: column `chart-cat <band>`, rows above the limit orange with "!", legend line with the number of flagged stars.
- Import and filter switch: status line (and console) name the imported/switched AAVSO rows above the limit (`CHECK: ...`).

### Checked
- Scripted GUI test with the stored V0727 Cas sequence (offline): filter R -> 7 stars flagged incl. BLW-494 (+0.403), BLW-493, BLW-508; import of 6 stars names BLW-493/494; switch to I names them again (+0.59, +0.83). 7/7 checks. Band-switch test of v5.8.1 still 10/10; 91 unit tests pass.

---

## [5.8.1] — 2026-11-30 — Comparison stars follow the light-curve filter

Changed files: `gui.py`, `python/version.py`, `docs/user_manual.md`, `README.md`.

### Background
Stephan reduces nine Miras with B, V and R frames from the same nights. Selecting the frames by filter already worked (a run uses the checked frames of the *Light Curve Filter*), but the comparison-star values stayed those of the band they were imported for.

### Changed
- `aavso_band_values()`: the band logic of the AAVSO import (v5.7.2) as one helper; the import uses it.
- New `ts_refs_to_band()` (trace on the light-curve filter; `vars_dict['ts_refs_band']` = band of the row values, saved with the session): AAVSO rows -> chart value of the new band (catalogue fallback marked), catalogue rows -> catalogue value (one cached query per field), untagged rows (from the FITS Viewer) -> source recognised by comparing with the chart/catalogue value of the old band and tagged, hand-typed rows kept. Rows without a value are switched off for that band and on again later. Assumed target colour remembered per band.
- Rows sent from the FITS Viewer set the band too.

### Checked
- Scripted GUI test with the stored TW Cep sequence, offline: 5 AAVSO rows + one viewer-style row + one typed row; V -> R (chart Rc, chart V−R; viewer row -> RefCat2 R, tagged [Cat]; typed row kept) -> B (chart B) -> V (original values); target colour 1.6 (V) / 2.9 (R) remembered; no online query. 10/10 checks.
- 91 unit tests pass.
- AAVSO sequences of CM Cas, TW Cep, UW Cep, V0464 Cep, V0475 Cep, V0524 Cas, V0530 Cep, V0727 Cas fetched (with Rc/Ic) and stored with the RefCat2 cross-match.
- Measured with this version (no code change): Tl_bv of the MWT setup from SA92 (Lum/B/V, Stetson standards) = +0.008 ± 0.017 (72 stars) - the luminance band is almost V.

---

## [5.8] — 2026-11-29 — Two-band transformation; band in light-curve file names; catalogue value of the image band in the FITS Viewer

New files: `python/two_band.py`, `python/two_band_window.py`. Changed files: `gui.py`, `python/fits_viewer.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Background
For Miras (V−R 2–4) the transformation term is large (AW Cep: −0.35 mag in R) and needs the target's colour of the same night, not one assumed value.

### Added
- `two_band.py`: reads two calibrated light-curve CSVs (with the v5.6.1 '#' header), pairs points within a window (default 0.5 d, weighted mean of the partner points) and solves C = (b1 − b2)/(1 − T1 + T2), X = b + T·C per point, b = untransformed − T·(mean ensemble colour). The run's own transformation term is removed first. Ensemble colours from the values used in both runs (same star names), else from the catalogue columns. A missing band coefficient is derived from the colour coefficient (Tv_vr = 1 + Tr_vr − 1/Tvr). Check-star values are transformed with the check star's colour.
- Light Curves, box *Coefficients & Metadata*: *Two-band transformation...* opens `two_band_window.py` - files (last light curve + proposed partner), coefficients from the setup or by hand, window, CSV per band, AAVSO reports (TRANS=YES), plot.

### Changed
- Light-curve CSV/AAVSO/plot file names contain the band for all bands except V (V names unchanged). Before, an R run of the same night overwrote the V files.
- FITS Viewer: live measurement and star details show the catalogue value of the image's band first (`_cat_mag_lines`); AAVSO overlay labels show the chart value of the band (Rc/Ic), else V; `_query_catalog` returns U/R/I for sequence stars.

### Checked
- `test_two_band_transformation` (synthetic V+R with known colours, one run with its own transformation; exact recovery; derived coefficient; window) and `test_fits_viewer_catalogue_value_of_image_band`. 91 tests pass.
- Real AW Cep frames (MWT, 27/28 Nov, 6 V + 6 R, chart values, 8 comparison stars): V−R 2.89 (2.84–2.97), R −0.35 mag, V +0.07 mag; dialog scripted end to end (files, AAVSO reports, plot).

---

## [5.7.2] — 2026-11-29 — Rc and Ic from AAVSO charts for R/I light curves

Changed files: `python/calibration.py`, `gui.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Background
Stephan is reducing Miras (e.g. AW Cep) in B, V and R. The VSP parser read only V and B, so R light curves took the comparison values from the catalogue, labelled "ATLAS", and stored B−V as the colour even for R. That was inconsistent with an AAVSO chart ID, and the colour was wrong for the R transformation (Tr_vr needs V−R).

### Changed
- `fetch_aavso_chart_stars`: the VSP request adds `Rc=on&Ic=on`. The columns `Rc` and `Ic` and the errors of V, B, Rc and Ic are parsed (`R_mag`, `I_mag`, `V_err`, …; None where the chart shows "—"). `<th>`/`<td>` with attributes are accepted, and a "—" cell is no longer taken as the star's name.
- *Get AAVSO Ref Stars*: the table shows Rc (AAVSO), Ic (AAVSO) and the catalogue's R.
  - For R/I with source AAVSO, the chart value is imported with colour V−R / V−I from the chart. Without a chart value the catalogue value is used, marked `[ATLAS (no chart value)]`. With source catalogue, the catalogue value is used with the catalogue colour.
  - The colour field of every row is the band's colour, not always B−V.
  - Stored sequences without Rc/Ic are fetched again once for R/I. If AAVSO is not reachable, the old sequence is used.

### Checked
- Real AW Cep VSP page (45′, fetched 2026-11-29): 9 of 10 stars have Rc/Ic. Chart Rc − RefCat2 R = −0.102 ± 0.059 mag.
- `test_vsp_photometry_table_rc_ic` (format of that page).
- Scripted GUI test with the real page, 6/6 checks:
  - The old AW Cep sequence was fetched again with Rc/Ic.
  - 000-BKL-267: R 8.756, V−R 1.395, [AAVSO].
  - 000-BKL-266: no chart Rc, so RefCat2 9.558, marked.
  - The stored sequence now contains Rc.
- 89 tests pass.

---

## [5.7.1] — 2026-11-29 — Gain check against the frame header

Changed files: `python/noise.py`, `python/time_series.py`, `calibra.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Background
All of Stephan's instrument setups still contained the program defaults, 1.27 e⁻/ADU and 3.3 e⁻ read noise. The MWT (ASI6200MM, gain 100) writes `EGAIN = 0.247` e⁻/ADU, and the ASI2600MM Pro at gain 100 is about the same. With the defaults, photon errors were underestimated by about √(1.27/0.25) ≈ 2.3×; magnitudes are not affected. The values were corrected in the setups MWT_SAAF (0.247 / 1.5) and Refractor_ED102 2×2 (0.25 / 1.5). The 1×1 setup is used at gain 0 and was left unchanged.

### Added
- `noise.header_gain` and `noise.check_header_gain`: compare the active setup's gain with the frame's `EGAIN` (also `E-GAIN`, `GAIN_E`; not `GAIN`, which is the gain setting). Beyond 25 % a note is written to the log, once per session per (gain, EGAIN, binning). For binned frames the note says that the effective value depends on how the driver bins.
- Called in `effective_gain` (pipeline, Data Mining), in the light-curve frame loop (also for frames from the session cache, which now keeps `EGAIN` and `XBINNING`) and in `calibra.process_file`.

### Checked
- `test_header_gain_check`: warns once; no warning within 25 % or without `EGAIN`; binned note; `effective_gain` unchanged. 88 tests pass.

---

## [5.7] — 2026-11-29 — Slitless grating spectra in the FITS viewer

Changed files: `python/spectra.py` (new), `python/spectrum_window.py` (new), `python/spectral_class.py` (new), `python/fits_viewer.py`, `gui.py`, `python/instruments.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- **Spectrum window**: in a grating frame, a left click on a star in the FITS viewer opens the window. A grating frame is one whose `FILTER` contains the grating keyword from Settings (default `Grating`; `Star Analyser`, `SA100`, `SA200`, `Grism` are also recognised).
  - Top panel: the cut along the dispersion with m=0 in the middle and the status of m=+1 and m=-1 (ok / weak / outside frame / saturated).
  - Bottom panel: the first order(s) against wavelength, with the lines found marked: Balmer (red); other stellar lines such as Ca II K, G band, He I/II, Mg b, Na D, TiO (purple); telluric O₂ A/B/γ and H₂O (blue). Unidentified dips are shown as grey triangles.
  - Title: catalogue ID with B V R I, x/y, RA/Dec, file, filter, exposure and date.
  - Controls: scale, tilt and gate with *Recompute*; *fit tilt*, *scale from Balmer lines*, *normalised*.
  - Saving: *Save Picture* (PNG/PDF/SVG) and *Save Data (CSV)*, both to `output/spectra/` by default.
- **`python/spectra.py`**, the computation (no GUI):
  - Zero order: `zero_order`, with the plateau centre for saturated stars.
  - Tilt fit (`find_tilt`): maximum first-order light.
  - Curved trace (`fit_trace`): quadratic fit of the transverse centroids.
  - Extraction (`extract`): gate plus side sky.
  - Normalisation, dip finding (only where the continuum is ≥20 % of its maximum, 375–765 nm) and line identification (`LINES`, `identify`).
  - Balmer scale (`balmer_scale`): coarse search ±6 %, Gaussian fits, the worst line dropped while rms > 0.8 nm, accepted if rms < 1 nm.
  - Saturation flags, detection and filling of a dead checkerboard (`dead_checkerboard`, `fill_checkerboard`), CSV export (`write_csv`).
- **Settings → Grating Spectra**: grating keyword, scale (px/nm at bin 1, default 1.99), start tilt (default −1.5°), gate (default ±6 px). These are part of the instrument setup. Also the Pickles library folder (machine-specific, not part of the setup).
- **Classify** (`python/spectral_class.py`):
  - Templates: the Pickles (1998) UVI library, read locally and cached, smoothed to σ = 2.4 nm, in photon units. Each template's synthetic B−V is computed with A0V = 0; missing Teff values are interpolated from B−V.
  - Response (`field_spectra`, `response`): from isolated, unsaturated catalogued stars in the same frame with SNR ≥ 10, each divided by the colour-matched dwarf template; median of the log ratios. Computed once per frame and cached.
  - Fit (`classify`): classes V–III, or all with *incl. supergiants*; CCM89 reddening; E(B−V) tied to the catalogue colour, or free if there is none; telluric bands and > 755 nm masked; score = continuum χ² + normalised-line χ².
  - Result: green model over the spectrum; Teff range of near-equal templates; warnings for SNR < 15 or ambiguity; written to the CSV header.
  - The FITS viewer passes the frame's catalogue stars (`_field_star_list`).

### Background
- MWT + SA200 (200 lines/mm) + ASI6200MM (3.76 µm), Deneb field, 2026-11-28.
- A-star test, ATLAS J204113.18+450722.9 (V 9.70, B−V 0.09):
  - Balmer lines Hα–Hε at 1307.1 / 968.2 / 865.5 / 817.4 / 789.7 px give 1.989 px/nm (0.503 nm/px, rms 0.38 nm). The line goes through the zero order.
  - The grating sits 37.4 mm before the sensor.
  - The tilt is −1.5°; the trace bends by ~12 px over 750 px.
- **Dead checkerboard:** in these frames every other pixel is constant (500 ADU raw = the offset), already in the raw frames. The spectrum tool detects it and fills those pixels from their neighbours.

### Checked
- `test_spectral_classification_recovers_template`: Pickles templates seen through an arbitrary response, with reddening and noise (SNR 80). The response comes from 5 'field stars'; A5V, G5V (E = 0.3) and K4III (E = 0.1) are recovered to 8 % in Teff and 0.08 in E(B−V). It is skipped if the library is not available locally.
- Classify in the real FITS viewer, Deneb 60 s frame, response from 7 field stars, ~16 s:
  - A star → A5III (next A5V), 8450 K, E = 0.
  - G star → G5V, 5590 K.
  - B−V 1.77 → rK5III/M0III, E ≈ 0.39 ("several types fit similarly").
  - B−V 1.13 → rK3III (SNR 12, flagged uncertain).
- Exposure-time relations measured on the 30 s and 60 s frames (first-order peak, SNR against V); table in the manual, Section 8.1.2.
- `test_grating_spectrum_geometry_and_scale`: synthetic frame with tilt −1.5° and Balmer dips, with and without a dead checkerboard. It checks the zero order to 0.3 px, the tilt to 0.15°, the scale refitted from a Settings value 2 % off (1.95 → 1.99), Hα/Hβ/Hγ marked, and the CSV columns. 87 tests pass.
- Real frames:
  - A star: scale from its Balmer lines 1.9925 px/nm (rms 0.16 nm); Hε–Hα, O₂ γ and H₂O marked; m=−1 outside the frame.
  - G star ATLAS J204156.15+452117.4: Hδ, Hγ, Hβ, Mg b and O₂ A marked.
  - Deneb (saturated): zero order at x=4768, y=3183; both orders flagged saturated.
  - A simulated click in the FITS viewer opens the window with the star's RefCat2 ID.

---

## [5.6.1] — 2026-11-29 — Which magnitude scale: viewer and light-curve CSV

Changed files: `python/fits_viewer.py`, `python/time_series.py`, `gui.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Background
V0536 Peg (V, 6 AAVSO comparison stars + check): the light curve was ~0.1 mag fainter than the FITS viewer's live inspection (first frame 13.046 vs 12.928) and than expected from GCVS (V 12.60-13.20). The light curve used the AAVSO chart values, the viewer the catalogue (RefCat2) values of the marked stars; for this field the AAVSO sequence is 0.08-0.11 mag (median 0.097) fainter than RefCat2 V and Gaia V, which agree with each other within 0.01 mag (and with Landolt to ~0.01). Both results are right on their own scale - kept as is (Stephan), but made visible.

### Changed
- **FITS viewer, live inspection**: the calibrated magnitude names its basis - the reference catalogue's values of the marked reference stars (with number and zero point) or the default zero point from Settings. When the viewer is opened from Light Curves and marked stars are ensemble stars there, a second magnitude is given with the **Light Curves values** (e.g. AAVSO) and the difference of the two zero points; the reference panel shows both zero points and both values per star (`_lc_mag_of`, `_zp_sets`, `_cal_lines`). Light Curves passes each star's magnitude and its source label to the viewer.
- **Light-curve CSV (archive information)**: `#` header lines with version, date, target, filter, mode, target colour, transformation, chart, reference catalogue, the catalogue-scale offset and one line per ensemble/check star (position, value used and source, colour used, catalogue ID and catalogue U/B/V/R/I, catalogue source, match distance) (`time_series.comparison_star_records`, `catalogue_offset`, `lc_header_lines`); column `mag_catalogue` (and `mag_limit_catalogue`) = magnitude on the catalogue scale. Calibra's readers (Period Analysis, AAVSO Data overlay) skip `#` lines. Ensemble records carry the source label (`src`) of their row.

### Checked
- V0536 Peg ensemble from Stephan's session against the local RefCat2: offset −0.110 mag (6 stars, matches within 0.06-0.24″), all catalogue values in the header. `test_viewer_zero_point_scales` (V0536 Peg numbers: both zero points, difference +0.109, labels; default-ZP case), `test_light_curve_csv_archive_header` (offset from ensemble stars only, header lines, Period Analysis still reads the CSV). HU Aqr GUI test (8/8) writes the header through the real publishing step. 85 unit tests pass.

---

## [5.6] — 2026-11-29 — Combining frames in any light curve

Changed files: `python/faint_target.py`, `python/time_series.py`, `python/__init__.py`, `gui.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- **Combining is no longer tied to the faint-target option.** New box *Combine Frames* in the Light Curves tab (group size, *Apply Groups*, *Combine Selected Rows*, *Combine Selected (fixed position, faint)*, *Split Selected Rows*, *Single Frames*); it works on the frames of the last run without measuring again.
  - Normal runs: groups are **averaged** (`faint_target.combine_results`): centroided per-frame results averaged in flux space with weights 1/σ², error = max(formal, scatter/√N) from 3 frames on, outlier-flagged frames left out; groups of X with the remainder in the last group (10 frames, X = 4 → 4 + 4 + 2), never across a gap in time.
  - **Fixed-position stretch**: *Combine Selected (fixed position, faint)* measures only the selected frames again with the faint-target method (forced photometry, one aperture, reference-star offset) and sums their fluxes (upper limit below the S/N limit) - the rest of the light curve keeps its normal points (`_measure_forced`, measurements kept for the run).
  - Faint-target runs work as before (fluxes summed for every group).
- Output of a combined normal run: `_combined` in the file names; CSV column `combined` (`average` / `fixed position`), `n_frames`, `t_span_min`.

### Changed
- **Time of a combined point** = middle between the start of the first and the end of the last exposure (Stephan's definition; `faint_target.group_time`) - for averaged groups and now also for faint-target groups (before: exposure-weighted mean of the mid-exposure times; identical for evenly spaced frames). Calibrated per-frame results now carry `exptime`.
- The *Faint Target* box keeps only its own settings (option, aperture, upper-limit S/N).

### Fixed
- **HJD silently replaced by JD**: astropy refuses time conversions when its Earth-rotation table (IERS-A) is more than 30 days old and no newer one can be downloaded (offline / IERS server down, from 29 Nov 2026 on this computer); `get_hjd` then returned nothing and JD was used as HJD (up to ±8 min) - found by `test_hjd_sexagesimal_site`; the planner test failed for the same reason. Stale tables are now accepted (`iers.conf.auto_max_age = None` in `python/__init__.py`); the extrapolated values are good to milliseconds.

### Checked
- `test_combine_normal_points` (groups 4 + 4 + 2, time rule, weighted flux mean, scatter error, outlier left out, single frames unchanged, relative mode). 83 unit tests pass.
- GUI driven by script with 40 MWT frames of HU Aqr (13 Nov) measured normally against three RefCat2 stars, faint option off (8 checks): groups of 4 → 10 points from 38 frames (last group 2), `_combined` file, back to single frames; the six frames of lowest S/N (eclipse, S/N 0.3 … 3.2) combined at a fixed position → one point 19.44 ± 0.24 mag (S/N 4.5), table 33 rows, split again.

---

## [5.5.4] — 2026-11-28 — Transformation coefficients: reasons for missing bands

Changed files: `python/transforms.py`, `python/version.py`, `tests/test_calibra.py`, `README.md`.

### Changed
- `fit_transforms(..., bands=)`: every band supplied gets an entry; a band in which no standard star was measured (U in Stephan's NGC 7790 frames at S/N ≥ 20) was silently missing from the result. The reason now also says how many stars of the list pass the S/N limit and how many of them are standards with a value in that band, with the hint to lower *min. S/N* or take longer / more exposures.

### Checked
- NGC 7790 (MWT, 6 U frames, 150 s in total, Stetson): S/N ≥ 20 - 42 U stars, 0 of them among the 166 Stetson U standards; S/N ≥ 10 - 94 stars, 4 standards (3 usable). Stetson U standards by brightness: U ≤ 14.0: 13 (U−B −0.43 … +0.11), U ≤ 15.0: 24 (−0.45 … +0.63), U ≤ 16.0: 41. 82 unit tests pass.

---

## [5.5.3] — 2026-11-28 — AAVSO chart values by default; APASS behind a browser check

Changed files: `gui.py`, `python/apass_dr10.py`, `python/version.py`, `tests/test_calibra.py`, `README.md`.

### Changed
- *Get AAVSO Ref Stars*: the magnitude source is remembered (session key `aavso_import_source`) and **defaults to the AAVSO chart values** (before: always the user catalogue). The catalogue option names the catalogue that really answered (e.g. "Stetson Standard Fields - here: local ATLAS copy instead of STETSON" for a variable outside the Stetson fields - this is what Stephan saw as "Stetson values"); the status line says which source was imported. The transformation coefficients of the instrument setup do not depend on this choice (they describe the instrument; any comparison-star source on the standard system can be used with them).
- APASS DR10 download: since November 2026 archive.aavso.org answers programs with a Cloudflare browser check (form page 403 "Just a moment...", download script 405). Calibra cannot pass it (and does not try); instead of "HTTP Error 405: Method Not Allowed" it explains this and gives the download page, the field (RA, Dec, radius) and the APASS folder to save the CSV in (used unchanged); automatic downloads pause after such an answer. Download dialog: buttons *Open APASS Download Page* and *Open APASS Folder*.

### Checked
- Real server: 405 / 403 with `Cf-Mitigated: challenge` - new message shown. `test_apass_blocked_by_browser_check` (405 and challenge page, pause). GUI driven by script with Stephan's stored V1090 Per sequence and *Stetson Standard Fields*: default AAVSO chart values, label shows the RefCat2 substitute, imported magnitudes = chart V values (11.070, 11.322), choice kept (4 checks). 82 unit tests pass.

---

## [5.5.2] — 2026-11-28 — Fix: Stetson Standard Fields in the pipeline

Changed files: `python/calibration.py`, `python/fits_viewer.py`, `python/version.py`, `tests/test_calibra.py`, `README.md`.

### Fixed
- The analysis pipeline loads reference stars through `get_ref_stars`, which recognised catalogue names only by the keywords ATLAS, APASS, GAIA, LANDOLT - *Stetson Standard Fields* was taken for a file name ("Error: Reference catalog not found at Stetson Standard Fields", default zero point). STETSON added there and in the two same lists of the FITS Viewer (frame catalogue, per-star look-up). The tests of v5.4/5.5 called `fetch_online_catalog` directly and did not catch it; `test_stetson_standard_fields` now also goes through `get_ref_stars` (fails without the fix).

### Checked
- MWT NGC 7790 with *Stetson Standard Fields*: B 60 s - 94 standards, zero point 23.420 ± 0.008; U 60 s - calibrated against Stetson U (only 1 standard bright enough in one 60 s U frame). 81 unit tests pass.

---

## [5.5.1] — 2026-11-28 — Clearer pipeline messages (first NGC 7790 run)

Changed files: `calibra.py`, `gui.py`, `python/version.py`, `README.md`.

### Background
Stephan's first run on all MWT NGC 7790 frames (U, B, V, R, I; 3×10 s, 2×30 s, 1×60 s) printed "filter 'R' is neither B nor V ... its zero point is not stored as a default" once per frame. In that run the 10 s U and I frames had not been plate-solved yet (their `_wcs` copies were made 11 minutes later): their stars got no sky positions, so they were neither calibrated nor combined - silently (U and I combined from 3 instead of 6 frames).

### Changed
- The note about zero points of U/R/I/L frames (only B and V are kept as defaults) appears once per run, listing the bands.
- WARNING when a frame has no plate solution (no sky positions: no calibration, no combining - plate-solve and load the `_wcs` copy); the combining step names frames it leaves out for this reason.

### Checked
- Zero points of the run scale with the exposure time as expected (each frame has its own zero point - running all exposures together is correct): B 21.517 / 22.708 / 23.457, V 21.839 / 23.022 / 23.775, R 21.256 / 22.427 / 23.180 for 10 / 30 / 60 s; steps +1.19 and +0.75 = 2.5·log(3) and 2.5·log(2); equal exposures agree within ±0.004.
- Full chain on all 30 NGC 7790 frames (plate-solved versions, Stetson standards, combining, transformation coefficients; separate user folder): U/B/V/R/I combined from 6 frames each; 139 Stetson standards measured. S/N ≥ 20 (≥ 50): Tv_bv +0.021 ± 0.006 (+0.018), Tb_bv +0.086 ± 0.012 (+0.092), **Tr_vr −0.173 ± 0.013** (−0.172), Ti_vi +0.009 ± 0.007 (+0.014), Tbv 1.083 ± 0.013, Tvr 1.272 ± 0.019, Tri 0.838 ± 0.011, Tvi 1.011 ± 0.007; check +0.7σ (+0.4σ). U: only 12 of 166 Stetson U standards detected, S/N 3-16 after combining 6 frames - Tu_ub +0.28 ± 0.27 (S/N ≥ 5, 10 stars), not usable; U needs much longer exposures (and U flats). 81 unit tests pass.

---

## [5.5] — 2026-11-28 — Transformation coefficients U B V R I, L to V (step C)

Changed files: `python/transforms.py` (new), `gui.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- `python/transforms.py`: band coefficients Tv_bv, Tb_bv (B−V), Tu_ub (U−B), Tr_vr (V−R), Ti_vi (V−I), **Tl_bv (luminance to V: V − l₀ = Tl_bv·(B−V) + Z)** and colour coefficients Tbv, Tub, Tvr, Tri, Tvi (fit of the instrumental colour against the standard colour, inverted - AAVSO convention as in `color_calibration.py`); weighted robust fits; only standards of the chosen catalogue, matched by position, not saturated/blended, S/N ≥ limit, known variables excluded; extinction-corrected instrumental magnitudes; reasons when a coefficient cannot be determined (too few stars, colour range); consistency check Tbv vs 1/(1 − Tb_bv + Tv_bv); plots.
- *Analysis & Calib → Color*: section **Transformation Coefficients from a Standard Field** - result list per band (filled automatically by the pipeline, combined lists last), standard catalogue (Landolt / Stetson / ATLAS / APASS), min. S/N, search radius from the extent of the measured stars; result window with table, check and plots; **Save to Instrument Setup** (`setup['transforms']`, coefficients not redetermined are kept; JSON in `output/transforms`); *Show Coefficients of Setup*.
- Light Curves: *Load Last Coeffs* takes the coefficient of the light-curve band from the active instrument setup (also Tl_bv for L - light curve on the V scale, AAVSO code CV) and switches *Apply Color Transformation* on; otherwise the B/V file as before. Colour column of the comparison stars and target colour follow the band (U−B, B−V, V−R, V−I); *Fetch* fills them in.
- Differential Photometry: *Load Last Coefficients* takes Tbv, Tb_bv, Tv_bv of the active instrument setup first.

### Checked
- `test_transformation_coefficients`: coefficients recovered from synthetic standards (Tv_bv, Tb_bv, Tl_bv incl. zero point, Tr_vr, Tbv = 1/(1 − Tb_bv + Tv_bv)), refusal with 3 stars / no colour range, storage in a setup keeping earlier coefficients, colour index per band. 81 unit tests pass.
- MWT SA 92 (U 2, B 3, V 3, Lum 2 frames combined; local Landolt): Tl_bv = +0.048 ± 0.013 (25 stars, rms 0.022; +0.053 ± 0.014 with a 25′ radius), Tbv = 1.057 ± 0.023 (1.067 with 25′); Tv_bv = +0.068 ± 0.034, Tb_bv = +0.043 ± 0.031 (−0.017 / +0.017 with 25′ - poorly determined: ~25 standards, B−V 0.3 … 1.4); consistency check +1.7σ; U: 1 standard star with S/N ≥ 20. GUI driven by script: compute, save to setup, Light Curves L loads Tl_bv, R shows V−R (7 checks).

---

## [5.4] — 2026-11-28 — Stetson standard fields, combining frames (step B)

Changed files: `python/multiframe.py` (new), `calibra.py`, `python/local_catalogs.py`, `python/calibration.py`, `gui.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- **Stetson standard fields** as a local catalogue (`local_catalogs.stetson_stars`, `stetson_fields`): a folder with `stetson` in its name in the catalogue folder (Stephan: `C:\Astro\Catalogues\Stetson`), each field a `.pos` + `.pho` pair as downloaded from https://www.canfar.net/storage/list/STETSON/Standards; every pair is used (fields added later automatically; also added to an existing configuration without a rescan); band order from the `.pho` header; a value only with ≥ 5 nights and σ ≤ 0.02 mag, stars with variability index > 0.1 left out. Reference catalogue *Stetson Standard Fields* (local only; outside the fields the local RefCat2 copy). NGC 7790: 444 standards (U 166, B 391, V 444, R 443, I 389); 317 with V < 18 used as reference stars. *Settings*: *Open Stetson Folder* next to *Open Stetson Standards Page* (CANFAR's file services do not answer automated downloads - 404/503 - so fields are downloaded with the browser).
- **Multi-frame photometry** (`python/multiframe.py`, `calibra.combine_processed`): option *Combine frames of the same filter and field (weighted mean per star)* in the pipeline configuration (default on). Frames with the same band and pointing (≤ 10′, RA 0/360 handled) are combined: stars matched by position, frame offsets to the reference frame (most good stars) from the weighted median of the common good stars, weighted mean per star (1/σ², σ incl. offset error and 0.005 mag floor) without saturated/blended/over-peak measurements, rejection > 3σ from the weighted median (≥ 3 frames), error = max(formal, scatter). Output `combined_<object>_<band>_<n>frames_<date>.csv` in the pipeline format plus `n_frames`, `n_measured`, `n_rejected`, `chi2`, `frames_used`; calibrated against the catalogue like a frame (calibration report). Combined B/V lists become the inputs of the colour fit and Differential Photometry; run summary labels them. `process_file` also returns the FITS path.

### Tests
- `test_stetson_standard_fields` (detection, quality cuts, variability, band order, later fields, substitute, existing configuration), `test_multiframe_combination` (offsets recovered independent of the reference frame, saturated measurements and an outlier left out, single-frame star kept, errors, grouping incl. RA 0/360). An outlier test showed that clipping around the mean failed for bright stars (all points looked like outliers) - now around the weighted median. 80 unit tests pass; GUI tests pass.
- MWT SA 92 (U 30+60 s, B and V 10+30+60 s) against the local Landolt tables: offsets B 30 s +0.443 ± 0.004 (55 stars), 10 s +1.535 ± 0.005; V 30 s +0.477, 10 s +1.154 (not simply the exposure ratios - aperture differences between frames are absorbed too). Combined B: 2115 stars (64 from 3 frames), zero point from 24 Landolt stars, scatter 0.050 (single 60 s frame 0.070), calibrated − Landolt −0.000 (robust sd 0.052); V: 1218 stars, 29 stars, −0.002 (0.038); U: 4 Landolt stars instead of 2-3 (U remains weak: zero point ~5.5 mag below B).

---

## [5.3] — 2026-11-28 — U, R, I filters (step A of the UBVRI plan)

Changed files: `python/filters.py`, `python/calibration.py`, `python/local_catalogs.py`, `python/fits_viewer.py`, `python/field_variables.py`, `python/instruments.py`, `calibra.py`, `gui.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Background
Stephan's MWT frames include photometric Johnson-Cousins filters (Baader U, B, V, R, I) besides RGB ('Red', 'Blue'); standard fields SA 92 (Landolt) and NGC 7790 (Stetson). Until now Calibra knew only B, V and L; U/R/I frames were calibrated against catalogue V. Plan agreed: A) bands U, B, V, R, I with catalogue magnitudes, B) multi-frame photometry instead of stacking, C) UBVRI transformation coefficients per instrument setup from standard fields (+ L to V).

### Added
- `filters.classify_band` returns 'U', 'B', 'V', 'R', 'I', 'L' or None: user keywords (*Settings → Filter Keyword Mapping*: new U-, R-, I-Filter Keyword, stored per instrument setup), plain letters, Cousins `Rc`/`Ic`, `Johnson U`, `Bessell R`, `Baader I`, `CousinsI`...; RGB (`Red`, `Green`, `Blue`, `Tri-Color Red`) and Sloan (`Sloan r`, `r'`, `SR`) are never Johnson-Cousins. `classify_filter` (B/V only) unchanged.
- Reference stars carry `U_mag`, `R_mag`, `I_mag` (local copies, VizieR, cache files - older cache files: no value): Landolt B+(U−B), V−(V−R), V−(V−I) (the Landolt reader now keeps U−B, V−R, R−I, V−I and the number of observations); ATLAS-RefCat2 R, I from its Gaia G/BP/RP (`gaia_to_ri`, Riello et al. 2021), else Pan-STARRS g/r/i (`ps1_to_ri`, Tonry et al. 2012); Gaia DR3 Riello; APASS DR10 from Sloan r, i (`sdss_to_ri`, Lupton 2005); explicit `U`/`Rc`/`Ic` columns of own lists win. `band_mag(star, band)`, `BAND_KEYS`.
- Extinction coefficients k_U, k_R, k_I (Settings; defaults 0.55 / 0.12 / 0.08; per instrument setup).
- *Settings → Astro & Catalog*: button and link to Stetson's standard fields (https://www.canfar.net/storage/list/STETSON/Standards).

### Changed
- Pipeline (`calibra.py`, `match_and_calibrate`): U/R/I frames calibrated against catalogue magnitudes in their own band; L stated as V scale; only reference stars with a magnitude in the band are used (also fixes a NaN zero point when B was missing for some stars); clear message and default zero point if the catalogue has no value in that band (e.g. U with RefCat2).
- Light Curves: *Fetch* takes the catalogue magnitude in the light-curve band (message if missing); *Get AAVSO Ref Stars* takes U/R/I from the matched catalogue star (AAVSO chart values are B/V only); extinction per band; File Manager counts U/R/I. FITS Viewer: band of the image incl. U/R/I, exported catalogue magnitude in that band. Field Variables: comparison stars in the band of the frames. AAVSO codes U, B, V, R, I (L: CV) as before.

### Checked
- Conversions against the Landolt standards in the local RefCat2 copy (883 stars; median / robust scatter): Gaia→R +0.008/0.022, Gaia→I −0.008/0.026 (used); Pan-STARRS→R +0.023/0.022, →I +0.017/0.024 (fallback); current V/B from g, r +0.009/0.023, −0.007/0.039. APASS DR10 (38 stars): V −0.032, B +0.027, R −0.044, I −0.078 (Lupton; approximate).
- Pipeline on MWT SA 92 frames (60 s) against the local Landolt tables: B 24 stars, calibrated − Landolt median −0.002 (scatter 0.056, no colour terms yet); V 26 stars −0.003 (0.041); V against RefCat2 −0.027; U: zero point 5 mag below B, only 2 Landolt stars measurable in 60 s (U needs longer / more frames); U against RefCat2: message, default zero point.
- Tests: `test_classify_band_ubvri`, `test_catalogue_ri_conversions` (Riello/Tonry/Lupton formulas, Landolt colours incl. negative ones, `band_mag`); `test_classify_band_luminance` updated ('R' is now Cousins R, 'Red' is not). 78 unit tests pass; GUI tests (comparison-star rows, setups, AAVSO tab) pass.

---

## [5.2] — 2026-11-28 — AAVSO Data tab

Changed files: `python/aavso_data.py` (new), `python/aavso_tab.py` (new), `gui.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Added
- **Tab "AAVSO Data"** (sidebar below Period Analysis, `python/aavso_tab.py`): observations downloaded from the AAVSO International Database - own or other observers.
  - **Files**: current AID download (`#,target,auid,jd,mag,uncertainty,fainterthan,band,type,observer,airmass,transformed`) and classic light-curve-generator CSV (`JD,Magnitude,…,Band,Observer Code,…,Star Name`, `<mag` = fainter than); several files combined, duplicate observations (also within one file) used once; reopened at the next start (`aid_files` in the session). Default folder `<user folder>/input/observations_AAVSO`.
  - **Selection**: star (spellings grouped), bands (AAVSO codes V, CV, TG, SR, …), observers (multi-select; *Only mine* / *All but mine* from the observer code in Settings, own points black), JD range (`61000`, `last 365`), upper limits shown as open triangles but never analysed.
  - **Time**: JD → HJD with the star's position (look-up: local GCVS list, SIMBAD, VSX; or typed RA/Dec), geocentric (the site is not in the file; error < 0.02 s); without a position JD is kept and shown.
  - **Plot**: time or phase (P, epoch), colour by observer or band; **own Calibra light curves** as overlay with the zero-point difference on common nights (AAVSO median − own median), optionally applied.
  - **Send to Period Analysis**: one data set per observer and band (default; 'subtract the mean of each file' switched on), per band, or one set. **Save Selection as CSV**.
- `python/aavso_data.py`: `read_aavso`, `read_files`, `is_aavso_file`, `summary`, `select`, `jd_to_hjd`, `to_light_curve_sets` (format of `period_analysis.read_light_curve`), `write_csv`, `band_code`.

### Changed
- Period Analysis → *Load Light Curve(s)…*: AAVSO download files are opened in the AAVSO Data tab (they contain several stars, bands and observers; before they were read as one mixed light curve).

### Tests
- `test_aavso_download_files`: both formats, grouping of names, band codes, upper limits (`fainterthan`, `<15.0`), duplicates across files, selection, JD → HJD, data sets for Period Analysis (time column, values, errors), CSV export readable by Period Analysis.
- Stephan's download (12 829 rows, NSVS 4156098 and V1090 Per, 2011–2026): 12 657 observations (172 exact repeats in the file), read in 0.2 s; GUI driven by script: V1090 Per V 4446 observations from 6 observers in HJD → 6 data sets in Period Analysis, mean subtraction on; own light curve overlaid. 76 unit tests pass.

---

## [5.1] — 2026-11-28 — Up to 20 comparison stars

Changed files: `gui.py`, `python/time_series.py`, `python/version.py`, `docs/user_manual.md`, `README.md`.

### Added
- **Light Curves → Ensemble Reference Stars: up to 20 rows** (before: 5). Five rows are shown at first; **+ Add Star** shows the next one (disabled at 20, "N of max. 20 rows shown"). All 20 rows exist from the start (values saved in the session and target setups as `ts_ref_0…19_*`); the number shown is `ts_ref_count` (saved as well, default 5).
- Per row: **Reset** (empties the row, row stays) and **Remove** (rows below move up one place with name, magnitudes, coordinates, *Use* and check-star setting; one row fewer shown; confirmation for a filled row; at least one row stays). *Use* (on/off) and *Check* as before. Hidden rows are always empty and never used.

### Changed
- Everything that filled or read 5 rows now handles the rows shown / up to 20: Generate Light Curve (ensemble and check star from the rows shown), FITS Viewer (stars marked there → rows, more than 20 → status message; snapshot of configured stars for keeping names/magnitudes), Get AAVSO Ref Stars (up to 20 selected stars imported, the rest reported), Data Mining *Send to Light Curves*, *Reset Ensemble* (all rows, back to 5), rounding of magnitudes in rows 10–20 (`tidy_numbers` pattern `ts_ref_\d+_`).
- **Open Target Setup** clears all rows first: a setup holds only its own rows (earlier setups: 5), so stars of the previous target can no longer remain in rows 6–20. After loading a session or setup every filled row (and the check star) is shown.
- Light-curve preview: the *Ref:* toggles wrap after 6 per line; plot colours for 20 comparison stars (8 named colours as before, then tab20).

### Tests
- GUI checked by driving the real window (separate user folder): 5 rows at start, 20 rows/Remove/Reset buttons, Add up to 20 and disabled, Remove moves rows up (values, *Use*, check star follows its star; removing the check star → no check star), Reset, at least one row; session with 12 rows → 12 shown; opening an old 5-row setup over 12 rows leaves exactly its 5 stars (17 + 6 checks). Unit tests: 75 passed.

---

## [5.0.1] — 2026-11-18 — Local catalogues really first, Landolt CDS tables, Windows fixes, no FITSFixedWarning

Changed files: `python/__init__.py`, `python/calibration.py`, `python/local_catalogs.py`, `python/field_variables.py`, `python/version.py`, `tests/test_calibra.py`, `docs/user_manual.md`, `README.md`.

### Background (check requested by Stephan)
Online catalogue services other than the APASS DR10 download do not work from Stephan's computer (VizieR answers `404 Not Found`), so any look-up that asks them before the local data only fails or waits. Check with Stephan's real catalogue folder (`C:\Astro\Catalogues`) at HU Aqr, online access replaced by counters: ATLAS-RefCat2, APASS, Gaia DR3 and Landolt were already answered locally (v4.46 order works), but
- the local **Gaia DR3** folder is the binary Cartes du Ciel catalogue (73 271 `.dat` files, `gaia.hdr` = `CDCSTAR1`), which Calibra cannot read. Every reference-star list (Gaia cross-match for labels) and every Gaia look-up checked all 73 271 files again and found nothing: **~30 s extra per reference-star list**;
- the local **Landolt** folder holds the original CDS tables (fixed-width `table2.dat` + `ReadMe`, VizieR downloads `*.dat.txt`) - not readable either (same fallback to RefCat2 as before; now read, see Added);
- **VSX** (known variables) asked VizieR first and used the local GCVS list only after VizieR had failed;
- loading the local **GCVS lists** (70 129 rows) took ~27 s at the first use in a session (one astropy `SkyCoord` per row).
The five look-ups took more than 5 minutes; now 0.5–2 s each, no online request.

### Changed
- **Known variables (VSX)**: with *Prefer local catalogues* on, the local GCVS list is used **before** VizieR (order: local VSX copy → cache → local GCVS list → VizieR → GCVS list if VizieR fails). The GCVS list holds fewer variables than VSX; without a GCVS list VizieR is asked as before; option off → VizieR first as before.
- **Local catalogue copies that cannot be read** (no star from any of their files) are marked `unreadable` in `config/local_catalogs.json`, reported once in the console and shown as *FORMAT NOT READABLE, not used* in the Settings list; they are skipped from then on (`has_local` false, local RefCat2 used in their place). Choosing/rescanning the catalogue folder clears the mark.
- **Sexagesimal coordinates** (`21 07 58.2` / `-05 17 40`) of GCVS and target lists are converted without astropy (identical values for all 70 129 rows of Stephan's lists, sign of `-00 ..` kept; other forms still via astropy): first GCVS look-up of a session ~1 s instead of ~27 s.

### Added
- **Landolt standard stars from the original CDS tables** (`local_catalogs.landolt_stars`): raw fixed-width tables read with astropy's `cds` reader and the `ReadMe` of the same folder, VizieR/CDS downloads (`#Table:` + `|` columns, multi-row headers, `<Vmag>`) parsed directly; only tables with V and B−V. A star in several publications is used once, newest first (Stephan's folder: 1992 526 + 2009 595 + 2013 335 rows, raw and download copies → **946 stars**); 1992 positions are up to ~30″ off and some stars were renamed (`92 311` → `92 312`): same star = same name without `BD`/`HD` within 60″, V within 0.03 mag within 30″, or any two within 2″. A field without Landolt stars counts as not covered (local RefCat2 substitute). Settings list: "946 standard stars from the CDS tables"; an `unreadable` mark from the first 5.0.1 build is cleared. Real data, SA 92: 27 standards in 0.6 s from the local copy.

### Fixed
- Frames with old-style WCS headers (e.g. MaxIm DL: `RADECSYS` instead of `RADESYS`, `DATE-OBS` without `MJD-OBS`) printed astropy warnings such as `FITSFixedWarning: RADECSYS= 'FK5' the RADECSYS keyword is deprecated, use RADESYSa` and `'datfix' made the change 'Set MJD-OBS to … from DATE-OBS'`. They were silenced only in some modules (Data Mining, Field Variables, light curves, star detection), not in the main pipeline, FITS Viewer, plate solving, shift analysis, instrument setups and parts of `gui.py`. The warning only reports keywords astropy repaired while reading the header; WCS and times were always correct. It is now silenced once for the whole program in `python/__init__.py` (only this warning type; other astropy warnings are still shown).

- Windows (first test run on Windows): `field_variables` left a FITS file open when checking for an extension (now closed at once - Windows does not allow overwriting open files).

### Tests
- `test_fits_fixed_warning_silenced`: header with `RADECSYS` and `DATE-OBS` only; no warning after `import python` (checked in a separate Python process). Without the change both warnings appear.
- `test_unreadable_local_catalogue_and_vsx_gcvs_first`: binary Gaia folder marked once, saved, shown in Settings, skipped without checking files, RefCat2 used instead, mark cleared by a rescan; VSX from the local GCVS list without VizieR (online allowed), VizieR first with the option off. Fails on v5.0.
- `test_parse_coordinates_fast_path`: values identical to astropy, `-00` declinations, other forms.
- `test_landolt_cds_tables`: raw table + ReadMe and `|` download, 1992/2009 duplicate and renamed star kept once (2009 values), position-only table ignored, B = V + (B−V), field without standards → not covered, old mark cleared.
- Three tests failed on Windows (passed on Linux): `test_build_masters_and_reuse`, `test_master_frames_from_type_folders` (the test kept the master memory-mapped while it was rebuilt - `WinError 32`; now read with `memmap=False`) and `test_catalog_overview_tool` (replaced a double instead of a single backslash). 75 tests pass on Windows.

---

## [5.0] — 2026-11-18 — Repository for GitHub, user folder

First version published in the reorganised repository on GitHub (the earlier repository history was replaced). Same photometric methods and results as v4.46; what changed is where things are and how Calibra is presented and installed.

- New repository layout: manuals in `docs/` (`photometry_user_manual.md` → `docs/user_manual.md`, `docs/period_analysis_guide.md`), example data in `examples/` (simulated HADS light curve; three raw MWT frames of HU Aqr, 2026-11-01).
- Program modules folder renamed `photometry/` → `python/` (all imports changed: `from python.<module> import …`); folders named `photometry_*` hold data and results only.
- `full_photometry_pipeline.py` removed (outdated, replaced by Calibra).
- Added `LICENSE` (GNU GPL v3), `requirements.txt`, `.gitignore` (personal settings, results, caches and image data are not part of the repository).
- Help tab opens README and user manual from the program folder (before: from the current working folder); About tab no longer refers to TODO.md.
- README shortened; the history of v3.0–v4.13 moved from README to the end of this file.
- **User folder** (new module `python/paths.py`): settings, caches and results are no longer written into the folder Calibra is started from but into one user folder, default `~/Calibra` - `config/` (session, calibration settings, instrument and target setups, local-catalogue settings, priority list, open clusters, own reference-star list), `cache/` (catalogue queries and local-catalogue index in `cache/catalogs`, AAVSO sequences, APASS download record, light-curve and Data Mining measurement caches), `output/` (all results, `logs/`, `plots/`, `period_analysis/`, `field_variables/`, `nina/`), `catalogs/APASS_DR10`. Other location: environment variable `CALIBRA_HOME` or `calibra_home.txt` in the program folder (*Settings → Operator & Session → Change User Folder…*; `.` = program folder as before).
- **Import of v4.x data**: at the first start Calibra offers to copy settings, caches and results from the old layout (program folder / current folder / chosen folder); later *Import from older Calibra…* or `tools/migrate_user_data.py`. Nothing is moved or deleted; existing files are kept; paths inside the JSON settings are changed to the new locations. Old relative paths in a session (e.g. `photometry_output\targets_auto_….csv`, `photometry_refstars/reference_stars.csv`) are translated when the session is loaded.
- A user reference-star list is recognised by the file existing (before: by the catalogue name not containing ATLAS/APASS/GAIA/LANDOLT).
- NINA plans: default folder `NINA` next to the program folder, otherwise `output/nina` (before: `nina_sequences` in the program folder). Catalogue overview report written to `output/`.
- Example reference-star list moved to `examples/reference_stars.csv` (copied to `config/` at the first start).
- Tests: every test uses its own temporary user folder; new tests for the paths, the translation of old paths and the import.
- `pyproject.toml`: project name `calibra-photometry`, description, licence `GPL-3.0-or-later`, author, Python ≥ 3.10, dependencies (same as `requirements.txt`, checked by a test), pytest settings. Calibra is still run from its folder (`python calibra.py`) and not installed as a package.
- **Version in one place**: `python/version.py` (`__version__`, `VERSION_DATE`), used by the window title, About tab, AAVSO reports (`#SOFTWARE`), saved plot metadata and `pyproject.toml`; before, the version was also hard-coded in `gui.py` and `time_series.save_aavso_report`.
- `python/FITSInspector.py` removed (unused since v4.15, replaced by the FITS Viewer).
- Tests: version in one place, AAVSO report header, requirements = pyproject dependencies (71 tests in total).
- Repository address in README (`git clone`, issue tracker) and `pyproject.toml`.
- No change of photometric methods or results.

## [4.46] — 2026-11-17 — Offline catalogues first

Originals of changed files are in `../Calibra_backups/backup_v4.45/`.

Changed Python files: `photometry/calibration.py`, `photometry/local_catalogs.py`, `photometry/online.py`, `photometry/fits_viewer.py`, `photometry/data_mining.py`, `gui.py`, `photometry/time_series.py` (version only), `tests/test_calibra.py`.

### Background (check requested by Stephan)
Since v4.26 every catalogue query looked into the local copy of the *chosen* catalogue first, so with *ATLAS refcat2* chosen the local RefCat2 copy was used before VizieR. In practice VizieR was still contacted, or the local copy bypassed, in several places:
- `get_ref_stars`, the FITS viewer (per-star look-up) and Data Mining read the **disk cache of old online results first** - an old VizieR result for the same field won over the local copy.
- Gaia DR3, APASS and Landolt without a local copy (e.g. Data Mining's deep cross-match and the viewer's name fallback, both hard-wired to Gaia DR3) **always went to VizieR**, although the local RefCat2 copy covers the field and contains Gaia photometry.
- Every reference-star list triggered an **online Gaia query for source IDs** (labels only) because there is no local Gaia copy.
- VSX: the cache came before the local VSX copy; no offline alternative without a local VSX copy.

### Changed
- `fetch_online_catalog` (name kept; parameter `use_cache`, default True): order 1. local copy of the chosen catalogue, 2. disk cache of an earlier online query, 3. APASS DR10 automatic download (if on), 4. local ATLAS-RefCat2 as substitute (option `prefer_offline`, default on), 5. VizieR, 6. RefCat2 substitute as last resort if 4 is off. Only VizieR results are written to the cache. Every star gets `cat_source` ("local copy", "local ATLAS copy instead of GAIA_DR3", "cache of an earlier online query", "APASS DR10 download", "VizieR").
- `get_ref_stars`, Data Mining (`cross_match_deep_catalog`) and the FITS viewer (frame catalogue, per-star look-up, Gaia name fallback) no longer read the cache before the local copy - they call `fetch_online_catalog` directly.
- FITS viewer: the frame's catalogue is loaded from the local RefCat2 copy when the chosen catalogue has no local copy for the frame (`local_catalogs.query_best`).
- `cross_match_with_gaia`: no online query when local catalogues are preferred (Gaia IDs are labels only).
- `get_vsx_stars`: local VSX copy → cache → VizieR → local GCVS list (if VizieR is off or not reachable; not cached as VSX).
- `online.py`: pause after a failed request doubles with each failure in a row (10 → 20 → 40 → 60 min max).
- RefCat2 stars now carry Gaia G/BP/RP (`raw_G`, `raw_BP`, `raw_RP`) as well as g/r.
- Cache reader: `nan` strings in `cat_id`, `gaia_id`, `auid`, `vsx_name` read as empty.

### Added
- `local_catalogs.prefer_offline()`, `has_local()`, `query_best()` (returns rows and the catalogue actually used), config key `prefer_offline` in `local_catalogs.json`.
- Settings → Reference Catalog Selection: checkbox *Prefer local catalogues: if the chosen catalogue is not local for a field, use the local ATLAS RefCat2 before going online (no online Gaia IDs)* (default on; session key `local_catalogs_prefer`).

### Tests
- `test_offline_first_catalogues`: RefCat2 + GCVS list only; Gaia DR3 / APASS / Landolt answered from the local RefCat2 copy with zero VizieR calls; old ATLAS cache no longer wins; APASS cache before substitute; option off -> VizieR first, substitute after its failure; VSX from the local GCVS list; back-off of the pause. 64 tests pass.

---

## [4.45] — 2026-11-15 — Local ATLAS-RefCat2 tiles read completely

Originals of changed files are in `../Calibra_backups/backup_v4.44/`.

Changed Python files: `photometry/local_catalogs.py`, `gui.py` (version only), `photometry/time_series.py` (version only), `tests/test_calibra.py`.

### Fixed
- **Local RefCat2 tiles were often skipped completely.** `_file_layout` treated the first line as a header unless *every* field was a number. Real RefCat2 tiles (MAST, `RRR+DD.rc2`, plain-text CSV with 44 columns) contain hexadecimal flag fields (`gcontrib`, `rcontrib`, `icontrib`, `zcontrib`, e.g. `2d`, `0d`). A tile whose first star had such a flag was read as "header + data" and gave no stars, because no RA column was found. Only tiles whose first star had decimal-looking flags (e.g. `25`, `05`) were read. Symptom: 79 local RefCat2 stars in a 42′ x 28′ MWT frame (HU Aqr) instead of several hundred. The FITS viewer and *Fetch* then found no catalogue star for most clicks; there is no online fallback once a local copy answers. A line now counts as a header only if fewer than half of its fields are numbers.
- RA/Dec scale of tiles without a header is taken from the tile name (`RRR+DD`), not only from the first star (a star very close to RA 0 / Dec 0 could have chosen the wrong scale).

### Added
- Console message when tile files of a field exist but give no stars at all ("tile file(s) could not be read").
- Test `test_refcat2_real_tile_format` with lines from a real tile.

---

## [4.44] — 2026-11-14 — Faint targets: forced photometry and combining frames

Originals of changed files are in `../Calibra_backups/backup_v4.43/`.

### Added
- **Faint Target** box in the Light Curves tab (all three light-curve modes). Option *Faint target*: the target is not centroided; the aperture sits at its WCS position, corrected in every frame by the mean offset (centroid - WCS) of the reference stars of the Light Curves tab. One aperture radius for all frames and all stars (default 1.5 x median FWHM of the frames, from the reference stars; 0 = radius from Settings). The check star is measured the same way as the target.
- **Combining frames** without re-measuring: *Combine in groups of X consecutive frames* (+ *Apply Groups*; a group never spans a gap in time such as another night), *Combine Selected Rows* (any rows marked in the result table), *Split Selected Rows*, *Single Frames*. A combined point = sum of the fluxes of every star over its frames (equivalent to an aligned stack, without resampling); its time is the exposure-weighted mean, the horizontal bar in the plot shows the time span.
- **Upper limits**: below a chosen S/N (default 3) a point becomes "fainter than" (flux + 3 sigma): table `<18.13`, flag `LIMIT`, plot symbol ▽, AAVSO report `<mag` with MERR `na`.
- New module `photometry/faint_target.py` (`measure_frames`, `combine`, `groups_consecutive`, `merge_groups`, `split_groups`).
- CSV columns `n_frames`, `t_span_min`, `upper_limit`, `mag_limit`, `wcs_dx`, `wcs_dy`; table column *N* (frames per point). Output files get `_faint` in the name.

### Changed
- Light Curves: saving/display of the results moved into one function (`ts_publish`) used by normal runs and by faint-target re-combinations.
- AAVSO report: rows without a valid magnitude are skipped; airmass `na` if unknown; combined points get "N frames combined" in NOTES.

### Tests
- `test_faint_target_forced_photometry`, `test_faint_target_limits_and_groups` (synthetic frames with a WCS error; 62 tests). Checked on the HU Aqr frames of 13 Nov (MWT, 8 x 60 s): reference-star offset -0.31/-0.78 px (scatter 0.07/0.04 px), S/N 1-2 per frame, 4.3 for all 8 frames.

---

## [4.43] — 2026-11-14 — UT date in light curves

Originals of changed files are in `../Calibra_backups/backup_v4.42/`.

### Changed
- Light-curve output: new column **`date_ut`** (UT date of mid-exposure, YYYY-MM-DD) directly before `ut_mid` in the Light Curves and Field Variables CSV files. The *UT (mid)* column of the Light Curves table now shows date and time (`2026-11-13 21:20:01`). A mid-exposure time that rounds to 00:00:00 gets the date of the new day.

### Tests
- `test_light_curve_ut_date_column` (60 tests).

---

## [4.42] — 2026-11-14 — UT of mid-exposure in light curves

Originals of changed files are in `../Calibra_backups/backup_v4.41/`.

### Changed
- Light-curve output (Light Curves table and CSV, Field Variables CSV): the JD column is replaced by **UT of mid-exposure as HH:MM:SS** (`ut_mid`, table heading *UT (mid)*); HJD follows as before. JD is still used internally (file names, night labels). Checked on HU Aqr (13 Nov 2026): 21:19:30.69 UTC start + 30 s -> 21:20:01, HJD 2461358.38857.

### Tests
- 1 new test (UT formatting, CSV columns): 59 tests pass.

---

## [4.41] — 2026-11-14 — HJD for MWT frames

Originals of changed files are in `../Calibra_backups/backup_v4.40/`.

### Fixed
- **HJD with sexagesimal site coordinates**: MaxIm/ACP headers (MWT) give `SITELAT = '38 27 33'`, `SITELONG = '-01 04 57'`. `get_hjd` converted them with `float()`, which failed; the heliocentric correction was then dropped and the JD at mid-exposure was written as HJD (HU Aqr, 13 Nov 2026: 28 s too late). Site values are now read as numbers or sexagesimal text, with `LAT-OBS`/`LONG-OBS`/`ALT-OBS` as alternatives; an unreadable site falls back to the geocentre (< 0.03 s effect) instead of dropping the correction.
- Checked against the header of HU Aqr (13 Nov 2026): Calibra's HJD (mid-exposure) = ACP's `HJD-OBS` (start) + 30 s within 0.01 s. MaxIm's `JD-HELIO` in the same header is 5.7 min off (not used by Calibra).

### Tests
- 1 new test (sexagesimal site, comparison with ACP HJD-OBS, size of the correction, unreadable site): 58 tests pass.

---

## [4.40] — 2026-11-08 — azimuth without compass letters

Originals of changed files are in `../Calibra_backups/backup_v4.39/`.

### Changed
- Observation Planner: azimuth in the table (and in the priority-list notes) in degrees only, without compass letters; narrower column.

---

## [4.39] — 2026-11-08 — planner refinements, horizontal scrolling

Originals of changed files are in `../Calibra_backups/backup_v4.38/`.

### Changed
- Observation Planner:
  - Azimuth range entered as *from … to …* degrees (0 = N, 90 = E; through North e.g. 300 to 60); the named sectors fill the fields.
  - Table: new columns RA, Dec (J2000), azimuth at the best time in degrees (with compass direction), meridian passage (`*` outside the window); altitude and azimuth in separate columns; arrow on the sorted column.
  - Sorting by name: constellation first, then GCVS order of the designations (Bayer, R…Z, RR…ZZ, AA…QZ, V numbers); names without constellation last.
  - Altitude chart: dashed vertical line at the meridian passage when one star is shown; hour ticks on full hours.
  - Layout: selection fields in three compact lines, long labels wrapped, buttons in two rows.
- All scrollable tabs: horizontal scrollbar (and Shift + mouse wheel) when the window is narrower than the content - nothing is cut off on small screens.

### Tests
- 1 new test (constellation sort, meridian passage = highest point, time); GUI tests incl. screenshots at 1280x720. 57 tests pass.

---

## [4.38] — 2026-11-08 — night plan for NINA

Originals of changed files are in `../Calibra_backups/backup_v4.37/`.

### Added
- **Night Plan for NINA…** in the Observation Planner (new module `photometry/nina_export.py`): plan for the selected targets and export as NINA simple-sequencer target set (`ArrayOfCaptureSequenceList`, same structure as NINA's own files) plus a schedule CSV.
  - Exposure time per target from the standard exposures of the setup: no saturation at maximum light (70 % of the limit; Gaussian star with the detection FWHM), at most period/50; shorter times for bright stars; S/N at maximum and minimum light. Zero point measured (setup) or estimated from the aperture; sky brightness and seeing from the setup.
  - Duration: predicted primary minimum of eclipsing binaries (GCVS epoch and period), one cycle for short periods, 2 h for 0.5-1 d, a few exposures for long periods / Miras / semiregulars, 2 h for cluster fields.
  - Schedule within each target's observable time; eclipses at their time, series near the best time, snapshots in gaps; blocks moved together for the sequential simple sequencer; remaining gaps written as *Delay*; waiting times reported.
  - Dialog: filters (several in Rotate mode), overheads, snapshot frames, sky; Slew/Center/Guiding/Dither; edit exposure/frames or leave out targets.
- Instrument setups: planning fields *ZP V (e-/s)*, *sky brightness*, *seeing*; button **Filters from NINA File…** (filter names and wheel positions from an existing NINA sequence).

### Tests
- 1 new test (exposure choice incl. saturation and time resolution, measured ZP, eclipse prediction, requests, schedule without overlaps centred on the minimum, XML structure, filters from a NINA file); generated XML compared with Stephan's NINA target set (identical element structure); GUI test (plan of 4 targets, file and CSV written). 56 tests pass.

---

## [4.37] — 2026-11-08 — observation planner

Originals of changed files are in `../Calibra_backups/backup_v4.36/`.

### Added
- **Observation Planner** (new sidebar tab; modules `photometry/planner.py`, `photometry/planner_tab.py`): targets for one night from the local GCVS list, a priority list or a list of open clusters; site, time zone and magnitude limits from an instrument setup (also non-active ones, e.g. MWT); date, time window (`dusk`/`dawn` or local times, over midnight), darkness (Sun below -6/-12/-18 deg), minimum altitude, azimuth sector (named or degrees), Moon distance, minimum observable hours, magnitude range, GCVS types (wildcards), period and amplitude range. Result table (observable span, best time, altitude/direction, hours, Moon distance; sortable), altitude chart for the night with Moon and darkness.
- Priority list `photometry_refstars/priority_targets.csv` (add/remove from the planner, editable) with status per target: observable in the window / above the limit elsewhere / not observable.
- Open-cluster list `photometry_refstars/open_clusters.csv` (IC 1805, NGC 1912, 2355, Pleiades, 6834, 188, 869, 884, 457, 663; editable) with the known variables of each cluster from the local GCVS list.
- Buttons: Set as Light Curves Target, Add to Field Variables, Save List (CSV).
- All computed locally: Sun/Moon low-precision formulas, sidereal time, precession (checked against astropy: altitudes within 0.01 deg).
- About tab: date of the latest update from `APP_DATE` (updated with every version).

### Tests
- 1 new test (time window, sectors, type/magnitude/period filters, observability, altitude vs. astropy, twilight incl. no darkness in June, priority list, cluster file); GUI test of the tab (GCVS list, east sector, priority list, clusters, Light Curves target). 55 tests pass.

---

## [4.36] — 2026-11-08 — instrument setups

Originals of changed files are in `../Calibra_backups/backup_v4.35/`.

### Added
- **Instrument setups** (new module `photometry/instruments.py`, files in `instruments/`): telescope, aperture, focal length, reducer, camera, pixel size, sensor size, binning, OSC, capture gain/offset; site (name, lat, lon, elevation, time zone); filter names in the FITS header and filter-wheel positions (for NINA); planning data (standard exposure times, magnitude limits); a snapshot of all instrument-dependent Calibra settings (60 keys: CCD, detection, apertures, zero points, colour/extinction coefficients, catalogue radius, plate-solving field, pixel region, calibration folders and masters).
- Sidebar: *Instrument setup* selector with summary line (pixel scale, field, site) and *Manage Setups…* (new from current settings, duplicate, delete, rename, fill from FITS header, save and activate).
- Switching stores the current settings in the old setup and applies those of the new one; the active setup is updated on exit as well. Site coordinates and filter names stay in step between the setup dialog and the Settings tab.
- Frames loaded into the File Manager are compared with all setups (sensor size, focal length / pixel scale, pixel size, telescope/camera); a note in the sidebar offers to switch if they fit another setup better.
- First start: setup *Standard* created from the existing settings.

### Changed
- Light Curves: *Save/Open Setup…* renamed *Save/Open Target Setup…* (per variable star; not to be confused with instrument setups).

### Tests
- 1 new test (store/load, snapshot and site/filter sync, pixel scale/field, header values incl. binning and sexagesimal latitude, recognising frames, rename/delete); GUI test: Standard created, new setup MWT filled and activated, saturation limit kept per setup across switches, MWT frame loaded -> switch note -> switched. 54 tests pass.

---

## [4.35] — 2026-11-08 — stored AAVSO sequences

Originals of changed files are in `../Calibra_backups/backup_v4.34/`.

### Added
- New module `photometry/aavso_sequences.py`: every AAVSO comparison-star sequence fetched with *Get AAVSO Ref Stars* is stored per variable in `photometry_refstars/aavso_sequences/<name>.json` (stars, AAVSO V/B, catalogue cross-match, field size, download date). It is reused without a query - also after switching targets or restarting; names matched loosely.
- Sequence window: "Stored sequence, fetched …" and **Refresh from AAVSO**; status line shows the source; note for sequences older than a year.
- New query only if the field is now larger than the stored one; a changed reference catalogue only redoes (and stores) the cross-match.
- FITS Viewer: gets the stored sequence of the current Light Curves target (before: only the last fetched one).

### Changed
- Cross-match of the sequence with the reference catalogue moved into one helper (`aavso_crossmatch`).

### Tests
- 1 new test (store/load, loose names, cross-match update keeps the date); GUI test: HU Aqr -> SS Cyg -> hu aqr needs only two AAVSO queries, Refresh makes a third. 53 tests pass.

---

## [4.34] — 2026-11-07 — fast FITS Viewer, no waiting for unreachable servers

Originals of changed files are in `../Calibra_backups/backup_v4.33/`.

### Why the viewer was slow
- Before the window appeared, the names of the Light Curves target and comparison stars were resolved online (SIMBAD), one after another, in the GUI thread.
- During start-up the VSX variables of the frame were queried online (VizieR), and each automatically marked star triggered further online queries (catalogue, Gaia cross-match, VSX) - all in the GUI thread, each with a 60 s timeout when a server did not answer.
- The 26-Mpixel image was colour-mapped at full resolution for every draw (about 1 s) and drawn twice at start.

### Changed
- **FITS Viewer**: window usable at once (measured 0.8 s for a 6248x4176 frame instead of 3.8 s without any network, plus all online waits). Names, catalogue data and variables are loaded in background threads; the initial stars are marked when the data are there.
- **Local data first, no per-star queries**: the reference-catalogue stars of the whole frame are read once from the local copy; identification of marked/clicked stars is a local look-up. Variables from the local VSX copy / VSX cache plus the local GCVS list; one VSX query for the frame only if needed. Per-star online identification only when no local copy covers the frame (then done in the background for the initial stars).
- **Drawing**: binned preview for the full view of large frames, full resolution when zoomed in; scaling after resampling (`interpolation_stage='data'`); one draw at start. Zoom/pan redraw 0.1-0.2 s instead of 0.6-1 s.
- **Unreachable servers** (new module `photometry/online.py`): after a failed request VizieR / SIMBAD / AAVSO are skipped for 10 min (message once); remote timeout 20 s instead of 60 s. Used by catalogue queries, Gaia cross-match, VSX, name resolution and AUID look-up everywhere in Calibra.
- Automatic marking: stars that cannot be fitted are reported in the console instead of a pop-up.

### Tests
- 1 new test (VizieR failure -> later requests skipped, pause expires); name test extended; per-test reset of the service state. GUI tests: viewer open from Light Curves with SIMBAD simulated offline (window after 0.85 s), local ATLAS identification, preview/full-resolution switching. 52 tests pass.

---

## [4.33] — 2026-11-07 — calibration folders decide the frame type

Originals of changed files are in `../Calibra_backups/backup_v4.32/`.

### Changed
- Bias / flat / dark folder: a file whose header names another frame type (e.g. `IMAGETYP = Light Frame`) is now **used** as the type of its folder, with a warning in the console and in the Master Frames status line (v4.29–4.32 left such files out). The folder chosen by the user decides. The mixed calibration folder still sorts by header/names.

### Tests
- Master-frame test adapted (bias with 'Light Frame' header is combined, warning issued): 51 tests pass.

---

## [4.32] — 2026-11-07 — APASS DR10 download from Calibra

Originals of changed files are in `../Calibra_backups/backup_v4.31/`.

### Added
- New module `photometry/apass_dr10.py`: download of APASS DR10 fields from the AAVSO archive (the form of archive.aavso.org/download-apass-data, CSV output), saved unchanged in the local APASS folder (created if needed) and registered there; record of downloaded fields (no second download of a covered field); field(s) and radius from plate-solved images (one per pointing).
- **Download APASS DR10…** dialog (Settings → local catalogues, Light Curves, Field Variables): checked images, star name or RA/Dec.
- **Automatic DR10 download** (Settings option, default off): `fetch_online_catalog` downloads a missing APASS field before falling back to VizieR DR9; at least 10 s between automatic downloads, 30 min pause after a failure.
- `local_catalogs.register_folder()`, option `apass_auto` in `local_catalogs.json`.

### Tests
- 1 new test (server answer simulated: file name, parameters, reuse, automatic download in the catalogue query, pause after failure, error page, fields from images); GUI test of the dialog. 51 tests pass. The real request to archive.aavso.org could not be made from the development sandbox (the request format was checked with the web form).

---

## [4.31] — 2026-11-07 — APASS DR10 downloads

Originals of changed files are in `../Calibra_backups/backup_v4.30/`.

### Added
- **APASS DR10 CSV files** from archive.aavso.org/download-apass-data can be put unchanged into the APASS folder of the local catalogues. Column names with a band in parentheses (`Johnson_V (V)`, `Johnson_B (B)`, `raerr(")` …) are now recognised (`local_catalogs._norm_col`, also for the catalogue detection by content and `tools/catalog_overview.py`); `NA` values are skipped.
- Overlapping downloads: duplicate stars from several table files are removed when a field is queried.

### Changed
- Settings status shows "APASS (DR9/DR10)".

### Tests
- 1 new test with the real DR10 CSV layout (columns, NA values, overlapping files, detection by content): 50 tests pass.

---

## [4.30] — 2026-11-07 — star names from the local GCVS list

Originals of changed files are in `../Calibra_backups/backup_v4.29/`.

### Added
- **Name look-up in the local GCVS list first** (default when a GCVS list is in the local catalogue folder and *Use the local copies* is on), then SIMBAD, then AAVSO VSX. Used everywhere a name can be entered: target / comparison / check stars, Light Curves, Differential Photometry, Field Variables target lists with names only, plate-solving position guess. Works offline. Spelling variants (case, spaces, underscores) are matched. New module `photometry/names.py` (`from_name`, drop-in for `SkyCoord.from_name`); `local_catalogs.gcvs_lookup()`, `name_key()`.
- *Check* buttons show where a name was found ("local GCVS list", "SIMBAD", "AAVSO VSX").
- With *Go online* switched off, an unknown name gives a clear message instead of a network error.

### Tests
- 1 new test (offline look-up, spelling variants, order local -> online, online switched off, Field Variables names): 49 tests pass.

---

## [4.29] — 2026-11-07 — bias and flat folders

Originals of changed files are in `../Calibra_backups/backup_v4.28/`.

### Added
- *Pre-processing → Master Frames*: **Bias folder**, **Flat folder** and optional **Dark folder** (each with its own Browse button). Every FITS file in such a folder is taken as a frame of that type - file names and `IMAGETYP` are not needed. Files whose header says they are something else (e.g. `IMAGETYP = Light Frame`) are left out and reported. The masters are written into the same folder. The mixed calibration folder (type from header/names, v4.27) remains as an alternative.
- Flat filter from the file or folder name when the header has no `FILTER` (`flat_V_001`, `Flat-Lum-3`, `FLAT_Bmag`, `.../B/...`).
- Help text "What does this do?": how bias and flats are combined without double counting.

### Changed
- The fingerprint (`CALHASH`) of a master flat now includes the fingerprint of the subtracted master bias/dark: a rebuilt bias also rebuilds the flats (v4.27 flats are rebuilt once).
- A master dark with the flats' exposure time can correct the flats (like a flat-dark).
- A master flat made by other software that is *not* bias-subtracted (checkbox unticked) is now corrected in automatic mode too (before only in manual mode). Calibra's own flats are recognised (`FLATNORM`) and never corrected twice.
- Masters are looked for in all configured calibration folders.

### Tests
- 1 new test (type folders without IMAGETYP, stray light frame, filter from name, flat sky after calibration, rebuild chain bias -> flats): 48 tests pass.

---

## [4.28] — 2026-11-07 — catalogue overview tool

### Added
- **`tools/catalog_overview.py`** and *Settings → Which files can be deleted?…* (read-only): lists every file of the local catalogue copies with size, number of stars, Dec and magnitude range and a verdict (keep / DELETE: all Dec < limit / DELETE: all fainter than limit / partly useful), with a summary of the disk space that could be freed and a CSV report. ATLAS-RefCat2 is judged from folder and tile names alone. `--reduce` writes reduced copies of table files (Gaia, APASS …) with only the rows inside the limits. Manual section 3.6a.

### Tests
- 1 new test: 47 tests pass.

---

## [4.27] — 2026-11-07 — master frames, automatic calibration, on the fly

Originals of changed files are in `../Calibra_backups/backup_v4.26/`.

### Review of the previous calibration (findings that are fixed now)
- L frames were not calibrated at all (only V and B flats existed); the pipeline used the V flat for any other filter.
- Master bias and flat were read and normalised again for every light frame.
- Every run wrote all calibrated files again (32-bit float, 2× the raw size), even when they existed with the same masters; output went to `fitsfiles/calibrated/` in the Calibra folder.
- No darks, no check of offset/temperature, saturation not preserved after flat division, no protection against calibrating a calibrated frame twice.

### Added
- **Master frames** (new module `photometry/master_frames.py`, *Pre-processing → Master Frames*): choose the folder of raw calibration frames (subfolders per type or mixed) → *Build / Update Masters*: frames sorted by `IMAGETYP`/`FRAME` or file/folder name (bias/offset, dark, flat, flat-dark), grouped by size, binning, gain, offset, filter (flats), exposure and temperature (darks); sigma-clipped mean (robust MAD clipping) or median, computed in strips (~1 s per 26-Mpixel frame, ~200 MB memory); flats corrected with master flat-dark or bias, normalised per frame, master normalised to 1; written as float32 `master_<type>_…fits` into the folder of the raw frames with `NCOMBINE`, method, file list and input fingerprint (`CALHASH`). Up-to-date masters are reused; changed/added frames trigger a rebuild.
- **Automatic selection** of the matching masters for every light frame (size and binning required; gain/offset preferred; flat by filter V/B/L/any), *Show Masters for Checked Frames*; manual mode with bias, flats V/B/L and optional dark. Masters by other software (name `master*` or `IMAGETYP` "master") are used too; 0–1 normalised masters are rescaled.
- **Optional darks** (*Use darks*): matching exposure (±5 %) and temperature (±3 °C), else scaled from the longest dark with bias.
- **Calibration on the fly** (*Calibrate on the fly when measuring*): Light Curves, Field Variables, Data Mining and the pipeline calibrate in memory (masters cached, ~0.2 s per 26-Mpixel frame); cache keys include the calibration state.
- **Write Calibrated Files**: into `calibrated/` next to the raw files; existing files made with the same masters are reused (`CALTAG`); header `BIASFILE`, `DARKFILE`, `FLATFILE`, `SATURATE`.
- Saturated raw pixels keep a value ≥ the saturation limit after calibration; frames already calibrated (`cal_`, `BIASFILE`/`FLATFILE`/`DARKFILE`/`CALSTAT`, calibration `HISTORY`) are skipped; stacks get a note that calibration after stacking is approximate.
- Settings are stored in `calibration_config.json` (also used by the pipeline without GUI) and in the session.

### Tests
- 2 new tests (building/reusing/rebuilding masters from MaxIm-style frames incl. scaled integer data; on-the-fly and file calibration with flat-field, optional dark, skip of calibrated frames, missing flat): 46 tests pass. GUI test of building masters, showing the selection and writing files.

---

## [4.26] — 2026-11-07 — local catalogue copies, local GCVS list

Originals of changed files are in `../Calibra_backups/backup_v4.25/`.

### Added
- **Local catalogue copies** (new module `photometry/local_catalogs.py`): *Settings → Astro & Catalog → Local catalogue folder* (*Browse Folder…* chooses the folder that holds the catalogues; *Rescan*). The subfolders are recognised automatically by name or by their column names: ATLAS-RefCat2 (MAST tile files `RRR±DD[.rc2|.csv][.gz]` in magnitude folders, integer-scaled or plain, with or without header), Gaia DR3, APASS DR9, VSX, Landolt (CSV/TSV tables with header, `#` comments, `.gz`), and a GCVS list (file name containing `gcvs`). The folder and the detection result are stored in `photometry_refstars/local_catalogs.json` and used at the next start (also by the pipeline without GUI); the folder is also part of the session.
- All catalogue queries go to the local copy first: `fetch_online_catalog` (pipeline, colour transformation, Differential Photometry, Light Curves, Field Variables, Data Mining, FITS Viewer), the Gaia cross-match and `fetch_vsx_catalog`. Same B/V conversions as for VizieR (`atlas_to_vb`, `gaia_to_vb`). VizieR only if the catalogue is not local or the field is not covered; options *Use the local copies* and *Go online for … not available locally*.
- Table catalogues are indexed once by sky area (`photometry_refstars/cache/local_index_<cat>.json`), so a query reads only the relevant files; RefCat2 tiles are opened directly by name.
- **Field Variables + local GCVS list**: *GCVS (local list / online)* uses the local list; new option *Add variables from the local GCVS list automatically* (default on): when the tab is opened with a new set of checked images, the GCVS stars in their field (filters applied) are added.

### Tests
- New test with a synthetic local catalogue folder (RefCat2 tiles incl. a skipped 18_m_19 folder, Gaia table, GCVS list; online access blocked): 44 tests pass. GUI test: settings detection, automatic GCVS additions, Field Variables run with comparison stars from the local ATLAS copy while VizieR was unreachable.

---

## [4.25] — 2026-11-07 — phase plots: navigation, editing, saving

Originals of changed files are in `../Calibra_backups/backup_v4.24/`.

### Changed
- Period Analysis: the **bottom-plot selector** (Phase plot / Residuals vs time / O–C diagram) is now a row of buttons directly above the plots. Selecting a frequency in the table or clicking into the periodogram switches back to the phase plot (before, after the O–C diagram the way back was only via the selector in section 2, easy to miss).

### Added
- **Phase Plot Window (edit / save)…** (button above the plots): a separate phase plot of any fitted frequency (or the clicked preview frequency) with editable title, axis labels, phase range (e.g. −0.5 … 1.5), y range, point size, font size, error bars, one colour or a colour per file, inverted y axis, grid, legend, curve (fit / binned mean with selectable number of bins / none) and **phase 0 at maximum light** (ephemeris from the fitted shape). Values are in the original unit (data minus all other, non-harmonic frequencies). *Save Figure* writes PNG (selectable size and dpi), PDF or SVG; *Save Phase Data (CSV)* writes HJD, phase, value, error, file and model for use in other programs. The matplotlib toolbar (zoom, pan) is included.

### Tests
- 1 new test (harmonic family): 43 tests pass. GUI test: way back from the O–C diagram, phase-plot window with edits, PNG/PDF/CSV export.

---

## [4.24] — 2026-11-06 — period analysis: fit quality, O–C, guide

Originals of changed files are in `../Calibra_backups/backup_v4.23/`.

### Added
- **Fit quality** below the frequency table: residual rms vs. median photometric error, reduced χ², a verdict, and the night-to-night scatter of the mean residual (`period_analysis.fit_quality`).
- **Bottom plot selector**: phase plot, **residuals vs time** (with night means), **O–C diagram**.
- **Times of maximum and O–C** (new section 4 of the tab; `times_of_maximum`, `ephemeris`, `oc_analysis`): template fit of the fitted light-curve shape (or parabola) per covered cycle, after subtracting the other non-harmonic frequencies; O–C against the ephemeris from the fit or a given T₀/P; corrected ephemeris with errors; optional parabola → dP/dE, dP/dt, (1/P) dP/dt; *Save Maxima (CSV)…*.
- **Period-ratio note** for independent frequencies (radial double-mode ratios of RRd, δ Sct/HADS, Cepheids).
- **`period_analysis_guide.md`**: practical guide to measuring periods, judging whether one period suffices, identifying additional periods, times of maximum/O–C, notes for other variable types, pitfalls, reporting, formulas and literature.
- **`example_HADS_simulated.csv`** (data folder): simulated multi-night light curve with AE UMa-like parameters for practising (clearly marked as simulated in its header).

### Changed
- Notes: harmonics recognised up to 6f; combination frequencies are only formed from independent frequencies (no more `f1+f2` for 3f1 when f2 = 2f1).
- Light-curve CSV files may contain comment lines starting with `#`.

### Tests
- 2 new tests (fit quality and period ratio; times of maximum, O–C line and parabola with an injected period change): 42 tests pass. GUI test of the full workflow with the example file.

---

## [4.23] — 2026-11-06 — L filter, GCVS/SAAF lists, phase-plot curve

Originals of changed files are in `backup_v4.22/`.

### Added
- **L (luminance) light curves**: `filters.classify_band()` recognises L (Settings: new *L-Filter Keyword*, default `L`; also `Lum`, `Luminance`, `Lmag`, `Baader L`, `UV/IR-cut`). Light Curves and Field Variables offer the filter `L`; the File Manager status line counts L files. Calibrated L magnitudes use the V magnitudes of the comparison stars, AAVSO reports get the filter code `CV`, no colour transformation (coefficient 0), extinction k_V; a note in the Light Curves tab explains this. `classify_filter()` (B/V only, used by calibration and colour work) is unchanged.
- **Target lists from GCVS searches (SAAF variable-star section)**: Swedish and more English column names (Namn, Typ, Dekl, Epok, Rektascension, Declination, …), columns in any order, extra columns ignored, Windows-1252 encoding, GCVS amplitudes in parentheses, epoch kept (also in *Save List…*).
- **Minimum content check**: a list with a header but without RA or Dec is refused with a clear message (required: name, RA, Dec; found columns listed); without a name column the stars are numbered and the user is reminded; rows with missing coordinates are skipped and reported.
- **Period Analysis - curve in the phase plot** selectable: *Fit (sine + harmonics)*, *Binned mean (no model)* (median per phase bin, shows the real shape, e.g. the sawtooth of δ Scuti stars) or *None*. The legend states how many harmonics the fit has.

### Changed
- Period Analysis: the phase plot of a frequency now keeps the frequencies that are its harmonics (2f, 3f, …, e.g. added by prewhitening) instead of subtracting them, so the true light-curve shape is shown; the fitted curve includes them.

### Fixed
- Light Curves → *Get AAVSO Ref Stars* → import set the **V** magnitudes of the comparison stars also when the light-curve filter was **B**; B light curves now get the B magnitudes.
- Light-curve CSV files of the raw and calibrated modes contained an internal column `_ens_members` (since v4.20); removed.

### Tests
- 3 new tests (SAAF GCVS export incl. amplitude and missing coordinates, required columns / name reminder, L classification): 40 tests pass. GUI tests: Field Variables with L images and the GCVS.csv list; Period Analysis with the binned curve and harmonics kept in the phase plot.

---

## [4.22] — 2026-11-05 — position guess for plate solving

Originals of changed files are in `backup_v4.21/`.

### Added
- **Pre-processing → WCS Plate Solving → Position Guess**: the starting position for ASTAP can come from the FITS header (as before), from an **object name** (SIMBAD, then AAVSO VSX; *Look up* shows the coordinates) or from **RA/Dec typed in** (sexagesimal hours/degrees or decimal degrees). It is passed to ASTAP as `-ra <hours> -spd <Dec+90>` with the search radius from the Solver Settings and overrides the header.
- **Series**: *Use the solution of each image as the guess for the next image* (default on) - the centre of every solved image is the guess for the next one. If an attempt fails, the user's guess, then the header position, then (optional, *Allow blind solving*) a blind whole-sky solve are tried. The console states which guess solved each image; the status line shows progress.
- *Field height (deg)* setting, passed to ASTAP as `-fov` (0 = automatic).
- `plate_solve.header_position()` understands `RA`/`DEC` (degrees or text), `OBJCTRA`/`OBJCTDEC`, `RA_OBJ`/`DEC_OBJ` and `CRVAL1/2`; `plate_solve.solve_series()` implements the chained solving (also used by `plate_solve_files`).

### Tests
- 3 new tests (header positions, ASTAP command line with guess / blind / blind switched off, chained series with fallback to the user's guess): 37 tests pass. GUI test with three images without coordinates and a manual RA/Dec guess (ASTAP simulated).

---

## [4.21] — 2026-11-05 — Period Analysis

Originals of changed files are in `backup_v4.20/`. Photometry results are unchanged.

### Added
- **New sidebar tab *Period Analysis*** (new module `photometry/period_analysis.py`):
  - **Input**: one or several light-curve CSV files (Calibra output of Light Curves / Field Variables, or any CSV with a time column `hjd`/`bjd`/`jd`/`mjd`/`time` and a value column; separators `, ; tab`), choice of the quantity (mag, flux, …), only OK points (flag), optional subtraction of each file's mean (different zero points). *Load Last Light Curve* takes the last result of the Light Curves tab; *Period Analysis of Selected* in Field Variables opens a target's light curve. Data summary: N, time span T, nights, median spacing, frequency resolution 1/T, pseudo-Nyquist frequency.
  - **Periodograms**: Lomb–Scargle (astropy; shown as amplitude spectrum in the data unit; optional harmonics for non-sinusoidal shapes; false-alarm probability of the highest peak), **PDM** (phase dispersion minimisation; 1 − θ shown), **BLS** (box least squares, for eclipses; magnitudes handled). Period range and oversampling selectable; x axis as frequency or (log) period.
  - **Spectral window** overlaid on the highest peak, with the positions of its strongest side peaks (aliases, e.g. ±1 c/d for single-site data).
  - **Prewhitening**: *Add Highest Peak* adds the strongest peak of the residual periodogram and fits all frequencies together (non-linear least squares of frequencies, amplitudes and phases; each frequency with a chosen number of harmonics); frequencies can also be added by clicking into the periodogram (*Add Preview Frequency*) or by value (frequency or period), removed, or refitted with more harmonics. Table with frequency, period, amplitude and uncertainties (Montgomery & O'Donoghue 1999), S/N (amplitude / mean residual amplitude within ±1 c/d; S/N < 4 marked as not significant) and notes on harmonics (2f1), combinations (f1+f2), possible 1 c/d or 1/yr aliases and frequencies below 2/T (trends).
  - **Plots**: light curve with the model (per file in different colours), periodogram of the current residuals with the fitted frequencies, phase plot of the selected frequency with all other frequencies subtracted (or of a clicked preview frequency); zoom/pan toolbar.
  - **Save Results…**: frequency table (CSV with a header describing data and settings), figure (PNG), periodogram (CSV) and residuals (CSV), in `photometry_output/period_analysis/` by default.

### Tests
- 3 new tests (prewhitening of a simulated multi-periodic star incl. harmonic, S/N; harmonic/combination/alias identification and spectral window; PDM, BLS, reading/combining CSV files, saving): 34 tests pass. GUI test of the whole workflow.

---

## [4.20] — 2026-11-05 — several nights and pointings

Originals of changed files are in `backup_v4.19/`. Single-night results with all stars on all images are unchanged.

### Added / changed — field of view
- **Field-of-view check against every image** (new `field_variables.image_footprints` / `in_footprints`; WCS from the headers only, fast). Several nights usually have slightly (or very) different pointings; until now only the first image was used.
  - *Field Variables*: new column **On images** (e.g. `4/6`) = on how many of the checked images a target lies (at least *Edge margin* px from the border). Targets on none of them are deselected and skipped with a note. The VSX/GCVS query covers the area of **all** checked images (centre and radius from all footprints), and a variable is kept if it lies on at least one of them. Images without WCS are reported and ignored.
  - *Light Curves*: before measuring, the target, comparison and check stars are checked against all selected images. If the target is on none of them the run stops with a message; otherwise the console/status line says on how many images a star is outside.
  - Photometry: a target that is not on an image is skipped there without error messages (count reported per target); a target on no image returns "target outside the image in all … frames".
- **Comparison stars across nights**: the automatic choice (Field Variables) only uses stars that are on **every** image containing the target (if too few, on ≥ 80 % of them).
- **Relative flux with an incomplete ensemble**: if a comparison star cannot be measured on some images (e.g. outside the field on one night), the ensemble sum of those images is scaled up by the share of the missing stars in the complete ensemble (median over complete images). Before, the ratio jumped. Column `ens_complete` in the CSV marks such points. (Calibrated mode: each comparison star gives its own zero point, so a missing star only changes the average slightly.)
- **File names for several nights**: light-curve CSV/plot/AAVSO report (Light Curves) and the Field Variables output folder are named `first_to_last` date when the data span more than one night, e.g. `light_curve_R_Leo_2026-03-01_to_2026-04-15.csv`; the overview plot title gives the number of nights.

### Tests
- New test with shifted pointings (target off one image, a comparison star off two): 31 tests pass. GUI test with 6 images from 3 "nights" with different pointings.

---

## [4.19] — 2026-11-05 — Field Variables (light curves of many known variables)

Originals of changed files are in `backup_v4.18/`. Results of the existing tabs are unchanged.

### Added
- **New sidebar tab *Field Variables*** (new module `photometry/field_variables.py`): light curves for many known variables in the field in one run - meant for long-period variables observed over many nights, but works for any period.
  - **Targets from a list file** (*Load List…*): one star per line, `name RA Dec` with RA/Dec sexagesimal (`09:36:53.2 +44:04:00`, `09 36 53.2 +44 04 00`) or in degrees, separated by blanks, commas, semicolons or tabs; or a CSV with header (`name,ra,dec[,type,period,max,min]`). Lines with only a name are resolved via SIMBAD/VSX. Targets outside the image are listed but deselected.
  - **Targets from a catalogue** (*Query VSX (incl. GCVS)* / *Query GCVS*): all catalogued variables in the field of the first checked image (from its WCS), filtered by brightness at maximum, minimum amplitude, period range, type (e.g. `M SR L`) and distance from the image edge. VSX results are cached; old VSX cache files without type/range/period are refreshed automatically.
  - Targets can be added by hand (*Add…*), removed, (de)selected by clicking the *Use* column, and saved as CSV (*Save List…*, re-loadable). The same star from list and catalogue is only listed once.
  - **Comparison stars chosen automatically for every target** from the reference catalogue (Settings): isolated catalogue stars (no neighbour within 20″), not known variables, on the image, within 12′ of the target (widened if necessary) and close in brightness (±1.5 mag, widened stepwise), never brighter than 8 mag; one further star serves as check star. Modes: *Calibrated magnitudes*, *Relative flux* (same comparison stars, no calibration) or *Raw ADU*.
  - **One pass through the images for all targets** (`time_series.run_multi_target_photometry`): each FITS file is read once; per target the same algorithm as the Light Curves tab (identical results for a single target, tested).
  - **Output** in `photometry_output/field_variables/<date>_<filter>/`: one CSV and one plot per target, `summary.csv` (N, mean, standard deviation, 5–95 % range, median error, reduced χ², time span), and `overview.png` with one small panel per target. Optional AAVSO reports (calibrated mode, default off). The table in the tab shows the statistics; buttons open the overview, the plot of the selected star, the summary, the output folder, or send the selected star to the Light Curves tab for a detailed analysis with hand-picked comparison stars.
- **`.fts` files**: the File Manager accepts `*.fts` (as well as `.fits` / `.fit`, any capitalisation) in *Load Files* and *Load Directory*.

### Changed
- `run_time_series_photometry` is now a wrapper around `run_multi_target_photometry` (same signature and results).

### Fixed
- *Catalog Search Radius*: an error introduced in v4.18 made the radius function call itself (endless recursion) - affected the colour transformation, the pipeline catalogue query and AAVSO reference-star fetching whenever the radius was needed.

### Tests
- 4 new tests in `tests/test_calibra.py` (list formats, simulated GCVS answer and filters, VSX cache refresh, multi-target light curves on synthetic frames incl. automatic comparison stars and equality with the single-target function): 30 tests pass.
- The online queries (VSX, GCVS, SIMBAD) could not be run in the development environment (no internet access there); they were tested with simulated catalogue answers.

---

## [4.18] — 2026-11-04 — user-friendliness

Originals of changed files are in `backup_v4.17/`. Photometric results are unchanged. Open ideas are collected in `TODO.md`.

### Changed — one place for each setting
- **Extinction**: the Light Curves tab no longer has its own *Extinction (k)* field (default 0.15); it uses *k_V* / *k_B* from *Settings → Astro & Catalog* according to the filter. (In the differential light curve the extinction term cancels between target and comparison stars, so results do not change.)
- **Observing site**: latitude/longitude moved to *Settings → Operator & Session* (same values as before). They are only used if a FITS header has no `SITELAT`/`SITELONG`.
- **Detection FWHM**: Data Mining and *Settings → Detection* now share one value.

### Changed — readability and layout
- Numbers in entry fields are rounded for display (magnitudes / colours 3 decimals, transformation coefficients 4, zero points 3) after loading a session or setup, importing AAVSO stars, exporting from the FITS Viewer and loading coefficients. Before: e.g. `10.256653035127442`.
- **Light Curves tab**: a fixed action bar at the top (*Generate Light Curve*, *Open Selected FITS in Viewer*, *Save Setup…*, *Open Setup…*, *Open Output Folder*, progress bar, status line) that stays visible while scrolling. The *Coefficients, AAVSO code & chart* section can be collapsed (state is remembered).

### Added
- **Named setups** (Light Curves): *Save Setup…* / *Open Setup…* store/restore target, comparison and check stars, mode, coefficients, chart ID and the AAVSO sequence for that target in `setups/<target>.json`. Site and layout settings are not part of a setup.
- **Dated output files**: light-curve CSV, plot and AAVSO report carry the UT date of the first observation, e.g. `light_curve_AE_UMa_relflux_2026-04-13.csv`, `aavso_AE_UMa_2026-04-13.txt`. Different nights no longer overwrite each other; re-running the same night and mode replaces its own files. *Open AAVSO Report* opens the report of the last run (or the newest one for the target).
- **Open Output Folder** buttons (Light Curves, Data Mining).
- **Data Mining → Light Curves with comparison stars**: *Send to Light Curves (+ comp stars)* (button and right-click menu) also fills 4 comparison stars and 1 check star automatically, chosen from the Data Mining statistics: constant (not suspect/noisy/known variable, RMS ≤ 1.5× own photometric error), measured in ≥ 95 % of the frames, within 1 mag of the target (widened if needed) and close on the sky. The mode is set to *Relative flux* (no catalogue magnitudes needed); for calibrated magnitudes fetch catalogue values and switch mode.

### Fixed
- Data-Mining stars sent to Light Curves were named `DM_DM_0034` (prefix added twice).

### Documentation / credits
- *About Calibra* page: current version and date (was "4.1, 2026-05-22"), updated description of all functions, list of recent changes, credits.
- *User Help*, README and manual: "Developed by Stephan Pomp, Google DeepMind Antigravity and Claude (Anthropic)"; quick tips updated (aperture 1.5–2× FWHM, location of the region filter, sky noise factor, setups).

### Tested
- GUI: Data Mining on a 20-frame synthetic sequence → *Send to Light Curves (+ comp stars)* → 4 comps + 1 check chosen → light curve generated (variable 19 % scatter, check star 1.1 %); setup saved and re-opened (54 values; site not included); dated output files; rounding; collapsible section; fixed action bar (screenshot).
- Regression: 26 automated tests, File Manager / header editor / invalid numbers / calibrated light curve unchanged (10.765).

---

## [4.17] — 2026-11-04 — speed (Light Curves and Data Mining)

Originals of changed files are in `backup_v4.16/`. Results are unchanged within measurement noise (see "Tested").

### Why it was slow
- `photutils.aperture_photometry()` converts the **whole** image to float on every call when it gets integer FITS data: ~116 ms per call on a 6248×4176 frame. Light Curves and Data Mining called it once **per star**.
- The 2-D Gaussian centroid (`centroid_2dg`) costs ~34 ms per star.
- Data Mining computed the global sky scatter on all 26 Mpixel of every frame (~3 s).
- Re-running Data Mining (other thresholds etc.) re-read and re-measured every frame.

### Changed
- New `photometry/fastphot.py`:
  - `as_float_image()` — convert each frame once;
  - `windowed_centroid()` / `track_centroid()` — coarse peak search within the tracking radius + iterative Gaussian-windowed centroid (same or better accuracy than `centroid_2dg`, ~0.3 ms instead of ~30 ms; same "fall back to the predicted position if the star moved too far" protection);
  - `fast_sky_stats()` — numpy implementation of the sigma-clipped annulus statistics, identical results to astropy (tested), ~2× faster; now used by `noise.sky_stats` everywhere.
- **Light Curves** (`time_series.py`): frame converted once; fast centroid with window width from the frame's FWHM.
- **Data Mining** (`data_mining.py`): frame converted once; all stars measured in one vectorised aperture call; fast centroid; global sky scatter from a 1/16 pixel subsample.
- **Data Mining measurement cache**: per-frame measurements stored in `photometry_output/dm_cache/` (compressed `.npz`, ~100 kB per frame for 2000 stars) and the reference-frame detection as JSON. The cache key contains the file (path, size, modification time), the star list and all measurement settings, so changed files or settings are always re-measured. New GUI options: *Reuse stored measurements* (default on) and *Clear Measurement Cache*.

### Measured on the AE UMa V stack (in the test environment; absolute times on a laptop may differ, the ratios should be similar)
| | v4.16 | v4.17 |
|---|---|---|
| Light curve, first run | 0.62 s/frame | 0.33 s/frame |
| Data Mining measurement | 69 ms per star and frame | 0.7 ms per star and frame |
| Data Mining, 1871 stars | ~130 s/frame | 1.3 s/frame |
| Data Mining re-run (cached) | same as first run | 0.006 s/frame; detection 0 s instead of 4.6 s |

Example: 50 frames × 300 stars — about 17 min → about 1 min; a re-analysis with other thresholds → a few seconds.

### Tested
- Light curve AE UMa: 11.3281 (v4.16) vs 11.3280 (v4.17), error unchanged.
- Data Mining, 150 stars on the real frame: median difference 0.0003 mag (MAD 0.0005; max 0.022 mag for one star).
- Synthetic sequence with up to 3.5 px drift and a fixed WCS: 100 % of measurements obtained, constant stars 0.010 mag rms, variable recovered (correlation 0.998) in Data Mining and Light Curves.
- Centroid accuracy vs `centroid_2dg` on simulated stars (FWHM 2.5–5 px, 2·10³–2·10⁵ ADU): equal or better.
- 26 automated tests (4 new: sky statistics = astropy, centroid accuracy, far-jump rejection, cache round trip); GUI Data Mining run twice (second run from cache, identical results); Light Curves regression.

### Not done (by choice)
- Parallel processing and the analysis-pipeline speed-ups (shift analysis, detection) — not needed for a few dozen frames on a laptop.

---

## [4.16] — 2026-11-04 — science revision (code review step 3 + remaining items)

**These changes alter numerical results.** Originals of all changed files are in `backup_v4.15/`. Measured effects refer to `AE_UMa_{V,B}mag_April13_stacked.fits` (V: 49-frame average, B: 8-frame average) with your session settings and the cached ATLAS refcat2 catalogue.

### Changed — noise model (review S1)
- New `photometry/noise.py`, used by the pipeline (`aperture_phot.py`), Light Curves (`time_series.measure_star`), Data Mining and the viewer:
  `var = F_net/g_eff + k² · A · σ_sky² · (1 + A/n_sky)`.
  - Poisson term from the **net** flux (was the raw aperture sum incl. sky → sky counted twice).
  - **Effective gain** `g_eff = gain × N` for averaged stacks (`STACKCNT`/`NCOMBINE`/`NSTACK`), new setting *Stacked images* = average / sum / none (default average). Data Mining previously assumed gain = 1.
  - `n_sky` = annulus pixels after sigma clipping (was all pixels).
  - New setting *Sky noise factor* k (default 1) for correlated noise in registered stacks; each pipeline run prints a **blank-sky noise check** (1500 empty apertures). AE UMa: k = 1.40 (V), 1.33 (B).
- Effect: median magnitude errors 4–5× smaller in V (e.g. 0.087 → 0.019 mag at m_inst −9…−8), 2× smaller in B. A Monte-Carlo test (`tests/`) confirms quoted errors = actual scatter (±15 %).
- Light-curve cache renamed to `time_series_cache_v2.json` and keyed by the noise settings (old measurements are re-measured).

### Changed — zero-point calibration (review M3, H6, saturation)
- ZP uncertainty = error of the median, 1.2533 σ/√N (was the star-to-star scatter σ, also added to every star's error; 0 for a single star → now 0.05). AE UMa V: 24.034 ± 0.0013 (scatter 0.037, 1199 stars); v4.15: 24.036 ± 0.020.
- Calibration stars additionally require raw peak ≤ *Max Peak for Calib Stars* (new setting, default 30 000 ADU; non-linearity in stacks), no neighbour within the annulus (*Exclude blends*, default on) and a complete aperture.
- More stars pass the SNR ≥ 10 cut now that errors are realistic (V: 1286 instead of 789 matches).
- Colour dependence of the ZP is fitted and reported (pipeline magnitudes stay **untransformed**, now stated in the report). AE UMa: dZP/d(B−V) = −0.003 ± 0.003 (V), +0.103 ± 0.009 (B).
- *Catalog Search Radius* = 0 → automatic (image half-diagonal + 1′; AE UMa 87.7′); a note is logged when the radius covers only part of the image. Used consistently by pipeline, shift analysis, colour fit, differential photometry and AAVSO sequence query.
- Results CSV: new columns `peak_raw`, `saturated`, `blended`, `n_sky`, `bkg_median`, `bkg_std`.
- Stars whose aperture is not fully on the image are skipped (flag *edge*) instead of getting negative fluxes (review M1); same in Light Curves and the viewer.
- New setting *Detection FWHM* (was fixed 3.5 px); log note when the measured FWHM differs by > 30 %.

### Changed — colour transformation (review S2)
- Star selection: SNR ≥ *Min SNR (colour fit)* (default 50) in both filters, peak ≤ peak limit, not saturated/blended/variable, optional faintest catalogue V.
- Weighted least squares (CSV errors + 0.02 mag catalogue error), iterative robust 3σ clipping (MAD scale; was one 2σ pass with std). Tbv from fitting (b−v) vs (B−V) and inverting.
- Coefficient errors, χ²_ν, consistency check `Tbv = 1/(1 − Tb_bv + Tv_bv)`, V-term residuals vs magnitude in the report; JSON stores errors, consistency and selection.
- AE UMa field: **Tbv 0.970 ± 0.011, Tb_bv 0.014 ± 0.008, Tv_bv 0.033 ± 0.007, consistent** (implied Tbv 0.981). v4.15: 0.921 / 0.149 / 0.015 (inconsistent: implied Tbv 1.15).

### Changed — differential photometry (review S3, S4)
- Default **ensemble** of all suitable comparison stars (SNR ≥ 30, peak ≤ limit, no blend, not variable, −0.2 ≤ B−V ≤ 1.6), 3σ-clipped mean zero points with errors of the mean. *Automatic single star* now picks the star closest to the field's median brightness/colour (was: the brightest). Name/coordinate mode unchanged.
- **B = V + (B−V)**: B, V, B−V are now consistent (max |B−V − B_V| 0.208 → 0.0001 mag).
- New columns `B_err`, `V_err`, `B_V_err` (instrumental, zero-point and coefficient errors × colour difference to the comparison stars) and `is_comp`.
- Optional **check star** (name or RA Dec) reported against the catalogue.
- AE UMa field: ΔV (calibrated − ATLAS) mean +0.083 → **+0.011** mag (426 comparison stars); check star 000-BJS-557: dV = +0.015, d(B−V) = +0.027.

### Changed — Data Mining
- Per-star photometric error (noise model) → CSV columns *Phot. Error (median)* and *RMS / Phot. Error* (≈ 1 for constant stars); a Suspect must also have RMS ≥ 2× its own error.
- Excess RMS computed in quadrature, √(RMS² − σ_exp²) (was linear difference).
- *Fast Test Mode* off by default and clearly labelled.
- Settings read on the GUI thread; status updates via the GUI thread.
- Fixed: crash in the scatter plot when only a few stars were available (scalar noise-floor function).

### Changed — FITS Viewer
- Magnitudes use the pipeline's photutils aperture photometry (`exact`, clipped annulus); no silent fallback to the Gaussian-fit magnitude; the clicked star's calibrated magnitude now uses the aperture magnitude (shown alongside "PSF M") so it is consistent with the ensemble ZP (review M11).
- VSX search radius = largest centre-to-corner distance (was capped at 45′; review M7).
- Image held as float32 (half the memory); click fit uses `TRFLSQFitter` when available.

### Changed — OSC split (review M9)
- All old WCS scale/distortion keywords (CD, PC, CDELT, CROTA, SIP) replaced by the rescaled solution; SIP dropped with a note.
- Float input stays float32; averaged G channel written as float32; integer R/B as uint16 (rounded).
- Warning if the chosen Bayer pattern differs from header `BAYERPAT`.

### Added
- `tests/test_calibra.py`: 22 automated tests (filters, noise model incl. Monte-Carlo error check, B−V consistency, robust fit, image calibration, Data-Mining alignment). Run with `python -m pytest tests -q`.

### Not changed (deliberately)
- Instrumental magnitudes are not normalised per second (would change the meaning of all stored default zero points).
- No AAVSO "fainter-than" reports; flexible-aperture factor default stays 2.0 (1.5 × FWHM is usually better for faint stars — try it).
- The default *Min SNR for Calib* stays 10; with realistic errors you may raise it (e.g. 20–30) to reduce the ZP scatter.

### Tested
- Pipeline v4.15 vs v4.16 on both AE UMa stacks; colour fit and differential photometry on the new CSVs (numbers above).
- Synthetic: Monte-Carlo error check, light-curve modes (unchanged results for single frames), OSC split with CD+SIP header (positions agree to < 0.01″), Data Mining (variable found, constant stars RMS/error ≈ 1.0).
- Headless GUI: pipeline run with automatic catalogue radius, Data Mining, FITS Viewer, Light Curves (calibrated/relative), File Manager, header editor, invalid-number handling.

---

## [4.15] — 2026-11-04 — bug-fix release (code review, steps 1 + 2)

Based on `Calibra_code_review_2026-11-04.md`. No change to the photometric methods; the science changes of review step 3 (error model, colour fit, multi-star differential ZP) are **not** included yet. All originals of changed files are in `backup_v4.14/`.

### Fixed — wrong inputs reaching the science code
- **One B/V filter classification** (`photometry/filters.py`, `classify_filter()`), used for File Manager counts, flat selection (GUI + pipeline), catalogue band in `match_and_calibrate` (new `band=` argument), default-ZP routing after a pipeline run, Light Curves file selection, the FITS Viewer's catalogue magnitudes and AAVSO labels. Previously five different rules: e.g. `Bessell V` / `Baader V` were calibrated against **B** magnitudes and got the B flat, and with FILTER=`B` the B zero point could be written into `default_zp_v`. Files that are neither B nor V are now reported instead of silently treated as V.
- **FITS Viewer close** (`fits_viewer.py` `on_close`) no longer exports automatically. Before, every close overwrote the Light Curves target name (→ `Target`), comparison-star names (→ `Uncataloged…`), magnitudes/B-V (→ NaN, offline or without catalogue match), replaced AAVSO sequence magnitudes by catalogue values, and replaced the fixed apertures by one star's flexible aperture — all saved to the session. Now: you are asked only if the selection changed; apertures only via *Export Aps*.
- **Export to Light Curves** (`gui.py` `update_light_curve_stars`): a star already configured within 3″ keeps its name, magnitude, B-V and source label; placeholder names never overwrite real ones (new uncatalogued stars get a `Jhhmmss±ddmmss` name); NaN is never written; the target keeps its name if it is the same star.
- **File Manager ticks** are kept across table refreshes (load, Refresh Headers, header save, after calibration/plate solve/OSC split) and saved in the session (`unchecked_file_paths`). Before, every refresh re-ticked all files.
- **"Remove Checked/Selected" → "Remove Highlighted"**: removes the highlighted rows; removing all checked files needs a confirmation. Before, with everything ticked by default, highlighting one row and pressing Remove emptied the list.
- **Bias/flat calibration** (`image_calibration.py`):
  - output named `cal_<input file>` (was: from the `FILENAME` header, which stacks inherit from a sub-frame → calibrated stack not found, GUI silently kept the uncalibrated file; stacks could overwrite each other);
  - saved as 32-bit float without clipping/truncation (was: clipped at 0 and cast to uint16); `BZERO/BSCALE/BLANK` removed, `CALSRC` added;
  - new option *"Master flats are already bias/dark-subtracted"* (default ON = previous behaviour); untick to subtract the bias from raw master flats; normalised flats are detected;
  - size mismatch → frame skipped with a clear message (was: warning, then crash); flat pixels < 5 % of the median are left uncorrected (was: divided by 1e-6);
  - success = file written in this run (was: any existing `cal_*` file, also from older runs); calibration files are closed; Tk state is read before the worker thread starts.
- **Data Mining frame alignment** (`data_mining.py` `calibrate_and_analyze`): magnitudes are stored per frame index (NaN-filled). Before, a star missing in one frame (exception part-way through a frame) shifted all its later values to the wrong frames or raised `IndexError`.

### Fixed — robustness and visibility of errors
- Error dialogs of the Calibration, Plate-Solve, OSC-Split, Data-Mining and ensemble-resolution threads raised `NameError` (`lambda: … {e}` after `e` was deleted) — the dialogs now appear.
- Invalid or empty numeric fields: `read_tk_var()` parses the raw text and reports *which* setting is wrong (was: uncaught `TclError`, console traceback only; `IntVar` silently turned `3.7` into `3`). A global Tk error handler shows any remaining callback error in a dialog.
- Analysis pipeline: errors in the worker thread are shown in a dialog; GUI widgets are updated on the GUI thread; the session log file is closed after each file.
- `calibra.py`: one corrupt/failing file no longer aborts the whole batch (per-file try/except with traceback and summary).
- Console output (`StdoutRedirector`) from worker threads is queued and inserted by the GUI thread (tkinter is not thread-safe).
- **FITS header editor**: `<file>.bak` backup before the first save; unchanged cards keep their original value and type (`'007'` stayed `'007'`, not `7`); edited string cards stay strings; `nan`/`inf` saved as text (previously the whole save failed); COMMENT/HISTORY cards are written (previously silently dropped). Data, `BITPIX` and `BZERO` are untouched (verified).
- **Plate solving** (`plate_solve.py`): solution file is `<name>.wcs` for any extension (`.FIT`/`.fts` previously pointed to the FITS file itself → false "solved"); stale `.wcs` removed before solving; result must contain a celestial WCS; 10-minute timeout; clear message if ASTAP is not found; data read without memory mapping before overwriting the file.
- **RA/Dec region filter** (`star_detection.py`) works (bounds were passed to `SkyCoord` without units → always fell back to *all*); sexagesimal input and regions crossing RA 0/360° supported.
- **Session**: loading a session twice no longer duplicates files.
- **Two `on_reset_ensemble` functions** merged; both buttons now also clear the check-star selection and leave the target unchanged.
- Data Mining → *Open in FITS Viewer* passes the configured catalogue, filter keywords and matching default ZP.

### Fixed — small / low severity
- `calibration.py`: ATLAS stars lacking g **or** r get no B/V (was V := g and B := r); VSX cache-coverage and radius tests include cos δ (RA distances were overestimated by 1/cos δ — at Dec 44° known variables near the edge of the cached circle were missed: on the AE UMa V stack 108 instead of 64 VSX stars are now excluded from the zero-point set; ZP 24.037 → 24.036); duplicated table separator in the calibration report removed; online catalogues no longer labelled "Local File".
- `shift_analysis.py`: uses the configured catalogue search radius (was fixed 15′ → separate catalogue query).
- `psf_fitting.py`: FWHM = mean of |σx|,|σy| (was |mean|, wrong for opposite signs); divergence check on both axes.
- `color_calibration.py`: invalid escape sequences (`\c` SyntaxWarnings) fixed.
- `FITSInspector.py` marked as unused/deprecated (it is not called anywhere).
- Version 4.15 (window title, AAVSO `#SOFTWARE`).

### Tested
- Pipeline on `AE_UMa_Vmag_April13_stacked.fits` (offline catalogue cache), v4.14 vs v4.15: ZP 24.037 ± 0.021 vs 24.036 ± 0.020; difference fully explained by the VSX cos δ fix; shift analysis runs with the configured radius.
- `classify_filter` unit cases (Vmag, Bmag, B, V, Bessell V, Baader V, SBIG V, Johnson-B, JohnsonV, Vmag_2, L, R, Master_L, …).
- Headless GUI: filter counts (`4 files (2× V, 1× B)` with Vmag/Bmag/Bessell V/L), ticks survive Refresh, Remove Highlighted, header-editor round trip (backup, `'007'` kept, `nan` as text, HISTORY added, uint16/BZERO intact), invalid number → clear dialog, FITS Viewer on the real V stack: plain close changes nothing; explicit export (offline placeholders) keeps AE UMa, 000-BJS-55x names and magnitudes, no NaN.
- `calibrate_image` synthetic test (float32 output, flat field correct, size mismatch → not calibrated); Data Mining with a partial frame (no crash, injected variable found); light-curve modes regression (raw/relative) unchanged.

---

## [4.14] — 2026-11-04

### Added — Light Curve Modes (Light Curves tab)
- **New "Light Curve Mode" box** at the top of the Light Curves tab with three modes:
  - **Calibrated magnitudes** (default; identical to v4.13 behaviour): ensemble differential photometry using catalogue magnitudes, B-V, colour term and extinction. Writes the AAVSO report.
  - **Relative flux**: reference stars are used **only through their measured ADU**; catalogue magnitudes, B-V, colour term and extinction are ignored.
    `rel_flux = F_target / Σ F_ref`, with `σ_R = sqrt((σ_Ft/S)² + (F_t·σ_S/S²)²)` and `σ_S = sqrt(Σ σ_Fi²)`.
    Also gives the differential instrumental magnitude `Δm = -2.5 log10(rel_flux)`, the per-frame ensemble flux, a transparency-corrected target flux in ADU (`flux_corr_adu = rel_flux · ⟨S⟩`), the check star relative to the ensemble, and each reference star relative to the sum of the *other* references (stability diagnostic, needs ≥2 refs).
  - **Raw ADU**: background-subtracted net flux of the target in ADU with CCD-equation uncertainties. **No reference or check stars required.** Reference/check stars, if defined, are measured for display and statistics only and are *not* used to correct the target.
- **Automatic Raw ADU**: checkbox *"Automatically use Raw ADU when no reference stars are selected"* (default on). When *Generate Light Curve* is pressed with no reference star ticked *Use*, the mode switches to Raw ADU and an information box explains this. With the box unticked the previous error message is shown.
- **ADU/s option**: checkbox *"Raw ADU: normalise to ADU/s (divide by EXPTIME)"* for sequences with varying exposure times.
- **Flux vs. magnitude plotting** for the uncalibrated modes: checkbox *"Raw/Relative: plot flux"*. Flux plots are not inverted; magnitude plots are. Axis labels adapt automatically. The *Customize Plot* window inherits the choice (default Y label and Y inversion set by mode).
- **Mode-aware results table**: columns are relabelled `Flux [ADU]` / `Flux [ADU/s]` / `Rel. Flux` and `Check Flux` in the uncalibrated modes.
- **Mode-aware Analysis Summary**: mean, standard deviation, relative scatter (%), peak-to-peak and median formal error of the target; scatter of check and reference stars in % and approximate mag.
- **Separate output files** for the uncalibrated modes: `light_curve_<target>_rawADU.csv`, `plot_<target>_rawADU.png`, `light_curve_<target>_relflux.csv`, `plot_<target>_relflux.png`. Calibrated outputs keep their old names, so earlier results are never overwritten by uncalibrated runs. No AAVSO report is written in the uncalibrated modes.
- New CSV columns in uncalibrated modes: `lc_mode`, `flux_unit`, `flux`, `flux_err`, `target_adu`, `target_adu_err`, `exptime`, `check_flux`, `check_flux_err`, `ens_flux`, `ens_flux_err`, `ref_fluxes`, and (relative mode) `flux_corr_adu`, `flux_corr_adu_err`.
- "What does this do?" help for the Light Curves tab describes the three modes.
- New session settings (saved in `calibra_session.json`): `ts_lc_mode`, `ts_auto_raw`, `ts_flux_per_second`, `ts_plot_flux`. Older session files load fine (defaults apply).

### Changed
- `photometry/time_series.py` → `run_time_series_photometry()` has two new keyword arguments, `lc_mode='calibrated' | 'relative' | 'raw'` and `flux_per_second=False`. Default behaviour is unchanged.
- Outlier flagging (rolling median + MAD) works in flux space for the uncalibrated modes (minimum jump 5 % of the median flux ≈ 0.05 mag). Frames with non-finite values (e.g. a negative net flux in Raw ADU mode) are kept and flagged `SUSPECT` instead of being dropped.
- `plot_light_curve()` handles all modes (`plot_options['y_quantity'] = 'flux' | 'mag'`), uses an object-oriented matplotlib `Figure` when saving to file (safe to call from the worker thread), and only skips the legend when there is nothing to show.
- CSV writer uses the union of all result keys (robust against rows with differing columns).
- Version bumped to 4.14 (window title and AAVSO `#SOFTWARE` header).

### Fixed
- **Light-curve plot file was never written**: the "Saved Plot" path shown in the summary (`plot_<target>.png`) was not actually created; instead every preview redraw wrote a stray file named `.png` into the working directory. The plot is now saved to the stated path and the stray file is no longer produced (an old `.png` in the Calibra folder can be deleted).
- **HJD silently became JD on cached re-runs**: when photometry was taken from the session cache for FITS files without `SITELAT`/`SITELONG`/`SITEELEV`, `get_hjd()` received `None` for the site coordinates, failed, and the time fell back to mid-exposure JD without the heliocentric correction (up to ±~8 min). Missing keywords now correctly fall back to the site latitude/longitude from the GUI. AAVSO reports produced from such cached re-runs before v4.14 may be worth regenerating.

### Tested
- Synthetic 30-frame sequence (sinusoidal variable + cloud-like transparency changes, 2 refs + check): Raw ADU recovers the injected flux, Relative flux recovers the injected ratio and removes the transparency variations; scatter matches the propagated errors (≈2.0 % vs. 2.15 %). Calibrated mode unchanged.
- GUI driven end-to-end (all modes, auto-switch, table, summary, plot toggle, Customize Plot, file outputs).
- Real data `AE_UMa_Vmag_April13_stacked.fits` with the session's ensemble: Calibrated V = 11.328 ± 0.007; Relative flux + ensemble catalogue magnitudes = 11.333 ± 0.003 (agree within the zero-point scatter of 0.006); Raw ADU = 121 948 ± 315 ADU.

---

## Earlier history (v3.0 – v4.13)

Summaries taken from earlier README versions.

### v4.13 (2026-05-28)

- **VSX Magnitude Limit Filter**: Added a `Max Mag (mag)` spinbox filter in the FITS Viewer sidebar (defaulting to `15.0`) to dynamically hide/show variable stars based on their peak magnitude limit.
- **VSX Amplitude Filter**: Added a `Min Amp (mag)` spinbox filter to show only variables with a variability amplitude above a specified threshold (e.g. `0.2` mag), decluttering the FITS canvas.
- **Immediate WCS Projection in FITS Viewer**: Variable stars are now plotted immediately using their WCS projected coordinates upon loading a FITS image (without requiring previous pipeline photometry results). They automatically refine to centroid coordinates if matching pipeline detections are present.

---

### v4.12 (2026-05-25)

- **Configurable Centroid Tracking**: Added user-configurable settings under a new "Centroid Tracking" block in the Settings tab, allowing customization of the Initial Search Radius (default 15.0 px) and Max Tracking Shift (default 4.0 px) to handle wide fields or distorted optics at FOV boundaries.
- **AAVSO Chart ID & Check Star Magnitudes**: Added an "AAVSO Chart ID" input field in the Light Curve tab to include the CHART keyword (Sequence ID) in AAVSO reports. Fixed the check star magnitude in AAVSO reports (`KMAG`) to output the dynamic frame-by-frame measured magnitude instead of repeating a static catalog magnitude.
- **Interactive Scatter Plot Context Menus**: Enhanced the Stellar Variability scatter plot. Users can now right-click any star directly on the plot to summon the context menu (with options to "Send to Light Curves" or "Open in FITS Viewer"), fully supporting hidden non-suspect stars.
- **Advanced Light Curve Customization**: The Time-Series module now features interactive inline visibility toggles and a dedicated "Advanced Plot Customizer" window. Users can dynamically toggle the target star, check star, and individual reference stars, set custom plot titles, axis labels, manual Y-axis limits, edit legend labels, and change colors/marker symbols. The plot redraws instantly, and customized plots can be exported to high-resolution images.
- **Reference Star Statistics**: The Time-Series Analysis Summary now includes a scrollable detailed breakdown of statistical metrics (bias, standard deviation, and precision) for every individual reference star in the ensemble, alongside the check star.
- **VSX Name Resolution Fallback**: If standard name resolution (Simbad) fails for a Target or Reference Star, Calibra now automatically falls back to searching the AAVSO Variable Star Index (VSX) database by name to resolve coordinates (e.g., for `NSVS 4892894`).
- **Data Mining Context Integration**: Sent suspects from the Data Mining module to the Time-Series tab now automatically extract their official VSX names or Catalog IDs, resorting to `DM_xxxx` only if entirely unknown.
- **Context Viewer Configuration Inheritance**: Fixed a bug where launching the FITS Viewer from the Suspects context menu failed to inherit GUI settings, causing the viewer to fallback to hardcoded default aperture sizes (8/15/20).
- **Robust Time-Series Outlier Rejection**: Replaced the static global 3-sigma rejection algorithm with a Rolling Median and MAD-based robust outlier detector. This correctly preserves true stellar variability (like large amplitude eclipses) while still flagging sudden anomalous spikes.
- **Interactive Flag Toggling**: Added a right-click context menu to the Time-Series Numerical Results table, empowering users to manually toggle the `SUSPECT` / `OK` status of any data point, instantly updating the plot.
- **AAVSO Sequence Persistence & Viewer Toggles**: Fixed a session loading bug where AUIDs were overwritten by Gaia IDs upon restart by fully persisting the AAVSO Sequence Cache. Added interactive visibility toggles in the FITS Viewer for both AAVSO Sequence Stars and User-Selected Stars (Target/Ref/Check) to allow an unobstructed view of raw image data.
---

### v4.1

- **Data Mining Robustness**: Relaxed the VSX cross-match radius from 5 arcsec to 10 arcsec and added adaptive bounding box calculations to prevent `Max stars` warnings and WCS boundary clipping issues. Implemented advanced outlier rejection using Median Absolute Deviation (MAD) to correctly classify stars with extreme frame-to-frame magnitude jumps as `NOISY` rather than false-positive variables.
- **Interactive Data Mining UI**: Enhanced the Data Mining tab with an interactive variability diagram (clicking points highlights rows, selecting rows draws a yellow halo), a new "Valid Frames" column, and a fast "Preview Light Curve" pop-up for rapid candidate review.
- **Interactive FITS Header Editor**: Added a new graphical editor accessible via the File Manager to inspect, modify, add, or delete FITS header keywords and values, providing a quick way to fix missing data like filters or exposure times.
  
---

### v4.0

- **Data Mining & Variable Star Discovery**: Added an automated data mining tab to scan FITS sequences. Combines DAOStarFinder star tracking, global ensemble detrending, and statistical excess RMS scatter calculations (Poisson noise floor modeling) to identify candidate variable stars. Automatically cross-matches candidates against the AAVSO International Variable Star Index (VSX) to label known variable types and highlight new discoveries.
- **One-Shot Color (OSC) Demultiplexing**: Added a dedicated pre-processing tab to split raw color Bayer FITS files into Red, Green, and Blue channels. Supports `Superpixel` (2x2 -> 1px, preserving physical flux with automatic WCS scaling) and `Bilinear` interpolation methods. Automatically imports split frames back into the File Manager.
- **Interactive FITS Viewer Keyboard Shortcuts**: Hover the mouse cursor over a star in the FITS Viewer and press single-key hotkeys to instantly assign stellar roles (`V` for Variable, `R` for Reference, `C` for Check) or press `Delete`/`Backspace` to remove a marker, bypassing right-click menus entirely for lightning-fast sequencing.
- **Integrated FITS Viewer Launchers**: Added `Open Selected FITS in Viewer` buttons in both the main File Manager toolbar and the Light Curves analysis panel. Allows users to instantly open any selected image, view stellar profiles, and synchronize targets/check stars bidirectionally with a single click.
- **Educational Quick-Help Modals**: Added `❓ What does this do?` popup helpers next to all execution buttons in FITS Calibration, ASTAP Plate Solving, and Time-Series Photometry tabs, offering detailed guides on theoretical principles.

### v3.2 (2026-05-17)

- **AAVSO Extended Format Compliance**: Fully standardized light curve reports meeting strict AAVSO requirements (GROUP, CHART, precision limits, and COMMENTS headers).
- **Persistent Settings Integration**: AAVSO Observer Code and Observer Name are now persisted globally and synchronized across the software.
- **AUID & Alias Awareness**: The Light Curve tab and viewer display official AAVSO aliases (AUID) while calculating true fluxes from the underlying catalog magnitudes.
- **Flexible Color Transformations**: Explicit on/off switches for transformations with automatic #TRANS flag handling.

### v3.1 (2026-05-13)

- **Interactive FITS Viewer — Role-Based Star Marking**: Right-click any star to assign it as **Variable** (red), **Check** (blue), or **Reference** (green). Markers are persistent with aperture/annulus overlays and are listed in dedicated side panels.
- **Real-Time Radial Profile Analysis**: Clicking any star instantly displays a PSF radial profile plot with Gaussian fit overlay, aperture boundary, and annulus boundary — enabling immediate visual verification of photometry settings.
- **In-Viewer Aperture Tuning**: Aperture radius, annulus inner, and annulus outer values are displayed and editable directly inside the viewer. Changes take effect immediately for subsequent markings.
- **Bidirectional Star Synchronization**: Stars defined in the Light Curves tab (target, check, references) are automatically pre-marked when opening the viewer. Conversely, clicking "Export Stars to LC Tab" pushes viewer selections back to the main GUI, automatically triggering catalog magnitude lookups.
- **Bidirectional Aperture Synchronization**: Click "Export Aps to Settings" to push refined aperture/annulus values from the viewer back to the main Settings tab.
- **Darkened FITS Display**: The image rendering now floors the display range to the median, providing high-contrast star visibility against a dark background.

### v3.0 (2026-05-10)

- Centralized File Management with persistent FITS File Manager.
- Unified Analysis & Calibration workflow tab.
- Plate Solving integration via ASTAP.
- Modern deep-blue professional theme with scrollable interfaces.
- Ensemble Photometry scaling for time-series analysis.
