# Calibra: Photometry of Variable Stars from FITS Images

**Version:** 5.34 — 2026-12-23  
**Developed by:** Stephan Pomp, Google DeepMind Antigravity and Claude (Anthropic)  
**Licence:** GNU General Public License v3 (see [LICENSE](LICENSE))

Calibra is a Python program with a graphical interface (tkinter) for photometry of monochrome (and split one-shot-colour) FITS images: zero points against catalogue stars, colour transformation for B and V, ensemble differential photometry, light curves with AAVSO-format reports, period analysis, an interactive FITS viewer, a search for unknown variables, an observation planner and a night-plan export for N.I.N.A.

The code was created with lots of help from Google Antigravity (various agents) and, from v4.14 on, Claude (Anthropic), guided, tested and debugged by me. I have made several tests to verify the results and ensure the results are reasonable. This code is far from what codes like, e.g., AIJ, ASTAP or Tycho Tracker can do. The purpose is simply to have a playground for understanding the principles of CCD/CMOS based photometry and having a tool to compare to what AIJ, ASTAP or Tycho Tracker provide as fluxes, zero points, etc. However, I have used the code to produce reports for AAVSO (time-series) with my observations as I am quite happy with the results so far.

---

## Main features

- **Zero points and colour transformation** from ATLAS-RefCat2, APASS (DR9/DR10), Gaia DR3 or Landolt stars; known variables (VSX) excluded automatically.
- **Light curves** (calibrated magnitudes, relative flux or raw ADU) with ensemble comparison stars, check star, full error propagation and AAVSO extended-format reports; forced photometry and frame combining for **faint targets**.
- **Field Variables**: light curves of many known variables in the same frames at once.
- **Period Analysis**: Lomb–Scargle, PDM, BLS, spectral window, prewhitening, phase plots, times of maximum and O–C.
- **AAVSO Data**: observations downloaded from the AAVSO International Database - plot, compare with own data, period analysis.
- **Calibration frames**: master bias/dark/flat built and selected automatically, calibration on the fly.
- **Plate solving** with ASTAP (with a position guess from the object name).
- **Interactive FITS Viewer** with catalogue and VSX overlays, radial profiles and star marking.
- **Data Mining**: search for unknown variables from excess scatter.
- **Cluster CMD**: colour-magnitude diagrams of open and globular clusters - aperture or PSF photometry, reddening, main-sequence fit and distance, isochrones and age, horizontal-branch distance and metallicity of globulars ([handbook](docs/CMD_handbook.html)).
- **Grating spectra**: slitless spectra (e.g. Star Analyser) in the FITS viewer - extraction, wavelength scale, line identification, deblending in crowded fields and spectral classification with the Pickles library.
- **Local catalogue copies** first, online services (VizieR, SIMBAD, AAVSO) only when needed.
- **Observation planner** and **night plan for N.I.N.A.** (simple sequencer).

## What's new in v5.34 (2026-12-23)

- **Comparison stars checked over the whole run** (Light Curves, calibrated): a comparison star whose catalogue value does not fit the others (offset > 3σ including the catalogue errors) is left out in all frames instead of frame by frame. The zero point no longer jumps. The report table goes to the run log, the summary and the CSV header; the AAVSO notes list only the stars used.
- **Target colour check:** a light-curve run with transformation asks first when the assumed colour was set for another target.
- **Saturation limit of comparison stars per instrument setup:** a measured linearity limit can be set in the setup (ED102 1×1 gain 0: 63 000 ADU, measured on AE UMa). Without one, Calibra finds the saturation level of the run from flat-topped stars in the frames, e.g. 33 000 ADU for MWT frames on 2026-11-27/28.

## What's new in v5.33.1 (2026-12-23)

- Fixed: the FITS viewer did not open ("unknown option -padx"), a regression since v5.29.

## What's new in v5.33 (2026-12-23)

- **Times of minimum of eclipsing binaries** (Period Analysis, section 4): Kwee–van Woerden method with KvW and bootstrap errors. Minima are found in each night or predicted from a given ephemeris (primary and secondary); partly observed minima are rejected. Includes an O − C diagram and `minima_<name>.csv`.
- **Minimum or maximum of any part of a light curve** (Period Analysis): drag over the light curve, then fit a polynomial, a symmetric polynomial or Kwee–van Woerden; time and brightness come with errors.
- Fixed: short HJD forms (HJD − 2450000) for dates after 2023 were read as HJD − 2400000.
- **Observation Planner** lists the predicted minima of eclipsing binaries (Min I / II) and the maxima of short-period pulsators from the GCVS ephemeris, in local time while the star is observable, with an option to show only stars that have one.

## What's new in v5.32 (2026-12-23)

- **Vespera II and other colour (OSC) cameras:**
  - *OSC Channel Split* reads the Bayer pattern from the header and names the channels with the AAVSO codes TG / TB / TR.
  - TG is calibrated against V (TB against B, TR against R) in Light Curves and Field Variables; the AAVSO report keeps FILT = TG.
  - The split keeps the SIP distortion, adds exposure time, focal length and pixel size from the Vespera keywords, and sets the 12-bit saturation level (4095 ADU).
- The airmass is computed from the site, the target and the time when the header has none.

## What's new in v5.31 (2026-12-23)

- **Period Analysis, new section 5 "Given ephemeris and literature models":**
  - Phase plot with a published (or your own) ephemeris of maximum light, with O − C of the observed maximum.
  - Comparison of your light curve with a published multi-frequency solution: amplitudes and phases fitted, or the published shape with fitted phase shifts, or as published.
  - Example models for AE UMa from Hintz et al. 1997 and Niu et al. 2017 in `examples/literature_models/`.
- Given frequencies can be kept fixed in the frequency fit, and *Add Frequency…* accepts several values at once.

## What's new in v5.30 (2026-12-23)

- Five open cases of the third code review fixed:
  - **Neighbour correction:** without SATURATE in the header, the PSF fit uses the saturation limit from Settings (before, the brightest star's core was always masked).
  - **Comparison stars with the same label** (e.g. two "120") no longer overwrite each other in Light Curves and Faint target.
  - **Local catalogues near the celestial pole:** exact radius cut.
  - **AAVSO Data:** your own curve is shifted against the AAVSO points of its own band only.
  - **Local catalogue configuration:** read safely when two threads start at once.

## What's new in v5.29 (2026-12-23)

- Second code review, sections 2–6:
  - **GUI:** settings that did nothing are gone; Period Analysis, FITS viewer and Cluster CMD handle invalid input and stale results; the observer name goes into the light-curve CSV.
  - **Threads:** all worker threads get their settings from the main thread; a second calibration batch can't start while one runs; session and priority list are written atomically; cloud-only OneDrive files are not opened by accident.
  - **Speed** (same results): local catalogue conversion 10× faster, aperture sums 50× faster, Cluster CMD fit in the background, AAVSO Data redraws without recomputing HJD, faster Data Mining, spectra batch, two-band partner search and polar catalogue fields.
  - **New option:** "fast PSF" for the neighbour correction in Light Curves (about 3× faster per frame, slightly different fluxes; off by default).
  - **Clean-up and references:** unused code removed; `docs/references.md` checked against the code and extended.
- Third code review, also in 5.29:
  - **Results:** FITS cubes in Light Curves; GCVS amplitudes read as magnitudes; the Gaia DR2 zero point for Cantat-Gaudin member files; both fixed parameters kept in the globular-cluster fit; NINA exposure for every filter; standards matched one-to-one; a cached rerun keeps HJD.
  - **GUI and files:** cloud-only OneDrive files skipped in more places; caches, masters and calibrated frames written atomically; Data Mining, Period Analysis, plate solving and Field Variables fixes.
  - **Speed and clean-up:** an unchanged Light Curves rerun reads no frame again; one File Manager refresh per batch; faster viewer markers; more unused code removed and references added.

## What's new in v5.28 (2026-12-22)

- Fixes from the second code review that can change results:
  - **Faint-target mode** now uses the same frame time and the same saturation check as normal Light Curves, and no longer jumps when a comparison star is missing in some frames.
  - **Light-curve files keep the labels of their run** (target, filter, transformation, chart): regrouping after a multiband run no longer writes R data under the V name.
  - **Multiband:** a cancelled run writes no submission file.
  - **Field Variables** uses the colour coefficient of its own band.
  - **"Toggle SUSPECT"** also rewrites the CSV and the AAVSO file.
  - **AAVSO charts:** stars with a missing value ("—") are kept, and AUIDs south of the equator are found.
  - **Plate solving:** a re-solve removes the old WCS keywords.
  - **Planner:** correct summer time without a time-zone setting, and the right night when dusk falls after midnight.
  - **Cluster CMD:** stacking weights include transparency, and the parallax zero point is chosen by Gaia release.
  - **FITS viewer:** no variable name for stars that are only near a variable, and measurements on the calibrated frame.
  - **Data Mining:** "Clear Measurement Cache" works, and CST stars are no longer counted as known variables.
  - **AAVSO files with a single comparison star** give instrumental CMAG/KMAG, as the AAVSO Extended Format defines them (ensembles unchanged).

## What's new in v5.27 (2026-12-22)

- Duplicated GUI code merged (about 400 lines less): the "What does this do?" windows, the star-name check and RA/Dec boxes of Differential Photometry, the list of ticked files, the Data Mining diagram, the binned phase curve, the faint-target measurement.
- Fixes found on the way: Differential Photometry with a manually entered target and the default reference-star setting stopped with an error; after "remove suspect" in Data Mining the expected-noise curve disappeared.

## What's new in v5.26 (2026-12-22)

- **Faster, with identical results:** star positions / FWHM (pipeline, Light Curves, faint target) about 2x faster; the spectral window in Period Analysis 100x faster for long data sets; HJD of all targets of a frame in one step (Field Variables); grating-spectrum extraction in crowded fields about 1.7x faster.
- The user manual starts with a short table of the development instead of a long paragraph per version.

## What's new in v5.25 (2026-12-22)

- Clean-up after the code review: unused functions, imports and variables removed, the never-used manual bias/flat branch of the pipeline removed (master frames do this job), no more `time_series_cache_v2.json` (it was written after every run but never read).
- Docstrings for the central pipeline functions and four modules; literature references in the code and a new **[reference list](docs/references.md)**.
- The About tab shows the latest versions from CHANGELOG.md; the calibration info text describes the master frames; catalogue rows that cannot be read are counted in the console instead of being dropped silently.

## What's new in v5.24 (2026-12-22)

- v5.24.1: the window no longer freezes during catalogue and AAVSO look-ups (colour calibration, Differential Photometry, *Get AAVSO Ref Stars*, target *Fetch*, transformation coefficients, master list); faster Data Mining tables.
- **Stetson standard fields near the equator** are read completely (SA 92, SA 104, M 2, NGC 2264 had no standards); 14 Stetson fields of observed objects added to the local folder.
- Plate solving rewrites only the header, without the 1 s pause per frame; light-curve plots and tables are made in the main thread; loading a session reads no headers and opens no cloud-only files; faint target reads each frame once; faster local catalogue look-ups and master scans.

## What's new in v5.23 (2026-12-22)

- **Bug fixes from a full code review**: missing B−V/V in reference lists and AAVSO charts no longer read as 0; RA near 0h/24h; one detection per catalogue star; frames without a valid time skipped instead of JD 0; airmass "na" when missing; saturated comparison stars left out; weighted, clipped ensemble zero point; neighbour subtraction inside the aperture; A_V = 3.1·E(B−V) in the globular-cluster fit; planner nights across DST.
- GUI: no second light-curve run by double click; *Load Session* restores everything; pipeline run no longer stopped by unused fields; several Period Analysis, Data Mining, FITS Viewer and Differential Photometry fixes. Details in CHANGELOG.md.

## What's new in v5.22 (2026-12-20)

- v5.22.2: Light Curves takes the colour term from the instrument setup (on switching and after saving new coefficients) and asks before a run when the *Color Term* field differs from it; AAVSO comment names the catalogue actually used.
- v5.22.1: `Vmag`/`Bmag` frames are recognised as V/B with any active setup (before: "VMAG" offered as unknown filter in Light Curves when the frames were loaded with the MWT setup active); master flats are built per filter name (`B` and `Bmag` no longer mixed).
- **Master library**: one folder with the master bias/flats of all nights (e.g. `<library>/bin2_g100/flats/2026-11-05/`), set per instrument setup in *Pre-processing → Master Frames*. *Build / Update Masters* copies new masters there (never overwrites or deletes).
- Masters are **chosen by date**: the flat (and bias) nearest in time to each light frame, with an exact filter-name match first (`B` ≠ `Bmag`). A pop-up before a light curve warns when frames have no master or only a flat more than 3 days away; the CSV header and the AAVSO comment say which masters were used.

## What's new in v5.21 (2026-12-19)

- v5.21.2: the pop-up also warns when the frames contradict the active setup and no other setup fits (other **focal length**, binning, **camera gain setting**, sensor, camera); the camera gain setting counts in the setup match; the gain check accepts EGAIN × binning² (cameras that average binned pixels, e.g. MWT and ASI2600).
- v5.21.1: a **pop-up warns** when a light curve or *Multiband Analysis* is started with frames of another instrument setup (switch, run anyway or cancel); the binning now counts, so a 2x2 run is no longer taken for 1x1. Combined light curves: the AAVSO note *forced photometry at fixed position* only on points measured that way.
- Light Curves, **neighbouring stars**: a star next to the target no longer adds its light. Choose *Subtract catalogue neighbours* (their catalogue light inside the aperture is removed) or *PSF photometry* (all stars fitted together, as in Cluster CMD), for target, comparison and check stars alike. V0464 Cep: V 17.0 instead of 16.5 (faint target) or 15.3 (centroid on the neighbour).
- Faint target: the position no longer follows comparison stars with wrong chart positions (check star 0.3 mag too faint at a small aperture before).

## What's new in v5.20 (2026-12-19)

- v5.20.1: the stars are also found when the AAVSO files were moved out of the output folder. Calibra keeps its own record of the stars used and asks once for your reports folder. Rows of a previous variable are cleared.
- Light Curves: when frames are loaded, the variable's name (FITS header or file name) and the comparison and check stars of its latest AAVSO submission are filled in (option in the *Target Star* box; extra folders to search, e.g. the AAVSO reports folder).
- Multiband Analysis: the intermediate files go to `output/temp`; the output folder keeps only the submission file, the summary and the multiband plot.
- [CMD handbook](docs/CMD_handbook.html): Figure 1 corrected - B−V = 0 is defined by Vega (an A0 star near 9 700 K), not by a spectrum with equal B and V flux.

## What's new in v5.19 (2026-12-16)

- Cluster CMD, **globular clusters**: new fit type *globular cluster*. It gives the **distance from the horizontal branch**, the **metallicity** (or the reddening) from the giant branch, and the **age** by the vertical method if the turn-off is reached. If it is not, the fit tells you how much longer to expose. M 15 from 4 × 60 s in B and V: 10.6 kpc (Gaia-based 10.7), [Fe/H] −2.40 (spectroscopic −2.37).
- Crowded cores: PSF photometry refines the background from the residual image. Both bands are measured on one joint star list, with fainter stars confirmed in both stacks. M 2: core magnitudes now within 0.07 mag of ATLAS (before up to 0.97 mag too bright).
- [CMD handbook](docs/CMD_handbook.html): new parts on globular clusters (how to measure distance, metallicity and age) and a walkthrough with M 15, including an annotated CMD.

## What's new in v5.18 (2026-12-15)

- Cluster CMD, **globular clusters**:
  - The calibration can leave out the catalogue stars of the crowded core (*only beyond … arcmin*). A note says when the core stars deviate and from which radius the calibration is clean; before, they shifted the zero points of M 2 by 0.16 (V) and 0.25 mag (B).
  - The selection has a minimum distance from the centre.
- **Metal-poor isochrones** built in: PARSEC [M/H] −0.4 to −2.2, up to 12.6 Gyr, chosen next to the isochrone file.
- MWT test, 4 × 60 s in B and V: M 2 and M 15 give clean giant branches and horizontal branches, and distances from the horizontal branch within 3 % of Gaia (12.0 and 11.0 kpc).

## What's new in v5.17.2 (2026-12-14)

- Grating spectra, *Classify*: each star is fitted over its own mask. Blended wavelengths and the gaps left by other stars' zero orders are left out (widened by 8 nm), and outliers are clipped. Before, the steps and spikes left by the deblending pulled some types far off. M 38, *All stars* on the 5-frame stack: members within one spectral class of the CMD 86 → 94 % (clean) and 50 → 65 % (≥ 30 % neighbour light); the offset of crowded stars −0.17 → −0.07 dex.

## What's new in v5.17.1 (2026-12-14)

- Grating spectra, *Classify*: new entry **E(B-V) field** for the reddening of the field (e.g. a cluster's E(B−V) from the Cluster CMD fit). The instrument response and all templates then use it, so the spectral type comes from the spectrum and no longer repeats the reddened catalogue colour. M 38: Teff offset against the CMD −0.14 → −0.05 dex; 89 % of the clean members within one spectral class. *All stars (CSV)* adds the type the CMD suggests from the catalogue colour, next to the spectral type.

## What's new in v5.17 (2026-12-13)

- Grating spectra in **crowded fields**: in plate-solved frames every catalogued star's spectrum is modelled and fitted together with its neighbours (deblending). A click on a star or on its spectrum selects the catalogued star; blended wavelengths are shaded and the image along the spectrum is shown. M 38 (MWT, 120 s): flux scatter against Gaia 0.126 → 0.075 mag, colour 0.255 → 0.172 mag; for strongly contaminated stars 0.88 → 0.10 mag.
- *All stars (CSV)*: spectra (and optional classification) of all catalogued stars of the frame down to a magnitude limit, for comparison with the cluster CMD.

## What's new in v5.16 (2026-12-13)

- Cluster CMD: isochrone overlay and **age fit** with the built-in PARSEC isochrones (solar, 1 Myr – 11 Gyr) or your own isochrone table; the age is given with its dependence on the reddening, plus the turn-off mass and spectral class. M 37 from 3 × 30 s per filter, bias and flats applied: 382 Myr (323–456 Myr for E(B−V) ± error).
- *Find cluster* understands Messier and common names (M 37 → NGC 2099, Pleiades → Melotte 22).
- New **[Cluster CMD handbook](docs/CMD_handbook.html)**: astrophysics of CMDs, observation and corrections, and a step-by-step example with M 37.

## What's new in v5.15 (2026-12-13)

- Cluster CMD: frames of one band with the same exposure time are summed - stars are detected on the WCS-aligned stack and the signal of all frames is combined with weights (transparency corrected). NGC 7790, 10 × 60 s in B: 249 stars detected instead of 156; faint stars no longer biased bright.

## What's new in v5.14 (2026-12-12)

- Cluster CMD: built-in zero-age main sequence (ZAMS) from the PARSEC isochrones for young clusters; choice *mean dwarfs / ZAMS / file*. Pleiades, A0–F9 with E(B−V) 0.04: 135 pc = Gaia (mean dwarfs: 160 pc).

## What's new in v5.13.1 (2026-12-12)

- Cluster CMD faster: the robust main-sequence fit takes about 1 s instead of up to a minute (M45, 646 stars: 69 s before); fits are reused when cuts are switched back and forth; cached member lists of a larger circle are reused.

## What's new in v5.13 (2026-12-12)

- Cluster CMD: PSF photometry for globular clusters and dense cores (empirical PSF per frame, neighbour subtraction, stars found in the residual image). NGC 7790 against Stetson: V 0.013 / B−V 0.021 mag, distance 0.99 × Gaia. Core of M 3: bias between exposures 0.13 instead of 0.50 mag.
- Robust main-sequence fit: the peak of the distribution instead of the median, so field stars below the sequence no longer pull it (M45 in a 60′ circle: 149 instead of 242 pc). Optional spectral-type range (e.g. A0–F9).
- The table CSV carries absolute magnitude and spectral class of every star after a fit. Corrected note: young clusters come out too far, not too near.

## What's new in v5.12 (2026-12-12)

- Crowded fields: close companions are detected again (photutils 3.0 silently dropped every star within 2.5 FWHM of a brighter one - about 20 % of the stars in NGC 7790); the *blended* flag counts only neighbours that matter. Cluster CMD: close-pair flag and a small aperture with aperture correction (default), which halves the residuals against Stetson in NGC 7790.

## What's new in v5.11 (2026-12-12)

- Cluster CMD: **main-sequence fit** - reddening E(B-V) (fitted or fixed) and distance (pc and light years, bootstrap errors, Gaia parallax check of the members); second diagram with the dashed main sequence, absolute-magnitude scale and spectral classes; CSV of the included stars with absolute magnitude and suggested spectral class.

## What's new in v5.10 (2026-12-12)

- New tab **Cluster CMD**: colour-magnitude (Hertzsprung-Russell) diagrams of star clusters. Frames in two bands (also series with different exposure times) -> all stars in a circle measured, calibrated with the catalogue stars of the field (zero points + colour coefficients of the setup or fitted), cuts (magnitude, colour, error, radius, saturated/blended) and cluster members from Hunt & Reffert 2023 or Cantat-Gaudin 2020 (VizieR with mirrors, cached) or a local file. Saturated measurements are dropped per frame, so short exposures supply the bright stars. Table (CSV) and diagram can be saved.

## What's new in v5.9.3 (2026-12-06)

- Fix: the AAVSO multiband submission file had a comma in the notes (16 instead of 15 columns) and was rejected by AAVSO. All text fields of AAVSO files are now cleaned (commas -> semicolons).

## What's new in v5.9.2 (2026-12-01)

- Upper limits ("fainter than") of a faint band are kept in the two-band transformation and written to the AAVSO submission file (before, they were dropped).

## What's new in v5.9.1 (2026-12-01)

- Multiband Analysis: a band whose target S/N per frame is too low (median below 5, adjustable) gets a warning and is measured at a fixed position (faint-target method); the other bands stay centroided.

## What's new in v5.9 (2026-11-30)

- **Multiband Analysis** (Light Curves): one click runs the light curves of all filters of the checked frames (comparison values and coefficient follow the band), groups them as set in *Combine Frames*, runs the two-band transformations B+V, V+R, V+I, writes one AAVSO submission file with the recommended version of every band (GROUP = night) and shows a summary.
- The transformation coefficient follows the light-curve filter; two-band file names contain the pair (`_2band_VR_`).

## What's new in v5.8.2 (2026-11-30)

- *Get AAVSO Ref Stars* flags comparison stars whose chart value differs from the catalogue by more than 0.10 mag in the light-curve band (orange rows, CHECK note on import and filter switch).

## What's new in v5.8.1 (2026-11-30)

- Light Curves: when the filter changes, the comparison and check stars switch to the values of the new band (chart Rc/Ic, B, V or catalogue values, with the band's colour). Load all frames of a star; the filter decides which are used.

## What's new in v5.8 (2026-11-29)

- **Two-band transformation** (Light Curves): the target's colour per night from two light curves (B+V, V+R, V+I) and both bands transformed with it - for Miras and other very red or colour-changing stars. Transformed CSVs, AAVSO reports (TRANS=YES) and a plot.
- Light-curve file names contain the band (V unchanged), so V and R runs of the same night no longer overwrite each other.
- FITS Viewer: the catalogue value shown is the one of the image's band (e.g. R in an R frame).

## What's new in v5.7.2 (2026-11-29)

- *Get AAVSO Ref Stars* reads the charts' Cousins Rc and Ic. R and I light curves use them, with catalogue values only as a marked fallback, and store V−R / V−I as the colour of each comparison star.

## What's new in v5.7.1 (2026-11-29)

- Gain check: a note in the log when the CCD gain of the active instrument setup differs from the camera driver's `EGAIN` in the frame header (only the error estimates depend on the gain).

## What's new in v5.7 (2026-11-29)

- **Grating spectra** (slitless, e.g. Star Analyser): in a frame whose filter is a grating, a click on a star in the FITS Viewer opens its spectrum. The window shows m=0 in the middle and the first orders m=+1/-1, and a wavelength scale (from Settings, or refitted from the star's own Balmer lines). Balmer, other stellar and telluric lines are marked. The title gives RA/Dec and the catalogue ID. The picture (PNG/PDF/SVG) and the numbers (CSV: signal against pixel and wavelength) can be saved. *Classify* gives the spectral type, Teff and reddening. It compares the spectrum with the locally stored Pickles (1998) library, using an instrument response measured from the field stars in the same frame.

## What's new in v5.6.1 (2026-11-29)

- FITS Viewer live inspection says which magnitudes its zero point uses (catalogue or default) and, when opened from Light Curves, also gives the result with the Light Curves values (e.g. AAVSO chart values).
- Light-curve CSV: header with all comparison and check stars (values used and catalogue U/B/V/R/I) and the column `mag_catalogue` - complete without the FITS files.

## What's new in v5.6 (2026-11-29)

- **Combine frames in any light curve** (no longer only with *Faint Target*): groups of X frames or selected rows are averaged into fewer, more accurate points; a stretch where the star is too faint can be measured at a fixed position and combined (faint-target method) while the rest of the light curve stays normal. Time of a combined point = middle of first start and last end of exposure.
- Fix: HJD fell back to JD when astropy's Earth-rotation table was more than 30 days old and could not be updated (offline).

## What's new in v5.5.4 (2026-11-28)

- Transformation coefficients: a band in which no standard star could be measured (e.g. U in short exposures) is now listed with the reason (stars above the S/N limit, how many of them are standards) instead of being left out.

## What's new in v5.5.3 (2026-11-28)

- *Get AAVSO Ref Stars*: AAVSO chart values are the default (choice remembered); the catalogue option shows which catalogue really answers (e.g. local RefCat2 outside the Stetson/Landolt fields).
- APASS DR10: the AAVSO archive now requires a browser check, so Calibra cannot download automatically - clear message, buttons to open the download page and the APASS folder (downloaded CSV files are used unchanged).

## What's new in v5.5.2 (2026-11-28)

- Fix: *Stetson Standard Fields* as reference catalogue in the analysis pipeline (was taken for a file name: "Reference catalog not found").

## What's new in v5.5.1 (2026-11-28)

- Clearer pipeline messages: frames without plate solution are reported (they cannot be calibrated or combined); the note about U/R/I/L zero points appears once per run.

## What's new in v5.5 (2026-11-28)

- **Transformation coefficients** U B V R I and **L (luminance) to V** from a standard field (Landolt or Stetson standards only), stored per instrument setup and used by Light Curves (L light curves on the V scale) and Differential Photometry.

## What's new in v5.4 (2026-11-28)

- **Stetson standard fields** (e.g. NGC 7790, U B V R I) are read from a `Stetson` folder in the local catalogue folder - every downloaded field is used, only good standard values.
- **Several frames of the same filter and field are combined per star** (weighted mean with outlier rejection, frame offsets measured from the stars) instead of stacking the images; the combined B/V lists feed the colour fit and Differential Photometry.

## What's new in v5.3 (2026-11-28)

- Johnson-Cousins **U, R, I** filters (e.g. the MWT's UBVRI set) are recognised and calibrated in their own band, in the pipeline and in light curves; RGB filters ('Red', 'Blue') and Sloan filters are kept apart. Catalogue magnitudes for U (Landolt) and R, I (Landolt; RefCat2 via its Gaia photometry; APASS) - checked against 883 Landolt standards. Extinction k_U, k_R, k_I.

## What's new in v5.2 (2026-11-28)

- New tab **AAVSO Data**: open light curves downloaded from the AAVSO International Database (own or other observers), choose star, bands, observers and time range, plot them (time or phase) together with your own Calibra light curves, send them to Period Analysis (one data set per observer and band, JD converted to HJD) or save the selection as CSV.

## What's new in v5.1 (2026-11-28)

- Up to **20 comparison stars** in the Light Curves tab (5 shown at first, *+ Add Star*); every row can be switched on/off (*Use*), emptied (*Reset*) or removed (*Remove*, the rows below move up).

## What's new in v5.0.1 (2026-11-18)

- Local catalogues really first: known variables come from the local GCVS list before VizieR (option *Prefer local catalogues*); local catalogue copies Calibra cannot read (e.g. the binary Cartes du Ciel Gaia catalogue) are skipped instead of costing ~30 s per reference-star list; GCVS lists load in ~1 s.
- Landolt standard stars read from the original CDS tables (as downloaded from VizieR/CDS) in the local catalogue folder.
- No more `FITSFixedWarning` messages (`RADECSYS` deprecated, `MJD-OBS` set from `DATE-OBS`) for frames with old-style headers; results unchanged.
- Tests pass on Windows.

## What's new in v5.0 (2026-11-18)

- New repository layout: program modules in `python/`, manuals in `docs/`, example data in `examples/`; GNU GPL v3 licence.
- Settings, caches and results are kept in a user folder (`~/Calibra`) instead of the program folder; settings and results of v4.x can be imported at the first start.
- Version number in one place (`python/version.py`), `pyproject.toml`, `requirements.txt`.
- Photometric methods and results are the same as in v4.46 (offline catalogues first). Full history: [CHANGELOG.md](CHANGELOG.md).

---

## Installation

1. Python 3.10 or newer with tkinter (on Debian/Ubuntu: `sudo apt install python3-tk`).
2. Download Calibra:
   ```bash
   git clone https://github.com/betaorionis4/Calibra_Photometry.git
   ```
   or *Code → Download ZIP* on [the GitHub page](https://github.com/betaorionis4/Calibra_Photometry) and unpack it.
3. Python packages:
   ```bash
   pip install -r requirements.txt
   ```
4. Optional: [ASTAP](https://www.hnsky.org/astap.htm) with a star database for plate solving.

## Quick start

```bash
cd Calibra_Photometry
python calibra.py
```

Calibra can be started from any folder. Settings, caches and results are kept in a **user folder**, by default `~/Calibra` (on Windows `C:\Users\<name>\Calibra`):

```
~/Calibra/
├── config/     settings (calibra_session.json), instrument and target setups, local-catalogue settings, own lists
├── cache/      catalogue queries, AAVSO sequences, measurement caches (can be deleted)
├── output/     all results: light curves, AAVSO reports, period analyses, logs, plots
└── catalogs/   APASS DR10 downloads (when no local catalogue folder is set)
```

Another location can be chosen in *Settings → Operator & Session → Change User Folder…* or with the environment variable `CALIBRA_HOME`. Coming from v4.x: at the first start Calibra offers to copy settings and results from the old folder (also later via *Import from older Calibra…* or `python tools/migrate_user_data.py <old folder>`). See section 2.6 of the user manual.

## Example data

- [`examples/example_HADS_simulated.csv`](examples/example_HADS_simulated.csv): simulated light curve of a high-amplitude δ Scuti star, used in the period-analysis guide.
- [`examples/reference_stars.csv`](examples/reference_stars.csv): example of an own reference-star list (AAVSO sequence of the AE UMa field); copied to `config/` of the user folder at the first start.
- [`examples/HU_Aqr_MWT_2026-11-01/`](examples/HU_Aqr_MWT_2026-11-01/): three raw 30 s luminance frames of the polar HU Aqr, taken with the 0.42 m Margareta Westlund Telescope (SAAF) — see the README in that folder.

## Documentation

- **[User manual](docs/user_manual.md)** — principles (aperture photometry, PSF, noise model, colour transformation), every tab of the program, file formats.
- **[Period analysis guide](docs/period_analysis_guide.md)** — measuring periods in practice, with a worked example.
- **[References](docs/references.md)** — the papers, catalogues and formulas used in the code.
- **[Cluster CMD handbook](docs/CMD_handbook.html)** — colour-magnitude diagrams: astrophysics, observation, extinction corrections, and a step-by-step example with M 37 (reddening, distance, turn-off age).
- **[CHANGELOG.md](CHANGELOG.md)** — all versions.

## Repository layout

```
Calibra_Photometry/
├── calibra.py                 start the program
├── gui.py                     graphical interface
├── calibra_logo.png
├── python/                    program modules (photometry, calibration, catalogues, user folder,
│                              light curves, period analysis, planner, NINA export, …)
│   └── version.py             version number and date (the only place they are set)
├── tools/
│   ├── catalog_overview.py    which local catalogue files can be deleted or reduced
│   └── migrate_user_data.py   copy settings and results of Calibra 4.x into the user folder
├── tests/test_calibra.py      automated tests (pytest)
├── docs/                      user manual, period analysis guide
├── examples/                  example light curve, FITS frames, reference-star list
├── CHANGELOG.md
├── LICENSE
├── pyproject.toml             project description, dependencies, test settings
└── requirements.txt           dependencies for pip install -r
```

Nothing is written into the program folder while Calibra runs, except `calibra_home.txt` if you choose another user folder.

## Tests

```bash
pip install pytest
python -m pytest
```

## Questions and bug reports

Please use the [issue tracker](https://github.com/betaorionis4/Calibra_Photometry/issues).

## Licence

Calibra is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY. See [LICENSE](LICENSE).
