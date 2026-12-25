# References used in Calibra

This page lists the methods, catalogues and formulas that Calibra uses, with the module that uses each one. The code comments and docstrings cite the same papers (v5.25; checked again in v5.29).

## Photometry and noise

| Topic | Reference | Where |
|---|---|---|
| CCD equation (signal-to-noise, error per star) | Merline, W. J. & Howell, S. B. 1995, Exp. Astron. 6, 163; Howell, S. B., *Handbook of CCD Astronomy*, 2nd ed. (2006), sec. 4.4 | `noise.py`, `aperture_phot.py` |
| Magnitude error σ_m = 1.0857 / SNR (1.0857 = 2.5 / ln 10) | Howell 2006, sec. 4.4 | `noise.py`, `calibration.py` |
| Star detection (DAOFIND), DAOPHOT-like PSF photometry | Stetson, P. B. 1987, PASP 99, 191 | `star_detection.py`, `data_mining.py`, `psf_phot.py` |
| PSF photometry (effective PSF) | Anderson, J. & King, I. R. 2000, PASP 112, 1360 | `psf_phot.py` |
| Moffat profile | Moffat, A. F. J. 1969, A&A 3, 455 | `neighbours.py` (neighbour subtraction) |
| Windowed centroid (XWIN) | Bertin, E. & Arnouts, S. 1996, A&AS 117, 393 (SExtractor) | `fastphot.py` |
| Ensemble differential photometry | Honeycutt, R. K. 1992, PASP 104, 435 | `data_mining.py`, `noise.ensemble_zero_point` (Light Curves), `ensemble_check.py` (run-level comparison-star check, v5.34) |
| Variability indices | Sokolovsky, K. V. et al. 2017, MNRAS 464, 274 | `data_mining.py` |
| Profile-weighted extraction of a spectrum | Horne, K. 1986, PASP 98, 609 | `spectra.py` |
| Master bias, dark and flat; flat normalisation | Howell, S. B., *Handbook of CCD Astronomy*, 2nd ed. (2006), ch. 4; Berry, R. & Burnell, J., *The Handbook of Astronomical Image Processing*, 2nd ed. (2005) | `master_frames.py` |

## Catalogues

| Catalogue | Reference |
|---|---|
| ATLAS-RefCat2 | Tonry, J. L. et al. 2018, ApJ 867, 105 (VizieR J/ApJ/867/105) |
| APASS DR9 / DR10 | Henden, A. A. et al. 2016, VizieR II/336; DR10 from the AAVSO archive |
| Gaia DR3 | Gaia Collaboration, Vallenari, A. et al. 2023, A&A 674, A1 (VizieR I/355) |
| Landolt standards | Landolt, A. U. 1992, AJ 104, 340; 2007, AJ 133, 2502; 2009, AJ 137, 4186; 2013, AJ 146, 131 |
| Stetson standard fields | Stetson, P. B. 2000, PASP 112, 925 (data: CADC/CANFAR, STETSON/Standards) |
| AAVSO VSX | Watson, C. L., Henden, A. A. & Price, A. 2006, SASS 25, 47 (VizieR B/vsx) |
| GCVS | Samus, N. N. et al. 2017, Astron. Rep. 61, 80 (VizieR B/gcvs) |
| Globular clusters | Harris, W. E. 1996, AJ 112, 1487 (2010 edition: arXiv:1012.3224) |
| Open clusters, members | Cantat-Gaudin, T. et al. 2020, A&A 640, A1; Hunt, E. L. & Reffert, S. 2023, A&A 673, A114 |

## Conversions between photometric systems

| Conversion | Reference | Where |
|---|---|---|
| Pan-STARRS g, r → Johnson B, V | Kostov, A. & Bonev, T. 2017, arXiv:1706.06147 (Bulg. Astron. J. 28, 3, 2018) | `calibration.atlas_to_vb` |
| Gaia G, BP, RP → V, Rc, Ic | Riello, M. et al. 2021, A&A 649, A3 (Table C2); Gaia DR3 documentation sec. 5.5.1 | `calibration.py` |
| Pan-STARRS g, r, i → Rc, Ic | Tonry, J. L. et al. 2012, ApJ 750, 99 (Table 6) | `calibration.py` |
| Sloan r, i → Rc, Ic | Lupton 2005, https://www.sdss3.org/dr8/algorithms/sdssUBVRITransform.php | `calibration.py` |
| Gaia parallax zero point | Lindegren, L. et al. 2018, A&A 616, A2 (DR2); 2021, A&A 649, A4 (DR3) | `cluster_tab.py`, `cluster_cmd.py` |

## Transformation and extinction

- AAVSO, *CCD Photometry Guide* (transformation chapter) and the AAVSO Transform Generator — `color_calibration.py`, `transforms.py`, `two_band_window.py`.
- Henden, A. A. & Kaitchuck, R. H. 1982, *Astronomical Photometry* — `transforms.py`, `time_series.py`.
- Hardie, R. H. 1962, in *Astronomical Techniques* (ed. W. A. Hiltner), ch. 8 (extinction) — `transforms.py`.

## Statistics

- Median absolute deviation, robust σ = 1.4826 MAD: Rousseeuw, P. J. & Croux, C. 1993, JASA 88, 1273 — many modules.
- Standard error of the median 1.2533 σ/√N — `calibration.py`.
- Weighted fits, χ² and the Birge ratio (√χ²_red error inflation): Bevington, P. R. & Robinson, D. K., *Data Reduction and Error Analysis* (3rd ed., 2003); Press, W. H. et al., *Numerical Recipes* (3rd ed., 2007), sec. 15.2 — `color_calibration.py`, `multiframe.py`.

## Times and reports

- AAVSO Extended File Format: https://www.aavso.org/aavso-extended-file-format — `time_series.save_aavso_report`.
- HJD from astropy `Time.light_travel_time`; BJD_TDB: Eastman, J., Siverd, R. & Gaudi, B. S. 2010, PASP 122, 935 — `time_series.get_hjd`.

## Period analysis

- Lomb, N. R. 1976, Ap&SS 39, 447; Scargle, J. D. 1982, ApJ 263, 835; VanderPlas, J. T. 2018, ApJS 236, 16 — Lomb-Scargle.
- Stellingwerf, R. F. 1978, ApJ 224, 953 — PDM.
- Kovács, G., Zucker, S. & Mazeh, T. 2002, A&A 391, 369 — BLS.
- Deeming, T. J. 1975, Ap&SS 36, 137 — spectral window.
- Montgomery, M. H. & O'Donoghue, D. 1999, DSSN 13, 28 — frequency, amplitude and phase errors.
- Press, W. H. & Rybicki, G. B. 1989, ApJ 338, 277 — fast Lomb-Scargle (extirpolation).
- Baluev, R. V. 2008, MNRAS 385, 1279 — false-alarm probability of the periodogram peak.
- Breger, M. et al. 1993, A&A 271, 482 — S/N ≥ 4 criterion.
- Hintz, E. G., Hintz, M. L. & Joner, M. D. 1997, PASP 109, 1073 — AE UMa Fourier solution (Table 2) and ephemeris (eq. 4); example model `examples/literature_models/AE_UMa_Hintz1997_Table2.csv` (`literature_model`, v5.31). The phase convention is not printed; it was inferred from the 2026 data (period_analysis_guide.md, section 7.5).
- Niu, J.-S. et al. 2017, MNRAS 467, 3122 — AE UMa frequencies 2009–2012 (Table 4) and ephemerides (eqs. 3, 4); example models `AE_UMa_Niu2017_Table4_<year>.csv` (v5.31).
- Kwee, K. K. & van Woerden, H. 1956, BAN 12, 327 — times of minimum of eclipsing binaries; Deeg, H. J. 2021, Galaxies 9, 1 — KvW errors too small, hence the additional bootstrap error — `period_analysis.kwee_van_woerden`, `times_of_minimum` (v5.33).
- Hardie, R. H. 1962, in *Astronomical Techniques* (ed. W. A. Hiltner), ch. 8, p. 178 — airmass polynomial — `time_series.computed_airmass` (v5.32).
- More in [period_analysis_guide.md](period_analysis_guide.md).

## Clusters, spectra, planner

- Pickles, A. J. 1998, PASP 110, 863 — stellar spectral library (`spectral_class.py`).
- Cardelli, J. A., Clayton, G. C. & Mathis, J. S. 1989, ApJ 345, 245 — extinction law (`spectral_class.py`).
- Schlegel, D. J., Finkbeiner, D. P. & Davis, M. 1998, ApJ 500, 525 (table 6) — A_X / E(B−V) (`cluster_cmd.py`).
- Pecaut, M. J. & Mamajek, E. E. 2013, ApJS 208, 9 — dwarf colour sequence, spectral types (`cluster_cmd.py`, `spectral_class.py`).
- Bressan, A. et al. 2012, MNRAS 427, 127 — PARSEC isochrones (`cluster_cmd.py`, `globular_fit.py`).
- Chen, Y. et al. 2019, A&A 632, A105 — YBC bolometric corrections of the PARSEC tables (`cluster_cmd.py`).
- Buonanno, R., Corsi, C. E., Pulone, L., Fusi Pecci, F. & Bellazzini, M. 1998, A&A 333, 505 — relative globular-cluster ages with the vertical method ΔV(TO−HB) and a variant of it (`globular_fit.py`).
- Sarajedini, A. 1994, AJ 107, 618 — simultaneous reddening and metallicity from the red-giant branch (SRM method, V, V−I; `globular_fit.py` uses the idea in B−V with isochrones).
- Salaris, M., Chieffi, A. & Straniero, O. 1993, ApJ 414, 580 — [M/H] from [Fe/H] and α enhancement (`globular_fit.py`).
- Grating equation d sin θ = m λ, small-angle form (`spectra.py`).
- Meeus, J., *Astronomical Algorithms*, 2nd ed. (1998); *The Astronomical Almanac* (U.S. Naval Observatory / HM Nautical Almanac Office), section C (low-precision Sun) — Sun, Moon, sidereal time, precession (`planner.py`).
- Bessell, M. S., Castelli, F. & Plez, B. 1998, A&A 333, 231 — zero-magnitude fluxes for the exposure estimates (`nina_export.py`).
- More in the Cluster CMD handbook.

## Values without a published source

These are Calibra's own choices or fits; they are marked as such in the code.

- The B polynomial of `calibration.gaia_to_vb` (no source recorded; the V polynomial is Riello et al. 2021, Table C2). Check it against standard stars before relying on Gaia-derived B.
- The factor 1.06 = √(9/8) in the spectrum noise estimate (residuals from a 9-point running mean; derived in the comment).
- `period_analysis.times_of_maximum` (Calibra's own procedure: the fitted light-curve template or a local fit per cycle, see its docstring).
- The faint-target upper limit: measured flux + 3σ at the fixed position.

## Software

- ASTAP plate solver (H. de Vries), https://www.hnsky.org/astap.htm — `plate_solve.py`.
- FITS WCS: Greisen, E. W. & Calabretta, M. R. 2002, A&A 395, 1061; Calabretta & Greisen 2002, A&A 395, 1077.
- Astropy Collaboration 2013, 2018, 2022 (A&A 558, A33; AJ 156, 123; ApJ 935, 167); photutils (Bradley et al., Zenodo).
