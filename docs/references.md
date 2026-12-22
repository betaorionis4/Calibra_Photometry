# References used in Calibra

This page lists the methods, catalogues and formulas that Calibra uses, with the module that uses each one. The code comments and docstrings cite the same papers (v5.25).

## Photometry and noise

| Topic | Reference | Where |
|---|---|---|
| CCD equation (signal-to-noise, error per star) | Merline, W. J. & Howell, S. B. 1995, Exp. Astron. 6, 163; Howell, S. B., *Handbook of CCD Astronomy*, 2nd ed. (2006), sec. 4.4 | `noise.py`, `aperture_phot.py` |
| Magnitude error σ_m = 1.0857 / SNR (1.0857 = 2.5 / ln 10) | Howell 2006, sec. 4.4 | `noise.py`, `calibration.py` |
| Star detection (DAOFIND) | Stetson, P. B. 1987, PASP 99, 191 | `star_detection.py`, `data_mining.py` |
| PSF photometry (effective PSF) | Anderson, J. & King, I. R. 2000, PASP 112, 1360 | `psf_phot.py` |
| Moffat profile | Moffat, A. F. J. 1969, A&A 3, 455 | `neighbours.py` (neighbour subtraction) |
| Windowed centroid (XWIN) | Bertin, E. & Arnouts, S. 1996, A&AS 117, 393 (SExtractor) | `fastphot.py` |
| Ensemble differential photometry | Honeycutt, R. K. 1992, PASP 104, 435 | `data_mining.py`, `time_series.py`, `diff_photometry.py` |
| Variability indices | Sokolovsky, K. V. et al. 2017, MNRAS 464, 274 | `data_mining.py` |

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
| Globular clusters | Harris, W. E. 1996, AJ 112, 1487 (2010 edition) |

## Conversions between photometric systems

| Conversion | Reference | Where |
|---|---|---|
| Pan-STARRS g, r → Johnson B, V | Kostov, A. & Bonev, T. 2017, arXiv:1706.06147 (Bulg. Astron. J. 28, 3, 2018) | `calibration.atlas_to_vb` |
| Gaia G, BP, RP → V, Rc, Ic | Riello, M. et al. 2021, A&A 649, A3 (Table C2); Gaia DR3 documentation sec. 5.5.1 | `calibration.py` |
| Pan-STARRS g, r, i → Rc, Ic | Tonry, J. L. et al. 2012, ApJ 750, 99 (Table 6) | `calibration.py` |
| Sloan r, i → Rc, Ic | Lupton 2005, https://www.sdss3.org/dr8/algorithms/sdssUBVRITransform.php | `calibration.py` |
| Gaia parallax zero point | Lindegren, L. et al. 2021, A&A 649, A4 | `cluster_cmd.py` |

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
- Breger, M. et al. 1993, A&A 271, 482 — S/N ≥ 4 criterion.
- More in [period_analysis_guide.md](period_analysis_guide.md).

## Clusters, spectra, planner

- Pickles, A. J. 1998, PASP 110, 863 — stellar spectral library (`spectral_class.py`).
- Cardelli, J. A., Clayton, G. C. & Mathis, J. S. 1989, ApJ 345, 245 — extinction law (`spectral_class.py`).
- Schlegel, D. J., Finkbeiner, D. P. & Davis, M. 1998, ApJ 500, 525 (table 6) — A_X / E(B−V) (`cluster_cmd.py`).
- Grating equation d sin θ = m λ, small-angle form (`spectra.py`).
- Meeus, J., *Astronomical Algorithms*, 2nd ed. (1998) — Sun, Moon, sidereal time, precession (`planner.py`).
- Bessell, M. S., Castelli, F. & Plez, B. 1998, A&A 333, 231 — zero-magnitude fluxes for the exposure estimates (`nina_export.py`).
- More in the Cluster CMD handbook.

## Software

- ASTAP plate solver (H. de Vries), https://www.hnsky.org/astap.htm — `plate_solve.py`.
- FITS WCS: Greisen, E. W. & Calabretta, M. R. 2002, A&A 395, 1061; Calabretta & Greisen 2002, A&A 395, 1077.
- Astropy Collaboration 2013, 2018, 2022 (A&A 558, A33; AJ 156, 123; ApJ 935, 167); photutils (Bradley et al., Zenodo).
