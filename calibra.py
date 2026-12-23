# Calibra - photometry of variable stars from FITS images
# Copyright (C) 2026 Stephan Pomp
# This program is free software: you can redistribute it and/or modify it under the terms of the
# GNU General Public License as published by the Free Software Foundation, either version 3 of the
# License, or (at your option) any later version. See the file LICENSE.

import glob
import os
import numpy as np
from astropy.io import fits
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.logger import log

# Suppress noisy astropy INFO messages (like WCS SIP distortion warnings)
log.setLevel('WARNING')

from python.star_detection import detect_stars
from python.psf_fitting import refine_coordinates_psf
from python.aperture_phot import perform_aperture_photometry
from python.calibration import match_and_calibrate, last_ref_stars
from python.shift_analysis import generate_shift_report
from python.filters import classify_band
from python import paths
from python.time_series import _header_airmass
import csv
import sys

from gui import run_config_gui

def process_file(fits_filename, config):
    """Photometry of one FITS frame - the four pipeline steps printed in the log:
    1. star detection (DAOStarFinder, Stetson 1987, PASP 99, 191),
    2. centroid / FWHM refinement with a 2-D Gaussian fit,
    3. aperture photometry with a local sky annulus (CCD equation: Merline & Howell 1995,
       Exp. Astron. 6, 163; Howell, Handbook of CCD Astronomy, sec. 4.4),
    4. zero point from the reference catalogue (median of the star-by-star ZP).
    The frame is calibrated on the fly first (master bias / dark / flat, python/master_frames.py).
    Writes a results CSV per frame. Returns (output_csv, filter, zero_point, shift_stats,
    detection_limit, fits_path) or None if the frame could not be processed."""
    # Determine Log Filename
    os.makedirs(paths.LOGS_DIR, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(fits_filename))[0]
    
    # We'll refine the log name after reading the header for the filter
    # For now, a temporary log name or just wait
    
    print("\n=================================================================")
    print(f"PROCESSING FILE: {fits_filename}")
    print("=================================================================")

    # Load Image Data
    try:
        print(f"Reading {fits_filename}...")
        with fits.open(fits_filename) as hdul:
            # v5.29: the first HDU with image data (compressed frames keep it in an extension) and the
            # first plane of a cube; before, only hdul[0].data was read
            hdu_ = next((h for h in hdul if getattr(h, 'data', None) is not None
                         and getattr(h.data, 'ndim', 0) >= 2), hdul[0])
            image_data = hdu_.data
            header = hdu_.header
            if image_data is not None and image_data.ndim == 3:
                image_data = image_data[0]

        # Check CCD Settings
        exptime = header.get('EXPTIME', 1.0)
        hdr_gain = header.get('GAIN', 'Unknown')
        # v5.7.1 setup gain vs camera EGAIN: checked in perform_aperture_photometry (effective_gain)
        hdr_offset = header.get('OFFSET', header.get('BLKLEVEL', 'Unknown'))
        
        # Extract RA/Dec for online catalog query
        ra_val = header.get('RA')
        dec_val = header.get('DEC')
        
        # Fallback to OBJCTRA/DEC if RA/DEC not found
        if ra_val is None: ra_val = header.get('OBJCTRA')
        if dec_val is None: dec_val = header.get('OBJCTDEC')
        
        # Convert to float if they are strings (e.g. HH MM SS)
        center_ra = None
        center_dec = None
        if ra_val is not None and dec_val is not None:
            try:
                if isinstance(ra_val, str) and (':' in ra_val or ' ' in ra_val):
                    c = SkyCoord(ra=ra_val, dec=dec_val, unit=(u.hourangle, u.deg))
                    center_ra = c.ra.deg
                    center_dec = c.dec.deg
                else:
                    center_ra = float(ra_val)
                    center_dec = float(dec_val)
            except Exception as e:
                print(f"Warning: Could not parse RA/Dec from header: {e}")

        print(f"FITS Header Check -> EXPTIME: {exptime}s | GAIN: {hdr_gain} | OFFSET: {hdr_offset}")
        if center_ra is not None:
            print(f"Center Coordinates: RA={center_ra:.4f}, Dec={center_dec:.4f}")

        # Update Log file with Filter and Catalog info
        cat_name = os.path.basename(config['reference_catalog']).split('.')[0]
        filt = header.get('FILTER', 'NoFilt').replace('/', '_')
        log_name = f"log_{base_name}_{filt}_{cat_name}.txt"
        log_path = os.path.join(paths.LOGS_DIR, log_name)
        
        if hasattr(sys.stdout, 'set_log_file'):
            sys.stdout.set_log_file(log_path)
            print(f"Session log initiated: {log_path}")

        # v4.27: calibration on the fly with automatically selected master frames (v5.25: the old
        # manual bias/flat branch 'calibration_settings.enable' was never switched on and is removed)
        from python.master_frames import apply_on_the_fly
        image_data, _cal_done = apply_on_the_fly(image_data, header, fits_filename)
        if _cal_done:
            print("Frame calibrated on the fly (bias/flat masters from Pre-processing).")

    except FileNotFoundError:
        print(f"Error: {fits_filename} not found.")
        return

    # Ensure output directories exist
    os.makedirs(paths.OUTPUT_DIR, exist_ok=True)
    os.makedirs(paths.PLOTS_DIR, exist_ok=True)

    # Define a unique output CSV per fits file
    base_name = os.path.splitext(os.path.basename(fits_filename))[0]
    output_csv = os.path.join(paths.OUTPUT_DIR, f'targets_auto_{base_name}.csv')

    # 1. Star Detection
    results = detect_stars(
        image_data, header, config['detect_sigma'],
        sharplo=config['dao_sharplo'], sharphi=config['dao_sharphi'], roundlo=config['dao_roundlo'], roundhi=config['dao_roundhi'],
        filter_mode=config['filter_mode'], xy_bounds=config['xy_bounds'], radec_bounds=config['radec_bounds'],
        fwhm=config.get('detect_fwhm', 3.5)
    )
    if not results:
        return

    # 2. PSF Fitting
    median_fwhm = refine_coordinates_psf(
        image_data, results, config['box_size'], config['aperture_radius'], 
        config['saturation_limit'], config['max_plots_to_show_per_file'],
        plot_output_dir=paths.PLOTS_DIR,
        base_filename=base_name,
        print_psf_fitting=config['print_psf_fitting']
    )

    # v4.16: hint if the detection kernel does not match the measured seeing
    try:
        dfw = float(config.get('detect_fwhm', 3.5))
        if median_fwhm and np.isfinite(median_fwhm) and abs(median_fwhm - dfw) > 0.3 * dfw:
            print(f"Note: measured median FWHM {median_fwhm:.2f} px differs from the detection FWHM {dfw:.2f} px "
                  f"(Settings > Detection). Matching them improves star detection.")
    except Exception:
        pass

    # 3. Aperture Photometry
    # Determine radii: Fixed or Flexible
    if config.get('use_flexible_aperture') and median_fwhm:
        ap_radius = median_fwhm * config.get('aperture_fwhm_factor', 2.0)
        ann_inner = ap_radius + config.get('annulus_inner_gap', 2.0)
        ann_outer = ann_inner + config.get('annulus_width', 5.0)
        print(f"Flexible Aperture Applied -> Radius: {ap_radius:.2f} | Annulus: {ann_inner:.2f}-{ann_outer:.2f}")
    else:
        ap_radius = config['aperture_radius']
        ann_inner = config['annulus_inner']
        ann_outer = config['annulus_outer']
        print(f"Fixed Aperture Applied -> Radius: {ap_radius:.2f} | Annulus: {ann_inner:.2f}-{ann_outer:.2f}")

    perform_aperture_photometry(
        image_data, results, ap_radius, ann_inner, ann_outer,
        print_table=config['print_star_detection_table'],
        gain=config['ccd_gain'],
        header=header, stack_mode=config.get('stack_mode', 'average'),
        sky_noise_factor=config.get('sky_noise_factor', 1.0)
    )

    # v4.16: empirical check of the noise model on empty sky (diagnostic only)
    try:
        from python.noise import blank_sky_noise_factor
        star_xy = [(rs.get('refined_x', rs['x']) - 1, rs.get('refined_y', rs['y']) - 1) for rs in results]
        bsf = blank_sky_noise_factor(image_data, star_xy, ap_radius, ann_inner, ann_outer)
        if bsf:
            fac, meas, pred, nn = bsf
            print(f"Blank-sky noise check ({nn} empty apertures): measured {meas:.1f} ADU vs predicted {pred:.1f} ADU "
                  f"-> factor {fac:.2f}. (Settings: 'Sky noise factor' = {config.get('sky_noise_factor', 1.0):.2f}; "
                  f"a factor > ~1.2 means correlated noise, e.g. from registering/stacking.)")
    except Exception as e:
        print(f"(Blank-sky noise check skipped: {e})")

    # Filter out questionable detections (e.g. net_flux <= 0 or snr < 3.0)
    original_count = len(results)
    results = [rs for rs in results if rs.get('net_flux', 0) > 0 and rs.get('snr', 0) >= 3.0]
    filtered_count = len(results)
    print(f"Filtered out {original_count - filtered_count} questionable/faint detections (SNR < 3 or negative flux). Remaining: {filtered_count}")

    # 4. Zero Point Calibration
    # v5.5.1: without a WCS the stars have no sky positions - no catalogue match, no combining
    if results and not any(str(rs.get('ra_deg', '')).strip() for rs in results):
        print(f"WARNING: {os.path.basename(fits_filename)} has no plate solution (WCS): no sky positions, so it "
              f"cannot be calibrated against the catalogue or combined with other frames. Plate-solve it first "
              f"(Pre-processing > Plate Solving; the solved copy gets the suffix '_wcs') and load that file.")
    filter_name = header.get('FILTER', 'V')
    # v5.3: U, B, V, R, I calibrated in their own band; L and unknown filters against V (as before)
    band = classify_band(filter_name, config.get('filter_v_keyword', 'Vmag'), config.get('filter_b_keyword', 'Bmag'),
                         config.get('filter_l_keyword', 'L'), config.get('filter_u_keyword', 'U'),
                         config.get('filter_r_keyword', 'R'), config.get('filter_i_keyword', 'I'))
    if band == 'L':
        print(f"Filter '{filter_name}' = luminance: calibrated against catalogue V magnitudes (V scale, not transformed).")
        band = 'V'
    elif band is None:
        print(f"Warning: filter '{filter_name}' is not recognised as U, B, V, R, I or L (Settings > Filter mapping). "
              f"Calibrating against catalogue V magnitudes.")
        band = 'V'
    if band == 'B':
        def_zp = config.get('default_zp_b', 24.0)
    else:   # U/R/I: no default of their own - only used when no catalogue star can be matched
        def_zp = config.get(f'default_zp_{band.lower()}', config.get('default_zp_v', 24.0))

    output_report = os.path.join(paths.OUTPUT_DIR, f'calibration_report_{base_name}.md')

    # v4.16: catalogue search radius; 0 (or negative) = automatic from the WCS footprint
    catalog_radius = float(config.get('catalog_search_radius', 15.0) or 0)
    field_radius = None
    try:
        from astropy.wcs import WCS as _WCS
        from astropy.wcs.utils import proj_plane_pixel_scales
        _w = _WCS(header)
        if _w.has_celestial:
            scale_arcmin = float(np.mean(proj_plane_pixel_scales(_w.celestial))) * 60.0
            ny_, nx_ = image_data.shape
            field_radius = 0.5 * np.hypot(nx_, ny_) * scale_arcmin
    except Exception:
        field_radius = None
    if catalog_radius <= 0:
        catalog_radius = round(field_radius + 1.0, 1) if field_radius else 15.0
        print(f"Catalogue search radius: automatic -> {catalog_radius:.1f}' (half-diagonal of the image)")
    elif field_radius and catalog_radius < 0.9 * field_radius:
        print(f"Note: catalogue search radius {catalog_radius:.1f}' covers only part of the image "
              f"(half-diagonal {field_radius:.1f}'). Set it to 0 in Settings for automatic sizing.")
    res_zp = match_and_calibrate(results, config['reference_catalog'], filter_name, config['match_tolerance_arcsec'],
                        default_zp=def_zp, run_new_calibration=config['run_new_calibration'],
                        output_report=output_report, center_ra=center_ra, center_dec=center_dec,
                        snr_threshold=config['calib_snr_threshold'],
                        print_to_console=config['print_detailed_calibration'],
                        header=header, radius_arcmin=catalog_radius,
                        band=band, peak_limit=config.get('calib_peak_limit', None),
                        exclude_blended=config.get('calib_exclude_blended', True))
    
    calc_zp = res_zp[0] if res_zp else def_zp


    # Calculate Detection Limits
    det_limit = None
    if len(results) > 0:
        snr_vals = [rs.get('snr', 0) for rs in results]
        # Find the star with the lowest SNR that is still >= 3.0
        min_snr_idx = np.argmin(snr_vals)
        faintest_star = results[min_snr_idx]
        det_limit = {
            'snr': faintest_star.get('snr', 0),
            'mag_inst': faintest_star.get('mag_inst'),
            'mag_calibrated': faintest_star.get('mag_calibrated')
        }
        print(f"\n--- Detection Limit (Faintest Star @ SNR={faintest_star.get('snr', 0):.1f}) ---")
        if 'mag_inst' in faintest_star and not np.isnan(faintest_star['mag_inst']):
            print(f"Instrumental Magnitude Limit: {faintest_star['mag_inst']:.2f}")
        if 'mag_calibrated' in faintest_star and not np.isnan(faintest_star['mag_calibrated']):
            print(f"Calibrated Magnitude Limit: {faintest_star['mag_calibrated']:.2f}")
        print("------------------------------------------------------------------\n")

    # 5. Export Results
    print(f"Saving results to {output_csv}...")
    with open(output_csv, mode='w', newline='') as f:
        fieldnames = [
            'id', 'raw_x', 'raw_y', 'refined_x', 'refined_y', 
            'ra_deg', 'dec_deg', 'ra_hms', 'dec_dms',
            'peak_adu', 'dao_flux', 'net_flux', 'flux_err', 'snr',
            'mag_inst', 'mag_inst_err', 'mag_calibrated', 'mag_calibrated_err', 'airmass', 'is_variable',
            'peak_raw', 'saturated', 'blended', 'n_sky', 'bkg_median', 'bkg_std'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        # v5.29: a string AIRMASS ('1.234') crashed the ':.4f' format; a missing one was written as 1.0000.
        # Now empty if missing (readers use 1.0 for an empty airmass in the extinction term, as before)
        _am_ = _header_airmass(header)
        _airmass_txt = f"{_am_:.4f}" if np.isfinite(_am_) else ""
        for rs in results:
            writer.writerow({
                'id': rs.get('id', ''),
                'raw_x': f"{rs.get('x', 0):.2f}",
                'raw_y': f"{rs.get('y', 0):.2f}",
                'refined_x': f"{rs.get('refined_x', 0):.2f}" if 'refined_x' in rs else "",
                'refined_y': f"{rs.get('refined_y', 0):.2f}" if 'refined_y' in rs else "",
                'ra_deg': rs.get('ra_deg', ''),
                'dec_deg': rs.get('dec_deg', ''),
                'ra_hms': rs.get('ra_hms', ''),
                'dec_dms': rs.get('dec_dms', ''),
                'peak_adu': f"{rs.get('peak_adu', 0):.1f}",
                'dao_flux': f"{rs['dao_flux']:.3f}",
                'net_flux': f"{rs.get('net_flux', 0):.3f}",
                'flux_err': f"{rs.get('flux_err', 0):.3f}",
                'snr': f"{rs.get('snr', 0):.2f}",
                'mag_inst': f"{rs.get('mag_inst', 0):.3f}" if 'mag_inst' in rs and not np.isnan(rs['mag_inst']) else "",
                'mag_inst_err': f"{rs.get('mag_inst_err', 0):.3f}" if 'mag_inst_err' in rs and not np.isnan(rs['mag_inst_err']) else "",
                'mag_calibrated': f"{rs.get('mag_calibrated', 0):.3f}" if 'mag_calibrated' in rs and not np.isnan(rs['mag_calibrated']) else "",
                'mag_calibrated_err': f"{rs.get('mag_calibrated_err', 0):.3f}" if 'mag_calibrated_err' in rs and not np.isnan(rs['mag_calibrated_err']) else "",
                'airmass': _airmass_txt,         # v5.29: string AIRMASS parsed, missing -> 'na' (was 1.0000)
                'is_variable': 'Yes' if rs.get('is_variable', False) else 'No',
                'peak_raw': f"{rs['peak_raw']:.1f}" if np.isfinite(rs.get('peak_raw', np.nan)) else "",
                'saturated': 'Yes' if rs.get('saturated', False) else 'No',
                'blended': 'Yes' if rs.get('blended', False) else 'No',
                'n_sky': rs.get('n_sky', ''),
                'bkg_median': f"{rs['bkg_median']:.2f}" if np.isfinite(rs.get('bkg_median', np.nan)) else "",
                'bkg_std': f"{rs['bkg_std']:.3f}" if np.isfinite(rs.get('bkg_std', np.nan)) else ""
            })

    # 6. Shift Analysis
    shift_stats = None
    if config['run_shift_analysis']:
        output_md = os.path.join(paths.OUTPUT_DIR, f'shift_analysis_{base_name}.md')
        print(f"Generating shift analysis report at {output_md}...")
        shift_stats = generate_shift_report(results, config['reference_catalog'], header, config['match_tolerance_arcsec'], output_md,
                                            center_ra=center_ra, center_dec=center_dec,
                                            radius_arcmin=catalog_radius,
                                            ref_stars=last_ref_stars(config['reference_catalog'], center_ra,
                                                                     center_dec, catalog_radius))
        
        if shift_stats:
            print("\n--- Positional Shift Summary (Detected - Reference) ---")
            print(f"Matched Stars: {shift_stats['count']}")
            print(f"Median Shift (Pixels): dX={shift_stats['med_dx']:+.2f} | dY={shift_stats['med_dy']:+.2f}")
            print(f"Median Shift (Arcsec): dRA={shift_stats['med_dra']:+.2f} | dDec={shift_stats['med_ddec']:+.2f}")
            print("-------------------------------------------------------\n")

    print("Done!\n")
    if hasattr(sys.stdout, 'set_log_file'):
        sys.stdout.set_log_file(None)
    return output_csv, filt, calc_zp, shift_stats, det_limit, fits_filename   # v5.3: FITS path for combining

def run_pipeline(cfg):
    """Run process_file() for every frame of cfg['input_pattern'] (a list of paths or a glob
    pattern) with the settings dictionary built by the GUI (gui.py, 'Run Pipeline'). Returns the
    list of per-frame results of process_file (failed frames left out)."""
    input_pattern = cfg['input_pattern']

    if isinstance(input_pattern, list):
        files_to_process = input_pattern
    elif os.path.isfile(input_pattern):
        files_to_process = [input_pattern]
    else:
        files_to_process = glob.glob(input_pattern)

    processed_results = []
    if not files_to_process:
        print(f"No files found matching pattern: {input_pattern}")
    else:
        print(f"Found {len(files_to_process)} file(s) to process.")
        n_failed = 0
        for f in files_to_process:
            # v4.15: one bad file no longer aborts the whole batch
            try:
                res = process_file(f, cfg)
            except Exception as e:
                import traceback
                n_failed += 1
                print(f"\nERROR while processing {f}: {e}")
                traceback.print_exc()
                print("Continuing with the next file...")
                res = None
            finally:
                if hasattr(sys.stdout, 'set_log_file'):
                    sys.stdout.set_log_file(None)
            if res:
                processed_results.append(res)
        if n_failed:
            print(f"\n{n_failed} of {len(files_to_process)} file(s) failed - see the messages above.")
        if cfg.get('combine_frames', False) and len(processed_results) > 1:
            try:
                processed_results += combine_processed(processed_results, cfg)
            except Exception as e:
                import traceback
                print(f"\nERROR while combining frames: {e}")
                traceback.print_exc()
    return processed_results


def _band_for_calibration(filter_name, cfg):
    band = classify_band(filter_name, cfg.get('filter_v_keyword', 'Vmag'), cfg.get('filter_b_keyword', 'Bmag'),
                         cfg.get('filter_l_keyword', 'L'), cfg.get('filter_u_keyword', 'U'),
                         cfg.get('filter_r_keyword', 'R'), cfg.get('filter_i_keyword', 'I'))
    return band


def combine_processed(processed_results, cfg):
    """v5.3 (step B): combine the results of frames with the same filter and pointing
    (python/multiframe.py) - weighted mean per star instead of stacking. Returns pipeline-style
    result tuples (csv, filter, zp, None, None, None, n_frames) of the combined lists (groups of >= 2 frames)."""
    from python import multiframe as mfr
    from python.calibration import match_and_calibrate
    frames = []
    for res in processed_results:
        csv_path, filt = res[0], res[1]
        src = res[5] if len(res) > 5 else None          # FITS path (added by process_file since v5.3)
        try:
            hdr = fits.getheader(src) if src else {}
        except Exception:
            hdr = {}
        ra_c, dec_c = mfr.frame_centre(csv_path)
        if not np.isfinite(ra_c):
            print(f"Not combined: {os.path.basename(src or csv_path)} has no sky positions (no plate solution / WCS).")
            continue
        frames.append({'csv': csv_path, 'fits': src, 'band_filter': filt, 'ra': ra_c, 'dec': dec_c,
                       'object': str(hdr.get('OBJECT', '') or '').strip(), 'header': hdr,
                       'name': os.path.splitext(os.path.basename(src or csv_path))[0],
                       'airmass': _header_airmass(hdr) if hdr else np.nan,     # v5.29: string AIRMASS
                       'exptime': float(hdr.get('EXPTIME', hdr.get('EXPOSURE', np.nan)) or np.nan) if hdr else np.nan})
    groups = mfr.group_frames(frames, lambda f: _band_for_calibration(f, cfg))
    out = []
    for g in groups:
        if len(g['frames']) < 2:
            continue
        fr = g['frames']
        print("\n=================================================================")
        print(f"COMBINING {len(fr)} FRAMES: {g['object'] or 'field'}  band {g['band']}  "
              f"(RA {g['ra']:.4f}, Dec {g['dec']:+.4f})")
        print("=================================================================")
        res = mfr.combine(fr, tol_arcsec=min(float(cfg.get('match_tolerance_arcsec', 2.0)), 3.0),
                          peak_limit=cfg.get('calib_peak_limit', None))
        ref = fr[res['ref']]
        for k, f_ in enumerate(fr):
            mark = "  <- reference" if k == res['ref'] else ""
            print(f"  {f_['name'][:60]:60s} exp {f_['exptime']:6.1f} s  X {f_['airmass']:.3f}  good stars "
                  f"{res['n_good'][k]:4d}  offset {res['offsets'][k]:+.4f} ± {res['offset_err'][k]:.4f} "
                  f"({res['n_offset'][k]} stars){mark}")
        stars = res['stars']
        nf = np.array([s['n_frames'] for s in stars])
        print(f"  {len(stars)} stars combined: " + ", ".join(f"{int((nf == k).sum())} from {k} frame(s)"
                                                         for k in sorted(set(nf.tolist()), reverse=True)[:6]))
        # calibrate the combined list like a frame (reference frame's header: airmass, WCS, filter)
        hdr = ref['header']
        filter_name = hdr.get('FILTER', ref['band_filter']) if hdr else ref['band_filter']
        band = _band_for_calibration(filter_name, cfg)
        band = band if band in ('U', 'B', 'V', 'R', 'I') else 'V'
        def_zp = cfg.get('default_zp_b', 24.0) if band == 'B' else cfg.get(f'default_zp_{band.lower()}',
                                                                              cfg.get('default_zp_v', 24.0))
        radius = float(cfg.get('catalog_search_radius', 15.0) or 0)
        if radius <= 0:
            try:
                from astropy.wcs import WCS as _WCS
                from astropy.wcs.utils import proj_plane_pixel_scales
                w_ = _WCS(hdr)
                scale = float(np.mean(proj_plane_pixel_scales(w_.celestial))) * 60.0
                radius = round(0.5 * np.hypot(hdr['NAXIS1'], hdr['NAXIS2']) * scale + 1.0, 1)
            except Exception:
                radius = 15.0
        # match_and_calibrate recomputes mag_inst from net_flux: give the equivalent flux of the
        # combined magnitude (on the reference frame's scale)
        results = [{'id': k + 1, 'ra_deg': s['ra_deg'], 'dec_deg': s['dec_deg'], 'mag_inst': s['mag_inst'],
                    'net_flux': 10 ** (-0.4 * s['mag_inst']), 'mag_inst_err': s['mag_inst_err'], 'snr': s['snr']}
                   for k, s in enumerate(stars)]
        label = "".join(ch if ch.isalnum() or ch in '-_' else '_' for ch in (g['object'] or 'field'))
        date = str(hdr.get('DATE-OBS', '') or '')[:10] if hdr else ''
        base = f"combined_{label}_{g['band']}_{len(fr)}frames" + (f"_{date}" if date else '')
        zp = None
        if cfg.get('run_new_calibration', True):
            zp_res = match_and_calibrate(results, cfg['reference_catalog'], filter_name,
                                         cfg.get('match_tolerance_arcsec', 2.0), default_zp=def_zp,
                                         run_new_calibration=True,
                                         output_report=os.path.join(paths.OUTPUT_DIR, f"calibration_report_{base}.md"),
                                         center_ra=g['ra'], center_dec=g['dec'],
                                         snr_threshold=cfg.get('calib_snr_threshold', 10.0),
                                         print_to_console=cfg.get('print_detailed_calibration', False), header=hdr,
                                         radius_arcmin=radius, band=band, peak_limit=None,
                                         exclude_blended=False)
            zp = zp_res[0] if zp_res else def_zp
            for s, r in zip(stars, results):
                s['mag_calibrated'] = r.get('mag_calibrated', np.nan)
                s['mag_calibrated_err'] = r.get('mag_calibrated_err', np.nan)
                s['is_variable'] = r.get('is_variable', False)
        os.makedirs(paths.OUTPUT_DIR, exist_ok=True)
        out_csv = os.path.join(paths.OUTPUT_DIR, base + ".csv")
        mfr.write_combined_csv(out_csv, stars, ref['airmass'] if np.isfinite(ref['airmass']) else 1.0)
        print(f"  Combined list: {out_csv}")
        out.append((out_csv, filter_name, zp, None, None, None, len(fr)))
    return out

def main():
    # run_config_gui now handles its own loop and calls run_pipeline in a thread
    run_config_gui(run_pipeline)

if __name__ == '__main__':
    main()
