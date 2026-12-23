import numpy as np
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import astropy.units as u
from python.calibration import get_ref_stars

def generate_shift_report(results, ref_catalog_file, header, tolerance_arcsec, output_md, 
                          center_ra=None, center_dec=None, radius_arcmin=15.0, ref_stars=None):
    """
    Cross-matches detected stars with the reference catalog and generates a 
    markdown report detailing the systematic positional shifts (RA, Dec, X, Y).
    """
    # v4.15: use the same search radius as the calibration step (was always 15')
    if ref_stars is None:           # v5.29: the pipeline passes the stars of the calibration step
        ref_stars = get_ref_stars(ref_catalog_file, center_ra, center_dec, radius_arcmin=radius_arcmin)
    if not ref_stars:
        # v5.29: the argument is a catalogue name, not a file - "catalog not found at GAIA_DR3" was misleading
        print(f"Shift report skipped: no {ref_catalog_file} reference stars in the field "
              f"(catalogue not available locally or online).")
        return
        
    try:
        wcs = WCS(header).celestial          # v5.29: 2-D part (FITS cubes)
    except Exception as e:
        print(f"Warning: Could not create WCS for shift analysis: {e}")
        return

    # Calculate ideal pixel coordinates for reference stars
    if ref_stars:      # v5.24: all stars in one call
        xs, ys = wcs.all_world2pix([rs['ra_deg'] for rs in ref_stars], [rs['dec_deg'] for rs in ref_stars], 1)
        for rs, x, y in zip(ref_stars, xs, ys):
            rs['pixel_x'] = float(x)
            rs['pixel_y'] = float(y)

    # Filter detected stars
    det_valid = []
    for rs in results:
        if 'ra_deg' in rs and rs['ra_deg'] != "" and 'refined_x' in rs:
            if not rs.get('saturated', False):
                det_valid.append({
                    'id': rs['id'],
                    'x': float(rs['refined_x']),
                    'y': float(rs['refined_y']),
                    'ra': float(rs['ra_deg']),
                    'dec': float(rs['dec_deg'])
                })
            
    if not det_valid:
        return

    # Cross-match
    ref_coords = SkyCoord(ra=[s['ra_deg'] for s in ref_stars]*u.deg, dec=[s['dec_deg'] for s in ref_stars]*u.deg)
    det_coords = SkyCoord(ra=[s['ra'] for s in det_valid]*u.deg, dec=[s['dec'] for s in det_valid]*u.deg)

    idx, d2d, d3d = ref_coords.match_to_catalog_sky(det_coords)

    dx_list = []
    dy_list = []
    dra_list = []
    ddec_list = []
    
    report_lines = []
    report_lines.append("# Positional Shift Analysis\n")
    report_lines.append("Here is a breakdown of how the positions of the matched stars deviate from their expected reference catalog coordinates. The shifts are calculated as `Detected Position - Reference Position`.\n")
    report_lines.append("## Individual Star Deviations\n")
    report_lines.append("| Reference ID | Detected ID | dRA (arcsec) | dDec (arcsec) | dX (pixels) | dY (pixels) |")
    report_lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")

    # v5.29: offsets of all matched stars in one call (was two SkyCoord objects per star)
    hit = [i for i in range(len(ref_stars)) if d2d[i].arcsec <= tolerance_arcsec]
    off = {}
    if hit:
        c_ref = SkyCoord(ra=[ref_stars[i]['ra_deg'] for i in hit] * u.deg, dec=[ref_stars[i]['dec_deg'] for i in hit] * u.deg)
        c_det = SkyCoord(ra=[det_valid[idx[i]]['ra'] for i in hit] * u.deg, dec=[det_valid[idx[i]]['dec'] for i in hit] * u.deg)
        dra_a, ddec_a = c_ref.spherical_offsets_to(c_det)
        off = {i: (float(a), float(b)) for i, a, b in zip(hit, dra_a.arcsec, ddec_a.arcsec)}
    for i, ref in enumerate(ref_stars):
        if i in off:
            det = det_valid[idx[i]]
            dra_arcsec, ddec_arcsec = off[i]
            
            dx = det['x'] - ref['pixel_x']
            dy = det['y'] - ref['pixel_y']
            
            dx_list.append(dx)
            dy_list.append(dy)
            dra_list.append(dra_arcsec)
            ddec_list.append(ddec_arcsec)
            
            report_lines.append(f"| **{ref['id']}** | {det['id']} | {dra_arcsec:.2f} | {ddec_arcsec:.2f} | {dx:.2f} | {dy:.2f} |")

    if not dx_list:
        return # No matches

    med_dra, std_dra = np.median(dra_list), np.std(dra_list)
    med_ddec, std_ddec = np.median(ddec_list), np.std(ddec_list)
    med_dx, std_dx = np.median(dx_list), np.std(dx_list)
    med_dy, std_dy = np.median(dy_list), np.std(dy_list)

    report_lines.append("\n## Overall Statistics\n")
    report_lines.append("> [!NOTE]")
    report_lines.append("> **Conclusion on Systematic Shifts**")
    report_lines.append(f"> The detected stars are, on average, offset by **{med_dx:+.2f} pixels** (X) and **{med_dy:+.2f} pixels** (Y).")
    report_lines.append(f"> In celestial coordinates, this is a shift of **{med_dra:+.2f} arcsec** (RA) and **{med_ddec:+.2f} arcsec** (Dec).\n")
    
    report_lines.append("| Metric | dRA (arcsec) | dDec (arcsec) | dX (pixels) | dY (pixels) |")
    report_lines.append("| :--- | :--- | :--- | :--- | :--- |")
    report_lines.append(f"| **Median Shift** | {med_dra:+.2f} | {med_ddec:+.2f} | {med_dx:+.2f} | {med_dy:+.2f} |")
    report_lines.append(f"| **Standard Deviation** | ±{std_dra:.2f} | ±{std_ddec:.2f} | ±{std_dx:.2f} | ±{std_dy:.2f} |")

    with open(output_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))

    return {
        'med_dx': med_dx, 'std_dx': std_dx,
        'med_dy': med_dy, 'std_dy': std_dy,
        'med_dra': med_dra, 'std_dra': std_dra,
        'med_ddec': med_ddec, 'std_ddec': std_ddec,
        'count': len(dx_list)
    }
