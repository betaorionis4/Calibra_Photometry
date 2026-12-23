import csv
import re
import os
from python import paths
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u
from astropy.stats import sigma_clipped_stats, sigma_clip
from astroquery.vizier import Vizier

def fetch_online_catalog(ra_deg, dec_deg, radius_arcmin=15, catalog_name="ATLAS", verbose=True, use_cache=True):
    """
    Photometric reference stars of a field (ATLAS-RefCat2, APASS, Gaia DR3, Landolt).
    v4.46: despite the historical name, offline sources come first - local catalogue copy,
    disk cache, local RefCat2 as substitute - and VizieR only after them (see below).
    Every star carries 'cat_source' (where it came from).
    """
    cache_name = catalog_name              # cache files keep the name as passed (older files stay valid)
    if verbose:
        print(f"Reference catalogue {catalog_name} for RA={ra_deg:.4f}, Dec={dec_deg:.4f}...")
    
    # Configure Vizier
    # ATLAS-RefCat2: J/ApJ/867/105
    # APASS DR9: II/336
    # Map user-friendly labels to official VizieR identifiers
    viz_map = {
        "ATLAS": "J/ApJ/867/105",
        "ATLAS REFCAT2": "J/ApJ/867/105",
        "APASS": "II/336",
        "APASS DR9": "II/336",
        "GAIA_DR3": "I/355",
        "LANDOLT": ["II/183A", "J/AJ/137/4186", "J/AJ/133/2502", "J/AJ/146/131"]
    }
    
    cat_upper = catalog_name.upper()
    if cat_upper in viz_map:
        catalog_id = viz_map[cat_upper]
    else:
        # Flexible fallback
        if "ATLAS" in cat_upper: catalog_id = viz_map["ATLAS"]
        elif "GAIA" in cat_upper: catalog_id = viz_map["GAIA_DR3"]
        elif "APASS" in cat_upper: catalog_id = viz_map["APASS"]
        elif "LANDOLT" in cat_upper: catalog_id = viz_map["LANDOLT"]
        elif "STETSON" in cat_upper: catalog_id = None      # v5.3: local files only
        else:
            print(f"Error: Unknown catalog {catalog_name}. Defaulting to ATLAS.")
            catalog_id = viz_map["ATLAS"]
    
    # Internal normalization for logic branches
    if "STETSON" in cat_upper: catalog_name = "STETSON"   # v5.3: local only (no VizieR table)
    elif "ATLAS" in cat_upper: catalog_name = "ATLAS"
    elif "GAIA" in cat_upper: catalog_name = "GAIA_DR3"
    elif "APASS" in cat_upper: catalog_name = "APASS"
    elif "LANDOLT" in cat_upper: catalog_name = "LANDOLT"

    # v4.46: offline first. Order:
    #   1. local copy of the chosen catalogue (Settings -> local catalogue folder)
    #   2. disk cache of an earlier online query of the chosen catalogue (<user folder>/cache/catalogs)
    #   3. APASS only: DR10 download from the AAVSO archive (option, default off) -> then local
    #   4. local ATLAS-RefCat2 copy as substitute (option 'prefer local catalogues', default on)
    #   5. VizieR (if online queries are allowed and VizieR answered recently)
    #   6. local ATLAS-RefCat2 substitute as last resort (if 4 was switched off)
    try:
        from python import local_catalogs as _lc
    except Exception:
        _lc = None

    def _local(substitute):
        if _lc is None:
            return None
        try:
            rows, used = _lc.query_best(catalog_name, ra_deg, dec_deg, radius_arcmin, verbose=verbose,
                                        substitute=substitute)
        except Exception as e:
            print(f"Local catalogue could not be read ({e}).")
            return None
        if rows is None:
            return None
        stars = stars_from_local_rows(rows, used)
        src = "local copy" if used == catalog_name else f"local {used} copy instead of {catalog_name}"
        for s_ in stars:
            s_['cat_source'] = src
        return _finish_ref_stars(stars, used, ra_deg, dec_deg, radius_arcmin, verbose, src)

    got = _local(substitute=False)                                    # 1
    if got is not None:
        return got
    if catalog_name == "STETSON":       # v5.3: Stetson standard fields exist only as local files
        got = _local(substitute=True)
        if got is None:
            print("Stetson standard fields: no standard star of the local Stetson folder in this field, and no "
                  "local ATLAS-RefCat2 copy covers it.")
        return got or []
    if use_cache:                                                     # 2
        try:
            cached = get_cached_catalog(ra_deg, dec_deg, radius_arcmin, cache_name, verbose=verbose)
        except Exception:
            cached = None
        if cached:
            for s_ in cached:
                s_['cat_source'] = "cache of an earlier online query"
            return cached
    online_ok = _lc is None or _lc.online_allowed()
    prefer_off = _lc is not None and _lc.prefer_offline()
    if catalog_name == "APASS" and online_ok and _lc is not None and _lc.apass_auto():   # 3
        try:
            from python import apass_dr10 as _ad
            if _ad.auto_download(ra_deg, dec_deg, radius_arcmin, log=print):
                local_rows = _lc.query(catalog_name, ra_deg, dec_deg, radius_arcmin, verbose=verbose)
                if local_rows is not None:
                    ref_stars = stars_from_local_rows(local_rows, catalog_name)
                    for s_ in ref_stars:
                        s_['cat_source'] = "APASS DR10 download"
                    return _finish_ref_stars(ref_stars, catalog_name, ra_deg, dec_deg, radius_arcmin, verbose,
                                             "APASS DR10 download")
        except Exception as e:
            print(f"APASS DR10 automatic download: {e}")
    if prefer_off or not online_ok:                                   # 4
        got = _local(substitute=True)
        if got is not None:
            return got
    if not online_ok:
        print(f"{catalog_name}: not available in the local catalogue folder for this field, and online "
              "queries are switched off (Settings).")
        return []

    # v4.34: shorter timeout; a server that did not answer is skipped for a while
    from python import online as _online
    if not _online.available('vizier'):
        if verbose:
            print(f"{catalog_name}: VizieR was not reachable a short while ago - skipped (local data only).")
        return (_local(substitute=True) or []) if not prefer_off else []      # 6
    _online.set_timeout()
    
    v = Vizier(columns=['*', '_RAJ2000', '_DEJ2000'], row_limit=-1, timeout=_online.TIMEOUT)
    coord = SkyCoord(ra=ra_deg, dec=dec_deg, unit=(u.deg, u.deg), frame='icrs')
    
    try:
        if verbose:
            print(f"Querying VizieR {catalog_id}...")
        result = v.query_region(coord, radius=radius_arcmin * u.arcmin, catalog=catalog_id)
        _online.ok('vizier')
    except Exception as e:
        print(f"Error querying VizieR: {e}")
        _online.failed('vizier', e)
        return (_local(substitute=True) or []) if not prefer_off else []      # 6

    if not result or len(result) == 0:
        print(f"VizieR returned no tables for {catalog_name}. Trying fallback ID...")
        # Fallback for ATLAS if specific ID fails
        if catalog_name == "ATLAS":
            try:
                result = v.query_region(coord, radius=radius_arcmin * u.arcmin, catalog="atlas")
                if not result:
                    return []
            except Exception:
                return []
        else:
            return []

    table = result[0]
    print(f"VizieR returned {len(result)} tables for {catalog_name}.")
    ref_stars = []
    n_bad_rows = 0
    for table in result:
        cols = table.colnames
        for row in table:
            try:
                # Handle masked elements from VizieR to avoid UserWarnings
                def get_val(col):
                    if col not in cols: return np.nan
                    val = row[col]
                    if np.ma.is_masked(val): return np.nan
                    try: return float(val)
                    except Exception: return np.nan

                def first_val(*names):          # v5.3: first column that exists and has a value
                    for n_ in names:
                        v_ = get_val(n_)
                        if np.isfinite(v_):
                            return v_
                    return np.nan
                u_mag = r_mag = i_mag = np.nan
                if catalog_name == "ATLAS":
                    ra = float(row['RA_ICRS'])
                    dec = float(row['DE_ICRS'])
                    g = float(row['gmag']) if 'gmag' in cols else np.nan
                    r = float(row['rmag']) if 'rmag' in cols else np.nan
                    
                    v_mag, b_mag = atlas_to_vb(g, r)
                    
                    if 'Vmag' in cols and not np.isnan(float(row['Vmag'])): v_mag = float(row['Vmag'])
                    if 'Bmag' in cols and not np.isnan(float(row['Bmag'])): b_mag = float(row['Bmag'])
                    r_mag, i_mag = gaia_to_ri(first_val('Gmag', 'Gaia'), first_val('BPmag', 'BP'), first_val('RPmag', 'RP'))
                    if not np.isfinite(r_mag):
                        r_mag, i_mag = ps1_to_ri(g, r, first_val('imag'))

                elif catalog_name == "GAIA_DR3":
                    ra = float(row['RA_ICRS'])
                    dec = float(row['DE_ICRS'])
                
                    g = get_val('Gmag')
                    bp = get_val('BPmag')
                    rp = get_val('RPmag')
                
                    v_mag, b_mag = gaia_to_vb(g, bp, rp)
                    r_mag, i_mag = gaia_to_ri(g, bp, rp)

                elif catalog_name == "LANDOLT":
                    ra = float(row['_RAJ2000']) if '_RAJ2000' in cols else float(row['RAJ2000'])
                    dec = float(row['_DEJ2000']) if '_DEJ2000' in cols else float(row['DEJ2000'])
                
                    if 'Vmag' in cols: v_mag = get_val('Vmag')
                    elif '<Vmag>' in cols: v_mag = get_val('<Vmag>')
                    else: v_mag = np.nan
                    
                    if 'B-V' in cols: b_v = get_val('B-V')
                    elif '<B-V>' in cols: b_v = get_val('<B-V>')
                    else: b_v = np.nan
                    
                    b_mag = v_mag + b_v if not np.isnan(v_mag) and not np.isnan(b_v) else np.nan
                    ub, vr, vi = first_val('U-B', '<U-B>'), first_val('V-R', '<V-R>'), first_val('V-I', '<V-I>')
                    u_mag = b_mag + ub if _fin(b_mag, ub) else np.nan
                    r_mag = v_mag - vr if _fin(v_mag, vr) else np.nan
                    i_mag = v_mag - vi if _fin(v_mag, vi) else np.nan

                else: # Default/APASS
                    ra = float(row['RAJ2000'])
                    dec = float(row['DEJ2000'])
                    v_mag = get_val('Vmag')
                    b_mag = get_val('Bmag')
                    r_mag, i_mag = sdss_to_ri(first_val("r'mag", 'rmag'), first_val("i'mag", 'imag'))

                if not np.isnan(v_mag) and v_mag < 18.0:
                    # Capture a natural identifier for the star
                    cat_id = ""
                    if catalog_name == "GAIA_DR3" and 'Source' in cols:
                        cat_id = f"Gaia {row['Source']}"
                    elif catalog_name == "ATLAS" and 'objID' in cols:
                        cat_id = f"ATLAS {row['objID']}"
                    elif catalog_name == "LANDOLT" and 'Star' in cols:
                        cat_id = str(row['Star'])
                    elif catalog_name == "APASS":
                        if 'recno' in cols:
                            cat_id = f"APASS {row['recno']}"
                        else:
                            try:                # v5.29: same text without a SkyCoord per row
                                from python.star_detection import format_hms as _fh, format_dms as _fd
                                ra_str = _fh(ra).replace('h', '').replace('m', '').rstrip('s')
                                dec_str = _fd(dec).replace('d', '').replace('m', '').rstrip('s')
                                cat_id = f"APASS J{ra_str}{dec_str}"
                            except Exception:
                                cat_id = f"APASS_{len(ref_stars)}"
                    
                    ref_stars.append({
                        'id': f"online_{len(ref_stars)}",
                        'cat_id': cat_id,
                        'ra_deg': ra,
                        'dec_deg': dec,
                        'V_mag': v_mag,
                        'B_mag': b_mag,
                        'U_mag': u_mag, 'R_mag': r_mag, 'I_mag': i_mag,     # v5.3
                        'raw_g': g if catalog_name == "ATLAS" else np.nan,
                        'raw_r': r if catalog_name == "ATLAS" else np.nan,
                        'raw_G': g if catalog_name == "GAIA_DR3" else np.nan,
                        'raw_BP': bp if catalog_name == "GAIA_DR3" else np.nan,
                        'raw_RP': rp if catalog_name == "GAIA_DR3" else np.nan
                    })
            except Exception:
                n_bad_rows += 1          # v5.25: counted and reported (was dropped silently)
                continue
    if n_bad_rows and verbose:
        print(f"  {n_bad_rows} VizieR rows of {catalog_name} skipped (unreadable values).")

    for s_ in ref_stars:
        s_['cat_source'] = "VizieR"
    ref_stars = _finish_ref_stars(ref_stars, catalog_name, ra_deg, dec_deg, radius_arcmin, verbose, "VizieR")
    if ref_stars and use_cache:            # v4.46: only online results are cached (local copies are fast)
        try:
            save_to_cache(ref_stars, ra_deg, dec_deg, radius_arcmin, cache_name, verbose=verbose)
        except Exception as e:
            print(f"Catalogue cache not written: {e}")
    return ref_stars


def atlas_to_vb(g, r):
    """Johnson V, B from Pan-STARRS g, r (Kostov & Bonev 2017, arXiv:1706.06147; Bulg. Astron. J.
    28, 3, 2018). nan if g or r is missing
    (v4.15: no B/V without both bands)."""
    if g is None or r is None or np.isnan(g) or np.isnan(r):
        return np.nan, np.nan
    color = g - r
    return (g - 0.020 - 0.498 * color - 0.008 * color ** 2,
            g + 0.199 + 0.540 * color + 0.016 * color ** 2)


def _fin(*xs):
    return all(x is not None and np.isfinite(x) for x in xs)


def gaia_to_ri(G, bp, rp):
    """v5.3: Cousins R, I from Gaia G, BP, RP (Riello et al. 2021, A&A 649, A3, Table C2; Gaia DR3
    documentation sec. 5.5.1). Checked against
    880 Landolt standards (local RefCat2): R median +0.008, I -0.008 mag, scatter 0.022/0.026."""
    if not _fin(G, bp, rp):
        return np.nan, np.nan
    c = bp - rp
    R = G - (-0.02275 + 0.3961 * c - 0.1243 * c ** 2 - 0.01396 * c ** 3 + 0.003775 * c ** 4)
    I = G - (0.01753 + 0.76 * c - 0.0991 * c ** 2)
    return R, I


def ps1_to_ri(g, r, i):
    """v5.3: Cousins R, I from Pan-STARRS g, r, i (Tonry et al. 2012, ApJ 750, 99, Table 6). Against 883
    Landolt standards: R +0.023, I +0.017 mag (fallback when RefCat2 has no Gaia colours)."""
    if not _fin(g, r, i):
        return np.nan, np.nan
    x = g - r
    return r - 0.137 - 0.108 * x - 0.029 * x ** 2, i - 0.366 - 0.136 * x - 0.018 * x ** 2


def sdss_to_ri(r, i):
    """v5.3: Cousins R, I from Sloan r, i (Lupton 2005,
    https://www.sdss3.org/dr8/algorithms/sdssUBVRITransform.php) - for APASS DR10. Approximate: against
    38 Landolt stars in APASS fields R -0.044, I -0.078 mag (APASS V/B themselves -0.03/+0.03)."""
    if not _fin(r, i):
        return np.nan, np.nan
    return r - 0.2936 * (r - i) - 0.1439, r - 1.2444 * (r - i) - 0.3820


BAND_KEYS = {'U': 'U_mag', 'B': 'B_mag', 'V': 'V_mag', 'R': 'R_mag', 'I': 'I_mag', 'L': 'V_mag'}


def band_mag(star, band):
    """v5.3: catalogue magnitude of a reference star in a band ('U','B','V','R','I'; 'L' and
    unknown bands -> V, as before). nan if the catalogue has no value in that band."""
    try:
        v = star.get(BAND_KEYS.get(str(band or 'V').upper(), 'V_mag'), np.nan)
        v = float(v)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def gaia_to_vb(G, bp, rp):
    """Johnson V, B from Gaia G, BP, RP. V: Riello et al. 2021, A&A 649, A3, Table C2 (G - V polynomial).
    B: no published source is recorded for this polynomial (see docs/references.md)."""
    if any(x is None or np.isnan(x) for x in (G, bp, rp)):
        return np.nan, np.nan
    c = bp - rp
    return (G + 0.02704 - 0.01424 * c + 0.2156 * c ** 2 - 0.01426 * c ** 3,
            G - 0.01448 + 0.6874 * c + 0.3604 * c ** 2 - 0.06718 * c ** 3 + 0.006061 * c ** 4)


def stars_from_local_rows(rows, catalog_name):
    """v4.26: convert raw rows of a local catalogue copy (python.local_catalogs.query)
    into Calibra's reference-star dicts - same conversions as for VizieR results."""
    from python import local_catalogs as lc
    from python.star_detection import format_hms as _fmt_hms, format_dms as _fmt_dms
    cat = lc.normalize_name(catalog_name)
    out = []
    for row in rows:
        ra, dec = row['_ra'], row['_dec']
        g = r = G = bp = rp = np.nan
        u_mag = r_mag = i_mag = np.nan            # v5.3: Johnson U, Cousins R, I
        if cat == 'ATLAS':
            g, r = lc.value(row, 'g_sdss'), lc.value(row, 'r_sdss')
            G, bp, rp = lc.value(row, 'G'), lc.value(row, 'BP'), lc.value(row, 'RP')   # v4.46: Gaia part of RefCat2
            v_mag, b_mag = atlas_to_vb(g, r)
            V_, B_ = lc.value(row, 'V'), lc.value(row, 'B')      # explicit V/B columns, if present
            if not np.isnan(V_): v_mag = V_
            if not np.isnan(B_): b_mag = B_
            r_mag, i_mag = gaia_to_ri(G, bp, rp)               # Gaia part of RefCat2 (best, see gaia_to_ri)
            if not np.isfinite(r_mag):
                r_mag, i_mag = ps1_to_ri(g, r, lc.value(row, 'i_sdss'))
        elif cat == 'GAIA_DR3':
            G, bp, rp = lc.value(row, 'G'), lc.value(row, 'BP'), lc.value(row, 'RP')
            v_mag, b_mag = gaia_to_vb(G, bp, rp)
            r_mag, i_mag = gaia_to_ri(G, bp, rp)
        elif cat == 'LANDOLT':
            v_mag = lc.value(row, 'V')
            bv = lc.value(row, 'BV')
            b_mag = v_mag + bv if not (np.isnan(v_mag) or np.isnan(bv)) else lc.value(row, 'B')
            ub, vr, vi = lc.value(row, 'UB'), lc.value(row, 'VR'), lc.value(row, 'VI')
            u_mag = b_mag + ub if _fin(b_mag, ub) else np.nan
            r_mag = v_mag - vr if _fin(v_mag, vr) else np.nan
            i_mag = v_mag - vi if _fin(v_mag, vi) else np.nan
        elif cat == 'STETSON':                 # v5.3: U B V R I directly (explicit columns below)
            v_mag, b_mag = lc.value(row, 'V'), lc.value(row, 'B')
        else:  # APASS
            v_mag, b_mag = lc.value(row, 'V'), lc.value(row, 'B')
            r_mag, i_mag = sdss_to_ri(lc.value(row, 'r_sdss'), lc.value(row, 'i_sdss'))
        U_, R_, I_ = lc.value(row, 'U'), lc.value(row, 'R'), lc.value(row, 'I')   # explicit columns win
        u_mag = U_ if np.isfinite(U_) else u_mag
        r_mag = R_ if np.isfinite(R_) else r_mag
        i_mag = I_ if np.isfinite(I_) else i_mag
        if np.isnan(v_mag) or v_mag >= 18.0:
            continue
        ident = lc.text(row, 'id')
        prefix = {'GAIA_DR3': 'Gaia', 'ATLAS': 'ATLAS', 'APASS': 'APASS', 'LANDOLT': '', 'STETSON': ''}.get(cat, '')
        if ident:
            cat_id = f"{prefix} {ident}".strip()
        else:
            try:                    # v5.29: same text as astropy's to_string(sep=''), without a SkyCoord per row
                cat_id = (f"{prefix or 'J'} J" if prefix else "J") + \
                    _fmt_hms(ra).replace('h', '').replace('m', '').rstrip('s') + \
                    _fmt_dms(dec).replace('d', '').replace('m', '').rstrip('s')
            except Exception:
                cat_id = f"{prefix}_{len(out)}"
        out.append({'id': f"online_{len(out)}", 'cat_id': cat_id, 'ra_deg': ra, 'dec_deg': dec,
                    'V_mag': v_mag, 'B_mag': b_mag, 'U_mag': u_mag, 'R_mag': r_mag, 'I_mag': i_mag,
                    'raw_g': g if cat == 'ATLAS' else np.nan, 'raw_r': r if cat == 'ATLAS' else np.nan,
                    'raw_G': G, 'raw_BP': bp, 'raw_RP': rp})
    return out


def _finish_ref_stars(ref_stars, catalog_name, ra_deg, dec_deg, radius_arcmin, verbose, source):
    if ref_stars:
        # Cross match with GAIA DR3 if not already GAIA_DR3
        if catalog_name != "GAIA_DR3":
            cross_match_with_gaia(ref_stars, ra_deg, dec_deg, radius_arcmin, verbose=verbose)
        else:
            for s in ref_stars:
                s['gaia_id'] = s.get('cat_id', '')
        # Cross match with local AUIDs
        cross_match_with_local_auids(ref_stars, verbose=verbose)
    if verbose:
        print(f"Successfully retrieved {len(ref_stars)} stars from {catalog_name} ({source}).")
    return ref_stars

def cross_match_with_gaia(ref_stars, ra_deg, dec_deg, radius_arcmin, verbose=True):
    if not ref_stars:
        return
    for s in ref_stars:
        s['gaia_id'] = ""
    try:
        from astroquery.vizier import Vizier
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        
        # v4.26: local Gaia copy first
        from python import local_catalogs as _lc
        rows = _lc.query("GAIA_DR3", ra_deg, dec_deg, radius_arcmin * 1.1, verbose=False)
        if rows is not None:
            if not rows:
                return
            gaia_table = {'Source': np.array([_lc.text(r, 'id') for r in rows], dtype=object)}
            gaia_coords = SkyCoord(ra=[r['_ra'] for r in rows], dec=[r['_dec'] for r in rows], unit=u.deg)
            gaia_table = [{'Source': x} for x in gaia_table['Source']]
        else:
            from python import online as _online
            # v4.46: Gaia source IDs are only labels - not fetched online when local catalogues
            # are preferred (RefCat2 has Gaia photometry but no source IDs)
            if not _lc.online_allowed() or _lc.prefer_offline() or not _online.available('vizier'):
                return
            if verbose:
                print(f"Querying GAIA DR3 for cross-matching near RA={ra_deg:.4f}, Dec={dec_deg:.4f}...")
            _online.set_timeout()
            v = Vizier(columns=['Source', '_RAJ2000', '_DEJ2000'], row_limit=-1, timeout=_online.TIMEOUT)
            coord = SkyCoord(ra=ra_deg, dec=dec_deg, unit=(u.deg, u.deg), frame='icrs')
            try:
                result = v.query_region(coord, radius=(radius_arcmin * 1.1) * u.arcmin, catalog="I/355")
                _online.ok('vizier')
            except Exception as e:
                _online.failed('vizier', e)
                raise

            if not result or len(result) == 0:
                if verbose:
                    print("No Gaia stars found for cross-matching.")
                return

            gaia_table = result[0]
            gaia_coords = SkyCoord(ra=gaia_table['_RAJ2000'], dec=gaia_table['_DEJ2000'], unit=u.deg)
        star_coords = SkyCoord(ra=[s['ra_deg'] for s in ref_stars], dec=[s['dec_deg'] for s in ref_stars], unit=u.deg)
        
        idx, d2d, _ = star_coords.match_to_catalog_sky(gaia_coords)
        for i, star in enumerate(ref_stars):
            dist_arcsec = d2d[i].arcsec
            if dist_arcsec < 2.0:
                star['gaia_id'] = f"Gaia {gaia_table[idx[i]]['Source']}"
        if verbose:
            matched_count = sum(1 for s in ref_stars if s.get('gaia_id'))
            print(f"Cross-matched {matched_count}/{len(ref_stars)} stars with GAIA DR3.")
    except Exception as e:
        print(f"Error cross-matching with Gaia: {e}")

_AUID_CACHE = {}


def cross_match_with_local_auids(ref_stars, local_csv_path=None, verbose=True):
    local_csv_path = local_csv_path or paths.REFERENCE_STARS_FILE
    if not ref_stars:
        return
    for s in ref_stars:
        s['auid'] = ""
        
    if not os.path.exists(local_csv_path):
        return
    try:
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        
        # v5.29: the AUID file and its coordinates are read once per file version (were read per frame)
        st_ = os.stat(local_csv_path)
        key_ = (local_csv_path, st_.st_size, st_.st_mtime_ns)
        if _AUID_CACHE.get('key') != key_:
            ls_ = read_reference_catalog(local_csv_path)
            _AUID_CACHE.update(key=key_, stars=ls_, coords=SkyCoord(
                ra=[s['ra_deg'] for s in ls_], dec=[s['dec_deg'] for s in ls_], unit=u.deg) if ls_ else None)
        local_stars, local_coords = _AUID_CACHE['stars'], _AUID_CACHE['coords']
        if not local_stars:
            return

        star_coords = SkyCoord(ra=[s['ra_deg'] for s in ref_stars], dec=[s['dec_deg'] for s in ref_stars], unit=u.deg)
        
        idx, d2d, _ = star_coords.match_to_catalog_sky(local_coords)
        for i, star in enumerate(ref_stars):
            dist_arcsec = d2d[i].arcsec
            if dist_arcsec < 2.0:
                star['auid'] = local_stars[idx[i]]['id']
        if verbose:
            matched_count = sum(1 for s in ref_stars if s.get('auid'))
            print(f"Cross-matched {matched_count}/{len(ref_stars)} stars with local AUIDs.")
    except Exception as e:
        print(f"Error cross-matching with local AUIDs: {e}")

def get_cached_catalog(ra, dec, radius, catalog_name, cache_dir=None, verbose=True):
    """
    Checks for a cached version of the catalog query.
    """
    cache_dir = cache_dir or paths.CATALOG_CACHE_DIR
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
        
    cache_file = os.path.join(cache_dir, f"{catalog_name}_{ra:.3f}_{dec:.3f}_{float(radius):.1f}.csv")
    
    if os.path.exists(cache_file):
        if verbose:
            print(f"Loading cached catalog from {cache_file}")
        ref_stars = []
        with open(cache_file, 'r') as f:
            reader = csv.DictReader(f)
            # Treat files without the newer columns as cache misses to regenerate them
            if not reader.fieldnames or 'cat_id' not in reader.fieldnames or 'gaia_id' not in reader.fieldnames or 'auid' not in reader.fieldnames or 'vsx_name' not in reader.fieldnames:
                if verbose:
                    print(f"Cache file {cache_file} is outdated. Treating as cache miss.")
                return None
            for row in reader:
                ref_stars.append({
                    'id': row['id'],
                    'cat_id': '' if row.get('cat_id', '') in ('nan', None) else row.get('cat_id', ''),
                    'gaia_id': '' if row.get('gaia_id', '') in ('nan', None) else row.get('gaia_id', ''),
                    'auid': '' if row.get('auid', '') in ('nan', None) else row.get('auid', ''),
                    'vsx_name': '' if row.get('vsx_name', '') in ('nan', None) else row.get('vsx_name', ''),
                    'ra_deg': float(row['ra_deg']),
                    'dec_deg': float(row['dec_deg']),
                    'V_mag': float(row['V_mag']),
                    'B_mag': float(row['B_mag']),
                    'raw_g': float(row['raw_g']) if row.get('raw_g') and row['raw_g'] != 'nan' else np.nan,
                    'raw_r': float(row['raw_r']) if row.get('raw_r') and row['raw_r'] != 'nan' else np.nan,
                    'raw_G': float(row['raw_G']) if row.get('raw_G') and row['raw_G'] != 'nan' else np.nan,
                    'raw_BP': float(row['raw_BP']) if row.get('raw_BP') and row['raw_BP'] != 'nan' else np.nan,
                    'raw_RP': float(row['raw_RP']) if row.get('raw_RP') and row['raw_RP'] != 'nan' else np.nan,
                    # v5.3 (older cache files: nan)
                    'U_mag': float(row['U_mag']) if row.get('U_mag') and row['U_mag'] != 'nan' else np.nan,
                    'R_mag': float(row['R_mag']) if row.get('R_mag') and row['R_mag'] != 'nan' else np.nan,
                    'I_mag': float(row['I_mag']) if row.get('I_mag') and row['I_mag'] != 'nan' else np.nan,
                })
        return ref_stars
    return None

def save_to_cache(ref_stars, ra, dec, radius, catalog_name, cache_dir=None, verbose=True):
    cache_dir = cache_dir or paths.CATALOG_CACHE_DIR
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
    
    cache_file = os.path.join(cache_dir, f"{catalog_name}_{ra:.3f}_{dec:.3f}_{float(radius):.1f}.csv")
    fieldnames = ['id', 'cat_id', 'gaia_id', 'auid', 'vsx_name', 'ra_deg', 'dec_deg', 'V_mag', 'B_mag', 'raw_g', 'raw_r', 'raw_G', 'raw_BP', 'raw_RP',
                  'U_mag', 'R_mag', 'I_mag']   # v5.3
    with paths.atomic_open(cache_file, 'w', newline='') as f:      # v5.29: atomic (read back as complete)
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in ref_stars:
            # Ensure all keys exist in the dictionary for the writer
            row = {k: s.get(k, np.nan) for k in fieldnames}
            writer.writerow(row)
    if verbose:
        print(f"Saved catalog to cache: {cache_file}")

def _dra(ra1, ra2):
    """v5.23: RA difference ra1 - ra2 in degrees, wrapped into -180..180 (fields near RA 0h,
    e.g. NGC 7790 at 359.7 deg: a star at RA 0.1 deg is 0.4 deg away, not 359.6)."""
    return (np.asarray(ra1, dtype=float) - ra2 + 180.0) % 360.0 - 180.0


def _num_or_nan(text):
    """v5.23: first number of a catalogue cell ('12.345 (0.021)' -> 12.345); NaN if there is none."""
    m_ = re.match(r'\s*([-+]?\d+(?:\.\d*)?|[-+]?\.\d+)', str(text or ''))   # v5.28: also a leading '+'
    return float(m_.group(1)) if m_ else np.nan


def read_reference_catalog(csv_path):
    """
    Reads the AAVSO reference star CSV.
    Extracts RA (deg), Dec (deg), V mag, and B mag.
    """
    ref_stars = []
    
    if not os.path.exists(csv_path):
        print(f"Error: Reference catalog not found at {csv_path}")
        return ref_stars

    with open(csv_path, mode='r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                auid = row.get('AUID', 'Unknown')
                ra_str = row.get('RA', '')
                dec_str = row.get('Dec', '')
                v_str = row.get('V', '') or ''
                bv_str = row.get('B-V', '') or ''
                
                # Extract decimal degrees inside brackets e.g. [144.38566589°]
                ra_match = re.search(r'\[(.*?)[°]\]', ra_str)
                dec_match = re.search(r'\[(.*?)[°]\]', dec_str)
                
                if ra_match and dec_match:
                    ra_deg = float(ra_match.group(1))
                    dec_deg = float(dec_match.group(1))
                else:
                    # Try direct float conversion
                    ra_deg = float(ra_str)
                    dec_deg = float(dec_str)
                
                # Extract magnitudes, ignoring uncertainties in parentheses.
                # v5.23: each field on its own; a missing or non-numeric value ('', '—') is NaN.
                # Before, an empty B-V gave B = V (a B calibrator with colour 0) and a '—' dropped
                # the whole row, including its valid V.
                v_mag = _num_or_nan(v_str)
                bv_mag = _num_or_nan(bv_str)
                # B = (B-V) + V, only if both are known
                b_mag = bv_mag + v_mag if np.isfinite(bv_mag) and np.isfinite(v_mag) else np.nan
                if not np.isfinite(v_mag) and not np.isfinite(b_mag):
                    continue
                
                ref_stars.append({
                    'id': auid,
                    'ra_deg': ra_deg,
                    'dec_deg': dec_deg,
                    'V_mag': v_mag,
                    'B_mag': b_mag
                })
            except Exception:
                continue
                
    return ref_stars

def get_ref_stars(ref_catalog_file, center_ra=None, center_dec=None, radius_arcmin=15, verbose=True):
    """
    Helper function to load stars from local CSV or Online Catalog.
    """
    ref_stars = []
    ref_catalog_file = paths.translate_legacy(ref_catalog_file)   # v5.0: old relative paths
    cat_upper = ref_catalog_file.upper()
    is_online = (not os.path.isfile(ref_catalog_file)
                 and any(k in cat_upper for k in ["ATLAS", "APASS", "GAIA", "LANDOLT", "STETSON"]))

    if is_online and center_ra is not None and center_dec is not None:
        cat_name = cat_upper # Normalized inside fetch_online_catalog
        # v4.46: local copy -> cache -> local RefCat2 substitute -> VizieR, all inside
        # fetch_online_catalog (before: the cache of old online results came before the local copy)
        ref_stars = fetch_online_catalog(center_ra, center_dec, radius_arcmin, cat_name, verbose=verbose)
        if ref_stars:
            mark_variable_stars(ref_stars, center_ra, center_dec, radius_arcmin, verbose=verbose)
    else:
        ref_stars = read_reference_catalog(ref_catalog_file)
    return ref_stars

def fetch_vsx_catalog(ra_deg, dec_deg, radius_arcmin=15, verbose=True):
    if verbose:
        print(f"Fetching VSX catalog from VizieR for RA={ra_deg:.4f}, Dec={dec_deg:.4f}...")
    
    # v4.26: local VSX copy first
    out = _vsx_local(ra_deg, dec_deg, radius_arcmin, verbose)
    if out is not None:
        return out
    try:
        from python import local_catalogs as _lc
    except Exception:
        _lc = None
    if _lc is not None and not _lc.online_allowed():
        return []
    from python import online as _online
    if not _online.available('vizier'):
        return []
    _online.set_timeout()
    
    v = Vizier(catalog="B/vsx/vsx", columns=['OID', 'Name', '_RAJ2000', '_DEJ2000', 'Type', 'max', 'min', 'f_min', 'Period'], row_limit=-1, timeout=_online.TIMEOUT)
    coord = SkyCoord(ra=ra_deg, dec=dec_deg, unit=(u.deg, u.deg), frame='icrs')
    
    try:
        result = v.query_region(coord, radius=radius_arcmin * u.arcmin)
        _online.ok('vizier')
    except Exception as e:
        print(f"Error querying VSX: {e}")
        _online.failed('vizier', e)
        return []
        
    if not result or len(result) == 0:
        if verbose:
            print("No VSX variables found in this region.")
        return []
        
    table = result[0]
    vsx_stars = []
    for row in table:
        try:
            max_val = float(row['max']) if 'max' in row.colnames and not np.ma.is_masked(row['max']) else np.nan
            min_val = float(row['min']) if 'min' in row.colnames and not np.ma.is_masked(row['min']) else np.nan
            f_min_val = str(row['f_min']).strip().upper() if 'f_min' in row.colnames and not np.ma.is_masked(row['f_min']) else ''
            
            # If minimum magnitude column is actually the amplitude (f_min is Y or ( or min_val < max_val)
            if not np.isnan(max_val) and not np.isnan(min_val):
                is_amp = (f_min_val in ['Y', '(']) or (min_val < max_val)
                if is_amp:
                    min_val = max_val + min_val
                    
            vsx_stars.append({
                'id': str(row['Name']),
                'ra_deg': float(row['_RAJ2000']),
                'dec_deg': float(row['_DEJ2000']),
                'Type': str(row['Type']) if 'Type' in row.colnames and not np.ma.is_masked(row['Type']) else '',
                'max': max_val,
                'min': min_val,
                'Period': float(row['Period']) if 'Period' in row.colnames and not np.ma.is_masked(row['Period']) else np.nan
            })
        except Exception:
            continue
            
    if verbose:
        print(f"Successfully retrieved {len(vsx_stars)} variable stars from VSX.")
    return vsx_stars

def _vsx_local(ra_deg, dec_deg, radius_arcmin, verbose=False):
    """Variables from the local VSX copy, or None if there is none for this field."""
    try:
        from python import local_catalogs as _lc
        rows = _lc.query("VSX", ra_deg, dec_deg, radius_arcmin, verbose=verbose)
    except Exception:
        return None
    if rows is None:
        return None
    out = []
    for r_ in rows:
        mx, mn = _lc.value(r_, 'max'), _lc.value(r_, 'min')
        if np.isfinite(mx) and np.isfinite(mn) and mn < mx:
            mn = mx + mn           # amplitude given instead of minimum
        out.append({'id': _lc.text(r_, 'id'), 'ra_deg': r_['_ra'], 'dec_deg': r_['_dec'],
                    'Type': _lc.text(r_, 'type'), 'max': mx, 'min': mn, 'Period': _lc.value(r_, 'period')})
    if verbose:
        print(f"VSX (local copy): {len(out)} variable stars.")
    return out


def _vsx_from_local_gcvs(ra_deg, dec_deg, radius_arcmin, verbose=False):
    """v4.46: variables of the local GCVS list in VSX format (offline fallback), or None."""
    try:
        from python import local_catalogs as _lc
        tg = _lc.gcvs_in_field(ra_deg, dec_deg, radius_arcmin)
    except Exception:
        return None
    if tg is None:
        return None
    out = []
    for t in tg:
        def _f(k):
            try:
                return float(t.get(k))
            except (TypeError, ValueError):
                return np.nan
        out.append({'id': t.get('name', ''), 'ra_deg': float(t['ra']), 'dec_deg': float(t['dec']),
                    'Type': t.get('type', '') or '', 'max': _f('max'), 'min': _f('min'), 'Period': _f('period')})
    if verbose:
        print(f"VSX not available - {len(out)} variables from the local GCVS list used instead.")
    return out


def get_vsx_stars(ra_deg, dec_deg, radius_arcmin=15, cache_dir=None, verbose=True):
    """Known variables of a field. Order: local VSX copy -> cache of earlier online queries ->
    local GCVS list if 'prefer local catalogues' is on (v5.0.1) -> VizieR -> local GCVS list
    (if VizieR is off or not reachable)."""
    cache_dir = cache_dir or paths.CATALOG_CACHE_DIR
    local = _vsx_local(ra_deg, dec_deg, radius_arcmin, verbose)
    if local is not None:
        return local
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)
        
    cache_file = os.path.join(cache_dir, f"VSX_{ra_deg:.4f}_{dec_deg:.4f}_{radius_arcmin}.csv")
    
    # Check if a cache file for this query or one covering it exists
    best_cache_file = None
    if os.path.exists(cache_file):
        best_cache_file = cache_file
    else:
        # Scan cache directory for a file with close coordinates and a larger or equal radius
        try:
            for fname in os.listdir(cache_dir):
                if fname.startswith("VSX_") and fname.endswith(".csv"):
                    parts = fname[:-4].split("_")
                    if len(parts) == 4:
                        try:
                            c_ra = float(parts[1])
                            c_dec = float(parts[2])
                            c_rad = float(parts[3])
                            
                            # Check if the center is within 0.05 degrees (3 arcmin)
                            dist_deg = np.sqrt((_dra(c_ra, ra_deg) * np.cos(np.radians(dec_deg)))**2 + (c_dec - dec_deg)**2)   # v5.23: RA wrap
                            if dist_deg < 0.05:
                                # Check if cached radius adjusted for the offset covers the requested radius (with a 2 arcmin tolerance)
                                if (c_rad - dist_deg * 60.0) >= (radius_arcmin - 2.0):
                                    if verbose:
                                        print(f"VSX Cache: Reusing {fname} (covers requested region)")
                                    best_cache_file = os.path.join(cache_dir, fname)
                                    break
                        except ValueError:
                            continue
        except Exception as e:
            if verbose: print(f"Error scanning VSX cache directory: {e}")

    vsx_stars = []
    if best_cache_file and os.path.exists(best_cache_file):
        try:
            with open(best_cache_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                # Allow loading old cached files that don't have the Period column yet (using nan fallback)
                is_old = 'Period' not in reader.fieldnames
                if is_old:
                    if verbose: print("VSX Cache: Reusing old cache (missing Period).")
                else:
                    if verbose: print(f"Loading cached VSX catalog from {best_cache_file}")
                
                for row in reader:
                    # Only keep stars within the requested radius of the requested center
                    star_ra = float(row['ra_deg'])
                    star_dec = float(row['dec_deg'])
                    dist_arcmin = np.sqrt((_dra(star_ra, ra_deg) * np.cos(np.radians(dec_deg)))**2 + (star_dec - dec_deg)**2) * 60.0   # v5.23: RA wrap
                    if dist_arcmin <= radius_arcmin:
                        max_val = float(row['max']) if row.get('max') and row['max'] != 'nan' else np.nan
                        min_val = float(row['min']) if row.get('min') and row['min'] != 'nan' else np.nan
                        if not np.isnan(max_val) and not np.isnan(min_val) and min_val < max_val:
                            min_val = max_val + min_val
                        vsx_stars.append({
                            'id': row['id'],
                            'ra_deg': star_ra,
                            'dec_deg': star_dec,
                            'Type': row.get('Type', ''),
                            'max': max_val,
                            'min': min_val,
                            'Period': float(row['Period']) if (not is_old and row.get('Period') and row['Period'] != 'nan') else np.nan
                        })
                return vsx_stars
        except Exception as e:
            if verbose: print(f"Error reading VSX cache: {e}")
            vsx_stars = []
        
    # v5.0.1: 'prefer local catalogues' -> local GCVS list BEFORE VizieR (before: only after
    # VizieR had failed, i.e. one failed online request and a 10 min VizieR pause first).
    # The GCVS list holds fewer variables than VSX; a local VSX copy would be complete.
    try:
        from python import local_catalogs as _lc
        _pref = _lc.prefer_offline()
    except Exception:
        _pref = False
    if _pref:
        g = _vsx_from_local_gcvs(ra_deg, dec_deg, radius_arcmin, verbose=False)
        if g is not None:
            if verbose:
                print(f"VSX: no local VSX copy - {len(g)} variables from the local GCVS list "
                      "(offline first; VizieR not asked).")
            return g

    vsx_stars = fetch_vsx_catalog(ra_deg, dec_deg, radius_arcmin, verbose)
    if not vsx_stars:
        # v4.46: VizieR switched off or not reachable -> local GCVS list (not cached as VSX)
        try:
            from python import local_catalogs as _lc
            from python import online as _online
            offline = not _lc.online_allowed() or not _online.available('vizier')
        except Exception:
            offline = True
        if offline:
            g = _vsx_from_local_gcvs(ra_deg, dec_deg, radius_arcmin, verbose)
            return g if g is not None else []
    
    if vsx_stars:
        with paths.atomic_open(cache_file, 'w', newline='', encoding='utf-8') as f:     # v5.29: atomic
            fieldnames = ['id', 'ra_deg', 'dec_deg', 'Type', 'max', 'min', 'Period']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for s in vsx_stars:
                row = {k: s.get(k, np.nan) for k in fieldnames}
                writer.writerow(row)
    return vsx_stars

def mark_variable_stars(star_list, center_ra, center_dec, radius_arcmin, verbose=True):
    """
    Cross-matches a list of stars against the VSX catalog and adds 'is_variable' flag.
    """
    if not star_list: return star_list
    
    vsx_stars = get_vsx_stars(center_ra, center_dec, radius_arcmin, verbose=verbose)
    if not vsx_stars:
        for s in star_list: s['is_variable'] = False
        return star_list
        
    vsx_coords = SkyCoord(ra=[s['ra_deg'] for s in vsx_stars]*u.deg, dec=[s['dec_deg'] for s in vsx_stars]*u.deg)
    
    # Handle different RA/Dec key formats (ra_deg vs RA_ICRS etc)
    ra_keys = ['ra_deg', 'RA_ICRS', '_RAJ2000', 'RAJ2000']
    dec_keys = ['dec_deg', 'DE_ICRS', '_DEJ2000', 'DEJ2000']
    
    ra_key = next((k for k in ra_keys if k in star_list[0]), 'ra_deg')
    dec_key = next((k for k in dec_keys if k in star_list[0]), 'dec_deg')
    
    try:
        star_coords = SkyCoord(ra=[float(s[ra_key]) for s in star_list]*u.deg, 
                               dec=[float(s[dec_key]) for s in star_list]*u.deg)
    except Exception:
        # Fallback if keys are missing or not floatable
        for s in star_list: s['is_variable'] = False
        return star_list
        
    idx, d2d, _ = star_coords.match_to_catalog_sky(vsx_coords)
    close = d2d.arcsec < 10.0   # Relaxed from 5.0 to 10.0 to handle boundary WCS distortions
    # (v5.26: one array comparison - d2d[i].arcsec per star took 0.1 ms each, 0.25 s per frame)
    for i, s in enumerate(star_list):
        is_close = bool(close[i])
        matched_vsx = vsx_stars[int(idx[i])]
        if is_close:
            s['vsx_name'] = matched_vsx['id']
        else:
            s['vsx_name'] = ""
        # AAVSO sometimes includes constant stars in VSX for reference. Don't flag them as variable.
        var_type = matched_vsx.get('Type', '')
        if is_close and 'CST' not in str(var_type or '').upper():
            s['is_variable'] = True
            s['var_type'] = var_type
        else:
            s['is_variable'] = False
    return star_list


_LAST_REF = {}      # v5.29: reference stars of the last match_and_calibrate call (see last_ref_stars)


def last_ref_stars(ref_catalog_file, center_ra, center_dec, radius_arcmin):
    """v5.29: the reference stars match_and_calibrate loaded for this catalogue / centre / radius, or None
    - the pipeline's shift analysis reuses them (it loaded and VSX-marked them a second time per frame)."""
    if _LAST_REF.get('key') == (ref_catalog_file, center_ra, center_dec, radius_arcmin):
        return _LAST_REF.get('stars')
    return None


def match_and_calibrate(results, ref_catalog_file, filter_name, tolerance_arcsec=2.0, 
                        default_zp=23.399, run_new_calibration=True, output_report=None,
                        center_ra=None, center_dec=None, snr_threshold=10.0,
                        print_to_console=True, header=None, radius_arcmin=15.0, band=None,
                        peak_limit=None, exclude_blended=True):
    """Zero point of a frame from the reference catalogue and calibrated magnitudes of all stars.

    results: list of star dicts from detection + aperture photometry (net_flux, ra/dec ...);
    the instrumental magnitude m_inst = -2.5 log10(net flux) and its error
    1.0857 / SNR (1.0857 = 2.5 / ln 10) are added here. Detected stars are matched to the
    catalogue (astropy match_to_catalog_sky, within tolerance_arcsec); stars with SNR <
    snr_threshold, saturated (peak_limit) or blended ones are left out. ZP_i = m_cat - m_inst;
    the frame zero point is the median after 3-sigma clipping, its error 1.2533 sigma / sqrt(N)
    (standard error of the median). Without matches default_zp is used.
    Catalogues: ATLAS-RefCat2 (Tonry et al. 2018, ApJ 867, 105), APASS DR9/DR10 (Henden et al.
    2016, VizieR II/336), Gaia DR3 (Vallenari et al. 2023, I/355), Landolt / Stetson standards
    (Landolt 1992 AJ 104, 340; Stetson 2000, PASP 112, 925), AAVSO VSP sequences.
    Returns (zero_point, zp_error) - (nan, nan) if no zero point could be determined; None when the
    default zero point is applied instead (run_new_calibration False, no catalogue stars or no usable
    matches) - the magnitudes in `results` then use default_zp. Callers use `res[0] if res else default`."""
    print("\n=================================================================")
    print("--- 4. Zero Point Calibration ---")
    print("=================================================================\n")
    
    # Calculate instrumental magnitudes
    for rs in results:
        net_flux = rs.get('net_flux', 0)
        if net_flux > 0:
            rs['mag_inst'] = -2.5 * np.log10(net_flux)
        else:
            rs['mag_inst'] = np.nan
            
    if not run_new_calibration:
        print(f"Skipping new calibration. Applying default Zero Point: {default_zp:.3f}")
        for rs in results:
            if 'mag_inst' in rs and not np.isnan(rs['mag_inst']):
                rs['mag_calibrated'] = rs['mag_inst'] + default_zp
                rs['mag_calibrated_err'] = rs.get('mag_inst_err', np.nan)
            else:
                rs['mag_calibrated'] = np.nan
                rs['mag_calibrated_err'] = np.nan
        return
    ref_stars = get_ref_stars(ref_catalog_file, center_ra, center_dec, radius_arcmin=radius_arcmin, verbose=print_to_console)
    _LAST_REF.clear()
    if ref_stars:
        _LAST_REF.update(key=(ref_catalog_file, center_ra, center_dec, radius_arcmin), stars=ref_stars)

    if not ref_stars:
        print(f"WARNING: No reference stars loaded. Applying default Zero Point: {default_zp:.3f}")
        for rs in results:
            if 'mag_inst' in rs and not np.isnan(rs['mag_inst']):
                rs['mag_calibrated'] = rs['mag_inst'] + default_zp
                rs['mag_calibrated_err'] = rs.get('mag_inst_err', np.nan)
            else:
                rs['mag_calibrated'] = np.nan
                rs['mag_calibrated_err'] = np.nan
        return
        
    # Exclude variable stars
    if center_ra is not None and center_dec is not None:
        # v5.29: get_ref_stars has already marked catalogue stars (same VSX cross-match) - not done twice
        if not all('is_variable' in s for s in ref_stars):
            mark_variable_stars(ref_stars, center_ra, center_dec, radius_arcmin, verbose=print_to_console)
        mark_variable_stars(results, center_ra, center_dec, radius_arcmin, verbose=False)
    else:
        for s in ref_stars: s['is_variable'] = False
        for s in results: s['is_variable'] = False
        
    valid_ref_stars = [s for s in ref_stars if not s.get('is_variable', False)]
    num_vars = len(ref_stars) - len(valid_ref_stars)
    if num_vars > 0:
        print(f"Excluded {num_vars} known variable stars from the reference calibration set.")
        
    # v4.15: band decided by the central filter classifier (was: 'B' in FILTER,
    # which treated e.g. "Bessell V" as B).
    if band not in ('U', 'B', 'V', 'R', 'I'):      # v5.3: U, R, I calibrated in their own band
        from python.filters import filter_band
        band = filter_band(filter_name)
    mag_key = BAND_KEYS.get(band, 'V_mag')
    # v5.3: only reference stars with a magnitude in this band (B may be missing, U exists
    # only in Landolt / standard-field lists, R/I not in every catalogue)
    n_all = len(valid_ref_stars)
    valid_ref_stars = [s for s in valid_ref_stars if np.isfinite(band_mag(s, band))]
    if len(valid_ref_stars) < n_all:
        print(f"{n_all - len(valid_ref_stars)} of {n_all} reference stars have no {band} magnitude in the catalogue.")
    if not valid_ref_stars:
        print(f"WARNING: the reference catalogue ({ref_catalog_file}) has no {band} magnitudes for this field "
              f"({'U: Landolt or a standard-field list needed' if band == 'U' else 'choose another catalogue'}). "
              f"Applying the default zero point {default_zp:.3f}.")
        for rs in results:
            ok_ = 'mag_inst' in rs and not np.isnan(rs['mag_inst'])
            rs['mag_calibrated'] = rs['mag_inst'] + default_zp if ok_ else np.nan
            rs['mag_calibrated_err'] = rs.get('mag_inst_err', np.nan) if ok_ else np.nan
        return
    
    # Identify Source
    source_name = ref_catalog_file
    if os.path.isfile(str(ref_catalog_file)):
        source_name = f"Local File ({os.path.basename(ref_catalog_file)})"
    else:
        source_name = f"Online VizieR ({ref_catalog_file})"
    
    print(f"Reference Catalog: {source_name}")
    print(f"Using {mag_key} from reference catalog for calibration.")
    print(f"SNR Threshold for calibration stars: {snr_threshold}")
    if peak_limit:
        print(f"Peak limit for calibration stars: {peak_limit:.0f} ADU (raw pixel value; protects against non-linearity)")
    
    ref_ra = [s['ra_deg'] for s in valid_ref_stars]
    ref_dec = [s['dec_deg'] for s in valid_ref_stars]
    ref_coords = SkyCoord(ra=ref_ra*u.deg, dec=ref_dec*u.deg)
    
    det_valid = []
    det_ra = []
    det_dec = []
    for rs in results:
        # NEW: Filter by SNR threshold AND saturation for calibration
        if 'ra_deg' in rs and 'dec_deg' in rs and rs['ra_deg'] != "" and not np.isnan(rs.get('mag_inst', np.nan)):
            # v4.16: also reject stars near non-linearity (peak_limit), stars whose
            # aperture is off the image and stars with a neighbour in the annulus
            peak = rs.get('peak_raw', rs.get('peak_adu', 0))
            too_bright = bool(peak_limit) and peak is not None and np.isfinite(peak) and peak > peak_limit
            if (rs.get('snr', 0) >= snr_threshold and not rs.get('saturated', False) and not too_bright
                    and not rs.get('edge', False) and not (exclude_blended and rs.get('blended', False))):
                det_valid.append(rs)
                det_ra.append(float(rs['ra_deg']))
                det_dec.append(float(rs['dec_deg']))
            
    if not det_valid:
        print(f"WARNING: No detected stars with SNR >= {snr_threshold} to match - no zero point.")
        for rs in results:
            rs['mag_calibrated'] = np.nan
            rs['mag_calibrated_err'] = np.nan
        return np.nan, np.nan        # v5.23: before None, and the caller reported the default ZP as used
        
    det_coords = SkyCoord(ra=det_ra*u.deg, dec=det_dec*u.deg)
    
    idx, d2d, _ = det_coords.match_to_catalog_sky(ref_coords)
    
    match_mask = d2d.arcsec < tolerance_arcsec
    # v5.23: one detection per reference star - the closest one (a double detection of one star
    # used to count twice in the zero point)
    for j in np.unique(idx[match_mask]):
        dup = np.where(match_mask & (idx == j))[0]
        if len(dup) > 1:
            match_mask[dup[np.argsort(d2d.arcsec[dup])[1:]]] = False
    matched_det = np.array(det_valid)[match_mask]
    
    if len(matched_det) == 0:
        print(f"WARNING: No matches found within {tolerance_arcsec} arcsec. Applying default Zero Point: {default_zp:.3f}")
        for rs in results:
            if 'mag_inst' in rs and not np.isnan(rs['mag_inst']):
                rs['mag_calibrated'] = rs['mag_inst'] + default_zp
                rs['mag_calibrated_err'] = rs.get('mag_inst_err', np.nan)
            else:
                rs['mag_calibrated'] = np.nan
                rs['mag_calibrated_err'] = np.nan
        return
        
    print(f"Found {len(matched_det)} matches with reference catalog.")
    

    report_lines = []
    report_lines.append("# Zero Point Calibration Report")
    report_lines.append(f"- **Source Catalogue**: {source_name}")
    report_lines.append(f"- **Calibration Filter**: {filter_name}")
    airmass_val = header.get('AIRMASS', 1.0) if header else 1.0
    report_lines.append(f"- **Airmass**: {airmass_val:.3f}\n")
    report_lines.append("| Match ID | Catalog RA/Dec (HMS/DMS) | V mag | B mag | B-V | Inst Mag | Zero Point |")
    report_lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    
    zps = []
    matched_ref_stars = [valid_ref_stars[i] for i in idx[match_mask]]
    
    # v5.29: coordinate texts of all matched stars in one call (was a SkyCoord per star)
    coord_strs = SkyCoord(ra=[r_['ra_deg'] for r_ in matched_ref_stars] * u.deg,
                          dec=[r_['dec_deg'] for r_ in matched_ref_stars] * u.deg).to_string(
        'hmsdms', sep=':', precision=2) if matched_ref_stars else []
    for i, det_rs in enumerate(matched_det):
        mag_inst = det_rs['mag_inst']
        ref_star = matched_ref_stars[i]
        mag_ref = ref_star[mag_key]
        zp = mag_ref - mag_inst
        zps.append(zp)
        coord_str = coord_strs[i]
        
        v_mag = ref_star.get('V_mag', np.nan)
        b_mag = ref_star.get('B_mag', np.nan)
        bv = b_mag - v_mag if not np.isnan(b_mag) and not np.isnan(v_mag) else np.nan
        
        # Add SNR info to the printout
        snr = det_rs.get('snr', 0)
        if print_to_console:
            print(f"  Match: {det_rs['id']} (SNR: {snr:.1f}) -> ZP: {zp:.3f} (Ref {mag_key}: {mag_ref:.3f}, Inst: {mag_inst:.3f})")
        
        report_lines.append(f"| {det_rs['id']} | {coord_str} | {v_mag:.3f} | {b_mag:.3f} | {bv:+.3f} | {mag_inst:.3f} | **{zp:.3f}** |")
        
    zps = np.array(zps)
    mean_zp, median_zp, std_zp = sigma_clipped_stats(zps, sigma=3.0, maxiters=5)
    # v4.16: uncertainty of the zero point itself = error of the (clipped) median,
    # 1.2533*sigma/sqrt(N). Previously the star-to-star scatter (std) was used as
    # the ZP error and added to every star (and was 0 for a single star).
    clipped = sigma_clip(zps, sigma=3.0, maxiters=5, masked=True)
    n_used = int(np.sum(~clipped.mask)) if np.ma.isMaskedArray(clipped) else len(zps)
    if n_used >= 2:
        zp_err = 1.2533 * std_zp / np.sqrt(n_used)
    else:
        zp_err = 0.05  # single calibration star: conservative floor
        print("WARNING: only one calibration star - ZP uncertainty set to 0.05 mag.")
    
    print(f"\nCalculated Zero Point: {median_zp:.3f} ± {zp_err:.4f} (median of {n_used} stars; star-to-star scatter {std_zp:.3f})")

    # v4.16: colour dependence of the zero point (diagnostic; NOT applied).
    colour_txt = None
    try:
        bvs = np.array([(rf.get('B_mag', np.nan) - rf.get('V_mag', np.nan)) for rf in matched_ref_stars], dtype=float)
        ok = np.isfinite(bvs) & np.isfinite(zps) & (~clipped.mask if np.ma.isMaskedArray(clipped) else True)
        if np.sum(ok) >= 10 and np.ptp(bvs[ok]) > 0.3:
            from scipy.stats import linregress
            x, y = bvs[ok], zps[ok]
            keep = np.ones(len(x), bool)
            for _ in range(5):
                lr = linregress(x[keep], y[keep])
                res = y - (lr.intercept + lr.slope * x)
                mad = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep])))
                new_keep = np.abs(res) < 3 * max(mad, 1e-4)
                if np.array_equal(new_keep, keep): break
                keep = new_keep
            bv_med = float(np.median(x[keep]))
            colour_txt = (f"ZP colour dependence: dZP/d(B-V) = {lr.slope:+.3f} ± {lr.stderr:.3f} mag/mag "
                          f"({int(keep.sum())} stars, median comparison B-V = {bv_med:.2f}). "
                          f"The pipeline magnitudes are NOT colour-transformed: for a star with colour (B-V)*, "
                          f"the transformed value would differ by about {lr.slope:+.3f} x ((B-V)* - {bv_med:.2f}).")
            print(colour_txt)
    except Exception as e:
        print(f"(Colour diagnostic skipped: {e})")
    
    report_lines.append("\n## Results")
    report_lines.append(f"- **Calculated Median Zero Point**: {median_zp:.3f} ± {zp_err:.4f} (error of the median, {n_used} stars)")
    report_lines.append(f"- **Star-to-star scatter (std)**: {std_zp:.3f}")
    report_lines.append("- **Calibrated magnitudes are untransformed** (no colour term applied).")
    if colour_txt:
        report_lines.append(f"- {colour_txt}")
    report_lines.append("")
    
    if output_report:
        with open(output_report, 'w', encoding='utf-8') as f:
            f.write('\n'.join(report_lines))
    
    for rs in results:
        if 'mag_inst' in rs and not np.isnan(rs['mag_inst']):
            rs['mag_calibrated'] = rs['mag_inst'] + median_zp
            mag_inst_err = rs.get('mag_inst_err', np.nan)
            if not np.isnan(mag_inst_err):
                rs['mag_calibrated_err'] = np.sqrt(mag_inst_err**2 + zp_err**2)
            else:
                rs['mag_calibrated_err'] = np.nan
        else:
            rs['mag_calibrated'] = np.nan
            rs['mag_calibrated_err'] = np.nan
            
    return median_zp, zp_err


def resolve_auid(auid, target_hint=None, verbose=True):
    """
    Resolves an AAVSO Unique Identifier (AUID) to coordinates.
    Prioritizes the VSP Photometry Table if a target star name is provided.
    """
    if verbose:
        print(f"Resolving AUID '{auid}' via AAVSO VSP...")
    
    try:
        import urllib.request
        import urllib.parse
        import re
        
        from python import online as _online
        # 1. Try VSP Photometry Table if we have a target hint
        if target_hint and _online.available('aavso'):
            if verbose: print(f"  Using target star hint: {target_hint}")
            # Clean target name for URL
            safe_target = urllib.parse.quote(target_hint)
            vsp_url = f"https://apps.aavso.org/vsp/photometry/?star={safe_target}&scale=D&orientation=ccd&type=photometry&fov=600&maglimit=20"
            req = urllib.request.Request(vsp_url, headers={'User-Agent': 'Mozilla/5.0'})
            
            try:
                with urllib.request.urlopen(req, timeout=15) as response:
                    html = response.read().decode('utf-8', errors='ignore')
                
                # Look for AUID followed by Coords: <td>AUID</td>\s*<td>.*?\[([\d.]+)&deg;\]</td>\s*<td>.*?\[([\d.]+)&deg;\]</td>
                # Example: <td>000-BJS-559</td>\s*<td>09:37:11.94 [144.29974365&deg;]</td>\s*<td>43:58:20.9 [43.97247314&deg;]</td>
                # v5.28: with sign - AUIDs south of the equator ([-12.3&deg;]) were not found
                pattern = rf'<td>{re.escape(auid)}</td>\s*<td>.*?\[([-+]?[\d.]+)&deg;\]</td>\s*<td>.*?\[([-+]?[\d.]+)&deg;\]</td>'
                match = re.search(pattern, html, re.DOTALL | re.IGNORECASE)
                
                if match:
                    ra_deg = float(match.group(1))
                    dec_deg = float(match.group(2))
                    
                    # Try to find the name/TYC label in the same row
                    # The name is usually in the last <td> before the next <tr>
                    row_end = html.find('</tr>', match.end())
                    row_snippet = html[match.end():row_end]
                    name_match = re.findall(r'<td>(.*?)</td>', row_snippet)
                    name = name_match[-1].strip() if name_match else auid
                    
                    if verbose:
                        print(f"  AUID {auid} found in {target_hint} chart as {name} at RA={ra_deg:.4f}, Dec={dec_deg:.4f}")
                    return {'ra': ra_deg, 'dec': dec_deg, 'name': name}
            except Exception as e:
                if verbose: print(f"  VSP Table lookup failed: {e}")
                _online.failed('aavso', e)

        # 2. Fallback: Try VizieR VSX catalog directly by Name
        if verbose: print("  Falling back to VizieR VSX name search...")
        from astroquery.vizier import Vizier
        v = Vizier(columns=['OID', 'Name', '_RAJ2000', '_DEJ2000'], row_limit=1, timeout=_online.TIMEOUT)
        try:
            if not _online.available('vizier'):
                return None
            _online.set_timeout()
            try:
                result = v.query_constraints(catalog='B/vsx/vsx', Name=auid)
            except Exception as e_:
                _online.failed('vizier', e_)
                raise
            if result and len(result) > 0:
                table = result[0]
                if len(table) > 0:
                    ra_deg = float(table['_RAJ2000'][0])
                    dec_deg = float(table['_DEJ2000'][0])
                    name = str(table['Name'][0])
                    if verbose:
                        print(f"  Found {name} in VSX VizieR at RA={ra_deg:.4f}, Dec={dec_deg:.4f}")
                    return {'ra': ra_deg, 'dec': dec_deg, 'name': name}
        except Exception as e:
            if verbose: print(f"  VizieR VSX lookup failed: {e}")
                
    except Exception as e:
        if verbose:
            print(f"AUID resolution failed: {e}")
    
    return None

def fetch_aavso_chart_stars(target_name, fov_arcmin=60.0, verbose=True):
    """
    Fetches the full list of comparison stars for a target from AAVSO VSP.
    Returns a list of dicts: {'auid', 'name', 'ra', 'dec', 'V_mag', 'B_mag', 'R_mag', 'I_mag',
    'V_err', 'B_err', 'R_err', 'I_err'} - R/I (Cousins Rc, Ic, v5.7.2) are None where the chart
    has no value.
    """
    if verbose:
        print(f"Fetching AAVSO comparison stars for {target_name} (FOV={fov_arcmin}')...")
    
    try:
        import urllib.request
        import re
        import numpy as np
        
        safe_target = urllib.parse.quote(target_name)
        # Use B=on to get explicit B magnitudes and use the user-defined FOV
        # v5.7.2: also Rc and Ic (Cousins) - columns 'Rc', 'Ic' of the photometry table
        vsp_url = f"https://apps.aavso.org/vsp/photometry/?star={safe_target}&scale=D&orientation=ccd&type=photometry&fov={fov_arcmin}&maglimit=16&B=on&Rc=on&Ic=on"
        req = urllib.request.Request(vsp_url, headers={'User-Agent': 'Mozilla/5.0'})
        
        with urllib.request.urlopen(req, timeout=15) as response:
            html = response.read().decode('utf-8', errors='ignore')
            
        # 1. Parse Headers to find column indices
        head_match = re.search(r'<thead>(.*?)</thead>', html, re.DOTALL)
        col_map = {'AUID': 0, 'RA': 1, 'Dec': 2, 'Label': 3, 'V': 4, 'B': -1, 'B-V': -1, 'Rc': -1, 'Ic': -1}
        if head_match:
            ths = re.findall(r'<th[^>]*>(.*?)</th>', head_match.group(1), re.DOTALL)
            ths = [re.sub(r'<.*?>', '', t).strip() for t in ths]
            for i, th in enumerate(ths):
                if 'AUID' in th: col_map['AUID'] = i
                elif 'RA' in th: col_map['RA'] = i
                elif 'Dec' in th: col_map['Dec'] = i
                elif th == 'V': col_map['V'] = i
                elif th == 'B': col_map['B'] = i
                elif 'B-V' in th: col_map['B-V'] = i
                elif th in ('Rc', 'R'): col_map['Rc'] = i
                elif th in ('Ic', 'I'): col_map['Ic'] = i

        def _mag_err(cell):
            """'9.872 (0.039)29' -> (9.872, 0.039); '&mdash;' / '' -> (None, None)."""
            m_ = re.match(r'\s*(-?\d+\.\d+)\s*(?:\((\d*\.?\d+)\))?', cell or '')
            if not m_:
                return None, None
            return float(m_.group(1)), (float(m_.group(2)) if m_.group(2) else None)

        stars = []
        rows = re.findall(r'<tbody>(.*?)</tbody>', html, re.DOTALL)
        if not rows: rows = [html] # Fallback
        
        row_list = re.findall(r'<tr>(.*?)</tr>', rows[0], re.DOTALL)
        
        for row in row_list:
            if '000-' not in row: continue
            
            try:
                # 1. Get all cell text contents
                tds = re.findall(r'<td[^>]*>(.*?)</td>', row, re.DOTALL)
                cells = [re.sub(r'<.*?>', '', t).strip() for t in tds]
                if len(cells) < 4: continue
                
                # 2. AUID and Coords
                auid = cells[col_map['AUID']]
                coord_matches = re.findall(r'\[([-\d.]+)&deg;\]', row)
                if len(coord_matches) < 2: continue
                ra = float(coord_matches[0])
                dec = float(coord_matches[1])
                
                # 3. Magnitudes (v5.23: NaN when the chart has no value; before, a missing V was
                # 0.0 and a missing B was set to V, so B light curves used V for such stars)
                v_mag = np.nan
                b_mag = np.nan
                
                # V Mag. v5.28: each cell parsed on its own (_num_or_nan); a '&mdash;' (no value) in V, B
                # or B-V used to raise in float() and drop the whole star, including its valid V
                v_idx = col_map.get('V', 4)
                if len(cells) > v_idx:
                    v_mag = _num_or_nan(cells[v_idx])
                
                # B or B-V Mag
                b_idx = col_map.get('B', -1)
                bv_idx = col_map.get('B-V', -1)
                
                if b_idx != -1 and len(cells) > b_idx and cells[b_idx]:
                    b_mag = _num_or_nan(cells[b_idx])
                elif bv_idx != -1 and len(cells) > bv_idx and cells[bv_idx]:
                    b_mag = v_mag + _num_or_nan(cells[bv_idx])
                if not (np.isfinite(v_mag) or np.isfinite(b_mag)):
                    continue
                

                # v5.7.2: Rc, Ic and the errors given by the chart
                def _cell(key):
                    i_ = col_map.get(key, -1)
                    return cells[i_] if i_ != -1 and len(cells) > i_ else ''
                _, v_err = _mag_err(_cell('V'))
                _, b_err = _mag_err(_cell('B'))
                r_mag, r_err = _mag_err(_cell('Rc'))
                i_mag, i_err = _mag_err(_cell('Ic'))
                
                # 4. Extract Name
                name = auid
                for c in reversed(cells):
                    if c and not re.match(r'[\d.\-\s()]+', c) and 'deg' not in c and '&' not in c and c != '—':
                        name = c
                        break
                
                stars.append({
                    'name': name,
                    'auid': auid,
                    'ra': ra,
                    'dec': dec,
                    'V_mag': round(v_mag, 3) if np.isfinite(v_mag) else np.nan,
                    'B_mag': round(b_mag, 3) if np.isfinite(b_mag) else np.nan,
                    'R_mag': r_mag, 'I_mag': i_mag,                        # v5.7.2 (Cousins Rc, Ic)
                    'V_err': v_err, 'B_err': b_err, 'R_err': r_err, 'I_err': i_err,
                })
            except Exception:
                continue
        
        if verbose:
            print(f"  Successfully retrieved {len(stars)} comparison stars for {target_name}.")
        return stars
        
    except Exception as e:
        if verbose:
            print(f"AAVSO Chart fetch failed: {e}")
    
    return []

