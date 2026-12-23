import numpy as np


def test_two_band_single_comparison_keeps_instrumental_cmag(tmp_path):
    """v5.29: two-band AAVSO report with ONE comparison star - CMAG/KMAG are the instrumental
    magnitudes of the run (comp_inst / check_inst; they were dropped by two_band.solve -> 'na')."""
    from python import two_band as tb

    def write(path, band, times, mags):
        lines = ["# Calibra 5.29 light curve - X Cep - written now",
                 f"# target=X Cep, target_ra=1:00:00, target_dec=+70:00:00, filter={band}, mode=calibrated, "
                 "target_colour=0.0, transformation=NO, coefficient=0.0, chart=X1, reference_catalogue=ATLAS refcat2",
                 "# star_columns: role,name,...",
                 f"# star: ensemble,c1,1.0,70.0,{11.0 if band == 'V' else 10.5:.4f},AAVSO,0.5000,id,,,11.0,10.5,,local,0.1",
                 f"# star: check,k1,1.1,70.1,{12.0 if band == 'V' else 11.4:.4f},AAVSO,0.6000,id,,,12.0,11.4,,local,0.1",
                 "file,hjd,mag,mag_err,airmass,check_mag,comp_inst,check_inst"]
        for i, (t, m) in enumerate(zip(times, mags)):
            lines.append(f"f{i}.fts,{t},{m},0.01,1.3,12.0,-7.123,-6.456")
        path.write_text("\n".join(lines) + "\n")
        return str(path)

    t = 2461370.4 + np.arange(3)
    fV = write(tmp_path / "v.csv", 'V', t, [15.0, 15.1, 15.2])
    fR = write(tmp_path / "r.csv", 'R', t + 0.02, [14.5, 14.6, 14.7])
    res = tb.solve(tb.read_lc(fV), tb.read_lc(fR), T=(0.03, -0.1), window=0.5)
    rows = res['bands']['V']['rows']
    assert rows and all(abs(float(r['comp_inst']) + 7.123) < 1e-9 for r in rows)
    reps = tb.aavso_reports(res, str(tmp_path), 'X Cep', 'TEST', '5.29')
    data = [l.split(',') for l in open(reps['V']).read().splitlines() if not l.startswith('#')]
    assert data and all(x[7] == 'c1' and x[8] == '-7.123' for x in data), data[0]


def test_globular_both_fixed_uses_given_reddening():
    """v5.29: with E(B-V) AND [Fe/H] fixed the given E(B-V) is used (it was replaced by the RGB colour)."""
    from test_calibra import _synthetic_gc
    from python import globular_fit as gf
    stars, _ = _synthetic_gc()
    mask = np.ones(len(stars), bool)
    g = gf.fit_globular(stars, mask, E_fixed=0.20, feh_fixed=-1.8)
    assert g['mode'] == 'both' and abs(g['E_BV'] - 0.20) < 1e-9 and g['E_fixed'] and g['feh_fixed']
    assert abs(g['A_V'] - gf.R_V_HARRIS * 0.20) < 1e-9 and g['eE_BV'] == 0.0
    assert any('both fixed' in n for n in g['notes'])
    assert 'E(B-V) fixed too' in "\n".join(gf.gc_lines(g, 'test'))


def test_stack_counter_no_wrap():
    """v5.29: the per-pixel frame counter of the stack is not uint8 (wrapped at 256 frames)."""
    import inspect
    from python import cluster_cmd as cc
    src = inspect.getsource(cc.stack_detect)
    assert 'astype(np.uint8)' not in src
