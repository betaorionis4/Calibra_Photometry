"""v5.34: run-level comparison-star check (python/ensemble_check.py) on synthetic ensembles."""
import numpy as np
from python.ensemble_check import check_run, apply_to_rows, report_lines


def _frames(cat_off, err, n=120, seed=1, zp_drift=0.3):
    """zv_if = true ZP_f - catalogue offset_i + noise; offset > 0 = catalogue too bright."""
    rng = np.random.default_rng(seed)
    zp = 20.0 + zp_drift * np.sin(np.linspace(0, 6, n))           # transparency / extinction
    fr = []
    for f in range(n):
        fr.append({k: (zp[f] - o + rng.normal(0, e), e) for k, (o, e) in enumerate(zip(cat_off, err))})
    return fr, zp


def test_inconsistent_faint_stars_left_out_for_whole_run():
    # 8 good stars (catalogue errors 0.02, true offsets 0.01 rms) + 3 faint stars 0.10-0.15 mag off
    rng = np.random.default_rng(5)
    off = list(rng.normal(0, 0.01, 8)) + [-0.10, -0.12, -0.15]
    err = [0.005] * 8 + [0.03, 0.035, 0.06]
    fr, zp = _frames(off, err)
    rep = check_run(fr, {k: 0.02 for k in range(11)})
    assert sorted(rep['excluded']) == [8, 9, 10]
    assert all(rep['stars'][k]['status'] == 'kept' for k in range(8))
    # zero points: the good stars' mean catalogue offset, no jumps (same stars in every frame)
    z = np.array([f_[0] for f_ in rep['frames']])
    assert abs(np.mean(z - zp) + np.mean(off[:8])) < 0.003
    assert np.std(z - zp) < 0.004
    assert all(len(f_[2]) == 8 for f_ in rep['frames'])


def test_consistent_ensemble_nothing_left_out():
    rng = np.random.default_rng(7)
    off = list(rng.normal(0, 0.015, 10))          # within catalogue errors of 0.02
    fr, _ = _frames(off, [0.01] * 10, seed=2)
    rep = check_run(fr, {k: 0.02 for k in range(10)})
    assert rep['excluded'] == [] and not rep['undecided']


def test_single_frame_outlier_only_in_that_frame():
    fr, zp = _frames([0.0] * 5, [0.01] * 5, n=50, seed=3)
    z_, e_ = fr[20][2]
    fr[20][2] = (z_ + 0.5, e_)                    # e.g. cosmic ray in star 2, frame 20
    rep = check_run(fr, {k: 0.02 for k in range(5)})
    assert rep['excluded'] == []
    assert rep['stars'][2]['n_transient'] == 1
    assert 2 not in rep['frames'][20][2] and len(rep['frames'][21][2]) == 5
    assert abs(rep['frames'][20][0] - zp[20]) < 0.02


def test_three_stars_two_agree_two_left_undecided():
    fr, _ = _frames([0.0, 0.01, -0.3], [0.01] * 3, seed=4)
    rep = check_run(fr, {k: 0.02 for k in range(3)})
    assert rep['excluded'] == [2]
    fr2, _ = _frames([0.0, -0.3], [0.01] * 2, seed=4)
    rep2 = check_run(fr2, {k: 0.02 for k in range(2)})
    assert rep2['excluded'] == [] and rep2['undecided']
    assert any('WARNING' in line for line in report_lines(rep2))


def test_default_catalogue_error_marked():
    fr, _ = _frames([0.0] * 4, [0.01] * 4, n=20)
    rep = check_run(fr, {0: 0.015})
    assert rep['stars'][1]['cat_err_default'] and not rep['stars'][0]['cat_err_default']
    assert any('assumed' in line for line in report_lines(rep))


def test_apply_to_rows_moves_magnitudes_with_zero_point():
    fr, _ = _frames([0.0, 0.0, 0.0, -0.2], [0.01] * 4, n=30, seed=6)
    rows = []
    for f in fr:
        zp_old = float(np.mean([v[0] for v in f.values()]))          # all four stars, as if unclipped
        rows.append({'mag': 12.0 + zp_old, 'check_mag': 13.0 + zp_old, 'zp_avg': zp_old, 'zp_err': 0.05,
                     'ref_mags': {3: 15.0}, '_zv': f, '_t_err': 0.01, 'n_ensemble': 4})
    rep = apply_to_rows(rows)
    assert rep['excluded'] == [3]
    for r, f in zip(rows, fr):
        zp_new = r['zp_avg']
        assert abs(r['mag'] - (12.0 + zp_new)) < 1e-9 and abs(r['check_mag'] - (13.0 + zp_new)) < 1e-9
        assert r['n_ensemble'] == 3
        assert abs(r['mag_err'] - np.hypot(0.01, r['zp_err'])) < 1e-12


def test_catalogue_offset_without_excluded_stars():
    from python.time_series import catalogue_offset
    recs = [{'role': 'ensemble', 'name': 'a', 'mag_used': 10.0, 'cat_band': 10.02},
            {'role': 'ensemble', 'name': 'b', 'mag_used': 11.0, 'cat_band': 11.04},
            {'role': 'ensemble', 'name': 'c', 'mag_used': 14.0, 'cat_band': 13.80},
            {'role': 'check', 'name': 'k', 'mag_used': 12.0, 'cat_band': 12.5}]
    off, n = catalogue_offset(recs, exclude=('c',))
    assert n == 2 and abs(off - 0.03) < 1e-9
    off_all, n_all = catalogue_offset(recs)
    assert n_all == 3 and abs(off_all - (0.02 + 0.04 - 0.20) / 3) < 1e-9


def test_saturation_rule_uses_measured_setup_limit(tmp_path, monkeypatch):
    from python import paths, instruments as ins
    from python.time_series import saturation_rule
    monkeypatch.setattr(paths, 'INSTRUMENTS_DIR', str(tmp_path))
    ins._LIN_CACHE.clear()
    st = ins.template('Test cam')
    st['instrument'].update({'camera': 'TestCam X', 'sensor_x': 1000, 'sensor_y': 800, 'binning': 1,
                             'focal_length_mm': 500.0, 'pixel_um': 4.0})
    ins.save(st)
    hdr = {'INSTRUME': 'TestCam X', 'NAXIS1': 1000, 'NAXIS2': 800, 'XBINNING': 1, 'FOCALLEN': 500.0, 'XPIXSZ': 4.0}
    v, txt, measured = saturation_rule(hdr)
    assert not measured and '0.95' in txt                                        # unmeasured: 0.95 x setting
    st['instrument'].update({'linear_limit_adu': 61000.0, 'linear_limit_source': 'test'})
    ins.save(st)                                                                   # clears the cache
    v, txt, measured = saturation_rule(hdr)
    assert measured and v == 61000.0 and 'Test cam' in txt
    v, txt, measured = saturation_rule(dict(hdr, SATURATE=60000))                  # header below: header wins
    assert v == 60000.0
    v, _, _ = saturation_rule(dict(hdr, STACKCNT=3), 'sum')
    assert v == 3 * 61000.0
    hdr2 = dict(hdr, XBINNING=2)                                                   # contradicting setup: no limit
    v, txt, measured = saturation_rule(hdr2)
    assert not measured
    ins._LIN_CACHE.clear()


def _star(img, x, y, peak, sigma, cap=None):
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    s = peak * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))
    img += s
    if cap is not None:
        np.minimum(img, cap, out=img)


def test_frame_plateaus_finds_only_flat_topped_stars():
    from python.saturation_level import frame_plateaus
    rng = np.random.default_rng(1)
    img = 1000.0 + rng.normal(0, 10, (200, 200))
    _star(img, 50.3, 60.7, 30000, 1.0)                 # bright, unsaturated, sharp
    _star(img, 120.0, 40.0, 25000, 6.0)                 # broad smooth peak (cluster core / defocus)
    _star(img, 150.5, 150.5, 9000, 0.7)                 # undersampled, centred on a pixel corner
    img[30, 170] = 34000.0                              # hot pixel at the ceiling
    assert frame_plateaus(img) == []
    sat = img.copy()
    _star(sat, 100.2, 100.6, 400000, 1.3)
    sat[sat > 34000.0] = 34000.0 * (1 + rng.normal(0, 0.001, (sat > 34000.0).sum()))   # flat top / flat field
    pl = frame_plateaus(sat)
    assert len(pl) == 1 and abs(pl[0][0] - 34000) < 200 and abs(pl[0][1] - 100) <= 2


def test_auto_limit_only_below_the_rule():
    from python.saturation_level import auto_limit
    lim, txt = auto_limit([36000.0, 34000.0, 35500.0], [59850.0, 59850.0])
    assert abs(lim - 0.95 * 34000.0) < 1e-6 and '34000' in txt
    assert auto_limit([68000.0], [59850.0]) == (None, '')      # saturates above the setting: no change
    assert auto_limit([], [59850.0]) == (None, '')


def test_auto_saturation_removes_stars_and_recomputes():
    from python.time_series import _apply_auto_saturation
    from python.ensemble_check import recompute_rows
    st = {'name': 'T'}
    rows = [{'mag': 12.0, 'mag_err': 0.01, 'check_mag': 13.0, 'zp_avg': 20.0, 'zp_err': 0.005, 'n_ensemble': 3,
             'ref_mags': {'a': 10.0, 'b': 11.0, 'c': 11.5}, '_t_err': 0.01,
             '_zv': {'a': (20.10, 0.005), 'b': (19.95, 0.005), 'c': (19.95, 0.005)},
             '_pk': {'a': 33500.0, 'b': 20000.0, 'c': 9000.0}},
            {'mag': 12.1, 'mag_err': 0.01, 'check_mag': 13.0, 'zp_avg': 19.95, 'zp_err': 0.005, 'n_ensemble': 2,
             'ref_mags': {}, '_t_err': 0.01, '_zv': {'b': (19.95, 0.005), 'c': (19.95, 0.005)},
             '_pk': {'b': 20000.0, 'c': 9000.0}}]
    assert _apply_auto_saturation(st, rows, 32300.0, 'test rule')
    assert st['sat_frames'] == {'a': 1} and 'a' not in rows[0]['_zv'] and rows[0]['_zv_changed']
    assert not rows[1].get('_zv_changed')
    recompute_rows([r for r in rows if r.get('_zv_changed')])
    r = rows[0]
    assert abs(r['zp_avg'] - 19.95) < 1e-9 and abs(r['mag'] - 11.95) < 1e-9 and r['n_ensemble'] == 2
    assert abs(r['check_mag'] - 12.95) < 1e-9
