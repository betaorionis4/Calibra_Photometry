"""
Calibra regression tests (v4.16).  Run from the Calibra folder with:

    python -m pytest tests -q

Only synthetic data are used (no internet, no GUI).
"""
import os
import sys
import csv
import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# v5.0: never touch the real user folder (~/Calibra) during tests
import tempfile
os.environ["CALIBRA_HOME"] = tempfile.mkdtemp(prefix="calibra_test_home_")
from python import paths


# ---------------------------------------------------------------- filters
from python.filters import classify_filter


@pytest.fixture(autouse=True)
def _fresh_user_dir(tmp_path):
    """v5.0: every test gets its own empty user folder (settings, cache, output)."""
    old = paths.USER_DIR
    paths.set_user_dir(tmp_path / "calibra_home", "test")
    yield
    paths.set_user_dir(old, "test")


@pytest.fixture(autouse=True)
def _reset_online_state():
    """v4.34: failed online services are remembered - start every test with a clean state."""
    from python import online
    online._DOWN.clear()
    yield
    online._DOWN.clear()

@pytest.mark.parametrize("filt,expected", [
    ("Vmag", "V"), ("Bmag", "B"), ("V", "V"), ("B", "B"), ("Bessell V", "V"), ("Baader V", "V"),
    ("SBIG V", "V"), ("Johnson-B", "B"), ("JohnsonV", "V"), ("Vmag_2", "V"),
    ("L", None), ("R", None), ("Master_L", None), ("", None),
])
def test_classify_filter(filt, expected):
    assert classify_filter(filt, "Vmag", "Bmag") == expected


# ---------------------------------------------------------------- noise model
from python.noise import effective_gain, flux_variance, stack_count

def test_effective_gain_average_stack():
    g, n = effective_gain(1.27, {'STACKCNT': 49}, 'average')
    assert n == 49 and g == pytest.approx(1.27 * 49)
    g2, _ = effective_gain(1.27, {'STACKCNT': 49}, 'sum')
    assert g2 == pytest.approx(1.27)
    assert stack_count({}) == 1

def test_flux_variance_uses_net_flux():
    # pure Poisson star, no sky noise
    assert flux_variance(10000, 50, 0.0, 500, 2.0) == pytest.approx(5000)
    # sky term: A s^2 (1 + A/n)
    assert flux_variance(0, 50, 3.0, 500, 2.0) == pytest.approx(50 * 9 * 1.1)

def test_aperture_errors_match_scatter():
    """Simulated star + sky: the quoted flux error must match the real scatter."""
    from python.aperture_phot import perform_aperture_photometry
    rng = np.random.default_rng(3)
    gain, sky, F = 2.0, 400.0, 20000.0
    yy, xx = np.mgrid[:61, :61]
    psf = np.exp(-((xx - 30) ** 2 + (yy - 30) ** 2) / (2 * 2.0 ** 2)); psf /= psf.sum()
    fluxes, errs = [], []
    for _ in range(200):
        img = rng.poisson((sky + F * psf) * gain) / gain
        res = [{'id': 'S', 'x': 31.0, 'y': 31.0}]
        perform_aperture_photometry(img, res, 6.0, 10.0, 16.0, print_table=False, gain=gain)
        fluxes.append(res[0]['net_flux']); errs.append(res[0]['flux_err'])
    ratio = np.std(fluxes) / np.median(errs)
    assert 0.85 < ratio < 1.15


# ---------------------------------------------------------------- differential photometry
from python.diff_photometry import compute_zero_points, compute_target_BV

def test_B_minus_V_consistent():
    Z = compute_zero_points(0.95, 0.10, -0.03, 0.35, 0.2, 11.0, 10.4, -12.0, -13.2, 1.1, 1.1)
    B, V, BV = compute_target_BV(-11.5, -12.3, 1.2, 1.2, 0.95, 0.10, -0.03, *Z, 0.35, 0.2)
    assert B - V == pytest.approx(BV, abs=1e-12)

def test_comparison_star_recovers_itself():
    Z = compute_zero_points(0.95, 0.10, -0.03, 0.35, 0.2, 11.0, 10.4, -12.0, -13.2, 1.1, 1.1)
    B, V, BV = compute_target_BV(-12.0, -13.2, 1.1, 1.1, 0.95, 0.10, -0.03, *Z, 0.35, 0.2)
    assert V == pytest.approx(10.4) and BV == pytest.approx(0.6)


# ---------------------------------------------------------------- colour fit
from python.color_calibration import perform_robust_fit

def test_robust_weighted_fit_recovers_slope():
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1.5, 300)
    y = 0.05 * x + 0.3 + rng.normal(0, 0.01, 300)
    y[:15] += 0.5   # outliers
    fit, keep, *_ = perform_robust_fit(x, y, sig=np.full(300, 0.01))
    assert fit.slope == pytest.approx(0.05, abs=0.005)
    assert keep[:15].sum() == 0


# ---------------------------------------------------------------- data mining alignment
def test_data_mining_partial_frame_alignment(tmp_path):
    from python import data_mining as dm
    dm.cross_match_vsx_suspects = lambda *a, **k: None
    dm.cross_match_deep_catalog = lambda *a, **k: None
    rng = np.random.default_rng(0)
    cat = [{'id': f'S{i}', 'ra_deg': 10 + i * 0.01, 'dec_deg': 20.0} for i in range(20)]
    tr = []
    for f in range(20):
        meas = {}
        for i, s in enumerate(cat):
            if f == 5 and i >= 10:
                continue
            m = -10 + 0.1 * i + rng.normal(0, 0.003) + (0.4 * np.sin(f / 3) if i == 15 else 0)
            meas[s['id']] = {'mag_inst': m, 'mag_err': 0.003, 'snr': 300, 'bkg_std': 5}
        tr.append({'measurements': meas, 'img_std': 5})
    stats, _ = dm.calibrate_and_analyze(tr, cat, str(tmp_path / "dm.csv"), ensemble_size=10)
    top = max(stats, key=lambda s: s['rms'])
    assert top['id'] == 'S15'


# ---------------------------------------------------------------- v4.17 speed code
from python.fastphot import fast_sky_stats, track_centroid

def test_fast_sky_stats_equals_astropy():
    from astropy.stats import sigma_clip
    rng = np.random.default_rng(5)
    for _ in range(100):
        x = rng.normal(500, 20, 400); x[:20] += rng.uniform(100, 3000, 20)
        g = sigma_clip(x, sigma=3, maxiters=5, masked=True).compressed()
        med, std, n = fast_sky_stats(x)
        assert med == pytest.approx(np.median(g)) and std == pytest.approx(g.std()) and n == g.size

def test_windowed_centroid_accuracy():
    rng = np.random.default_rng(2)
    errs = []
    for _ in range(100):
        tx, ty = 30 + rng.uniform(-1.5, 1.5), 30 + rng.uniform(-1.5, 1.5)
        yy, xx = np.mgrid[:61, :61]
        img = 500 + 20000 * np.exp(-((xx - tx) ** 2 + (yy - ty) ** 2) / (2 * 1.5 ** 2)) / (2 * np.pi * 1.5 ** 2)
        img = rng.poisson(img).astype(float)
        x, y, ok = track_centroid(img, tx + rng.uniform(-3, 3), ty + rng.uniform(-3, 3), max_shift=6, sigma_w=1.5)
        assert ok
        errs.append(np.hypot(x - tx, y - ty))
    assert np.sqrt(np.mean(np.square(errs))) < 0.05

def test_track_centroid_rejects_far_jump():
    yy, xx = np.mgrid[:61, :61]
    img = 500 + 50000 * np.exp(-((xx - 36) ** 2 + (yy - 30) ** 2) / 4.5)   # only a star 6 px away
    x, y, ok = track_centroid(img.astype(float), 30.0, 30.0, max_shift=4.0, sigma_w=1.5)
    assert not ok and (x, y) == (30.0, 30.0)

def test_data_mining_cache_roundtrip(tmp_path):
    from astropy.io import fits
    from astropy.wcs import WCS
    from python import data_mining as dm
    w = WCS(naxis=2); w.wcs.crpix = [50, 50]; w.wcs.cdelt = [-1.4/3600, 1.4/3600]; w.wcs.crval = [150, 30]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    yy, xx = np.mgrid[:100, :100]
    img = 300 + 20000 * np.exp(-((xx - 40) ** 2 + (yy - 55) ** 2) / 4.5) / (2 * np.pi * 2.25)
    fn = str(tmp_path / "f.fits"); fits.PrimaryHDU(img.astype(np.float32), header=w.to_header()).writeto(fn)
    c = w.pixel_to_world(40, 55)
    cat = [{'id': 'S0', 'ra_deg': float(c.ra.deg), 'dec_deg': float(c.dec.deg)}]
    kw = dict(saturation_limit=1e9, edge_buffer=15, use_cache=True, cache_dir=str(tmp_path / "cache"))
    r1, _ = dm.track_and_measure([fn], cat, 5, 8, 13, **kw)
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 1
    r2, _ = dm.track_and_measure([fn], cat, 5, 8, 13, **kw)
    assert r1[0]['measurements']['S0']['mag_inst'] == pytest.approx(r2[0]['measurements']['S0']['mag_inst'])
    r3, _ = dm.track_and_measure([fn], cat, 6, 8, 13, **kw)   # other aperture -> new measurement
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 2


# ---------------------------------------------------------------- field variables (v4.19)
import python.field_variables as fvm

def test_parse_target_list_formats(tmp_path):
    p = tmp_path / "list.txt"
    p.write_text("# comment\nAE UMa 09 36 53.2 +44 04 00\nOff field, 10.0, 10.0\n"
                 "RR Lyr, 19 25 27.9, +42 47 03.7\nV1 Her;19:25:27.9;+42:47:03.7\nOnlyName\n")
    t, probs = fvm.parse_target_list(str(p))
    assert [x['name'] for x in t] == ['AE UMa', 'Off field', 'RR Lyr', 'V1 Her', 'OnlyName']
    assert t[0]['ra'] == pytest.approx(144.22167, abs=1e-4) and t[0]['dec'] == pytest.approx(44.06667, abs=1e-4)
    assert t[1]['ra'] == 10.0 and t[2]['ra'] == pytest.approx(291.36625, abs=1e-4)
    assert t[4]['ra'] is None and not probs
    h = tmp_path / "h.csv"
    h.write_text("Name,RA,Dec,Type,Period\nAE UMa,09:36:53.2,+44:04:00,HADS,0.086\nbad,abc,def,,\n")
    t, probs = fvm.parse_target_list(str(h))
    assert len(t) == 1 and t[0]['period'] == pytest.approx(0.086) and t[0]['type'] == 'HADS' and len(probs) == 1
    fvm.save_target_list(str(tmp_path / "s.csv"), t)
    t2, _ = fvm.parse_target_list(str(tmp_path / "s.csv"))
    assert t2[0]['name'] == 'AE UMa' and t2[0]['ra'] == pytest.approx(t[0]['ra'], abs=1e-6)


def test_query_gcvs_simulated_and_filter():
    from astropy.table import Table
    class FakeViz:
        def __init__(self, **kw): pass
        def query_region(self, c, radius):
            t = Table({'GCVS': ['AE     UMa', 'BB  UMa', 'CC UMa'], 'VarType': ['DSCTC', 'EA', 'M'],
                       'magMax': [10.86, 12.0, 15.5], 'Min1': [11.51, 0.0, 17.0], 'Period': [0.086, 2.5, 300.0],
                       '_RAJ2000': [144.22, 144.5, 144.3], '_DEJ2000': [44.07, 44.2, 44.0]}, masked=True)
            t['Min1'].mask = [False, True, False]
            return [t]
    g = fvm.query_gcvs(144.3, 44.07, 30, vizier_cls=FakeViz)
    assert [s['name'] for s in g] == ['AE UMa', 'BB UMa', 'CC UMa'] and g[1]['min'] is None
    assert [s['name'] for s in fvm.filter_variables(g, faintest_max=14)] == ['AE UMa', 'BB UMa']
    assert [s['name'] for s in fvm.filter_variables(g, min_amplitude=0.3)] == ['AE UMa', 'CC UMa']
    assert [s['name'] for s in fvm.filter_variables(g, min_period=1, max_period=100)] == ['BB UMa']
    assert [s['name'] for s in fvm.filter_variables(g, type_filter='M SR')] == ['CC UMa']


def test_query_vsx_refreshes_incomplete_cache(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    os.makedirs(paths.CATALOG_CACHE_DIR)
    with open(os.path.join(paths.CATALOG_CACHE_DIR, "VSX_10.0000_20.0000_30.csv"), "w") as f:
        f.write("id,ra_deg,dec_deg\nX Cnc,10.01,20.01\n")      # old cache: no type/range/period
    fresh = [{'id': 'X Cnc', 'ra_deg': 10.01, 'dec_deg': 20.01, 'Type': 'SRB', 'max': 5.6, 'min': 7.5, 'Period': 195.0}]
    out = fvm.query_vsx(10.0, 20.0, 30, fetch=lambda *a, **k: fresh)
    assert out[0]['type'] == 'SRB' and out[0]['period'] == 195.0
    out2 = fvm.query_vsx(10.0, 20.0, 30, fetch=lambda *a, **k: [])   # now read from the new cache
    assert out2[0]['type'] == 'SRB'


def _star_field(tmp_path, n_frames=3, var_amp=0.3, shifts=None):
    """Synthetic frames with WCS: 30 constant stars + one variable (index 0).
    shifts: optional list of (dx, dy) pointing offsets [px] per frame (other nights)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    rng = np.random.default_rng(5)
    ny = nx = 300
    w = WCS(naxis=2); w.wcs.crpix = [150, 150]; w.wcs.cdelt = [-2.0/3600, 2.0/3600]; w.wcs.crval = [150, 30]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    xs = rng.uniform(30, 270, 31); ys = rng.uniform(30, 270, 31)
    mags = rng.uniform(11, 13.5, 31)
    yy, xx = np.mgrid[0:ny, 0:nx]
    files = []
    for k in range(n_frames):
        dx, dy = shifts[k] if shifts else (0.0, 0.0)
        img = np.full((ny, nx), 500.0)
        for i in range(31):
            m = mags[i] + (var_amp * np.sin(2 * np.pi * k / n_frames) if i == 0 else 0.0)
            flux = 10 ** (-0.4 * (m - 25.0))
            img += flux / (2 * np.pi * 2.0 ** 2) * np.exp(-((xx - xs[i] - dx) ** 2 + (yy - ys[i] - dy) ** 2) / (2 * 2.0 ** 2))
        img = rng.poisson(img).astype(np.float32)
        wk = w.deepcopy(); wk.wcs.crpix = [150 + dx, 150 + dy]
        h = wk.to_header(); h['DATE-OBS'] = (__import__('datetime').datetime(2026, 4, 13, 20) + __import__('datetime').timedelta(hours=k)).isoformat()   # v5.23: valid times (was T24:00 for k=4); h['EXPTIME'] = 60.0; h['FILTER'] = 'V'
        fn = str(tmp_path / f"f{k}.fts"); fits.PrimaryHDU(img, header=h).writeto(fn); files.append(fn)
    sky = w.pixel_to_world(xs, ys)
    cat = [{'id': f"S{i}", 'ra_deg': float(sky[i].ra.deg), 'dec_deg': float(sky[i].dec.deg),
            'V_mag': float(mags[i]), 'B_mag': float(mags[i]) + 0.6} for i in range(31)]
    return files, cat, w, (ny, nx)


def test_multi_target_light_curves(tmp_path):
    from python.time_series import run_multi_target_photometry, run_time_series_photometry
    files, cat, w, shape = _star_field(tmp_path)
    var = {'name': 'VAR', 'ra': cat[0]['ra_deg'], 'dec': cat[0]['dec_deg']}
    other = {'name': 'C5', 'ra': cat[5]['ra_deg'], 'dec': cat[5]['dec_deg']}
    targets = []
    for t in (var, other):
        comps, chk, tmag, tbv = fvm.choose_catalog_comparisons(t, cat, [var], w, shape, n_comp=4,
                                                                 radius_arcmin=10, blend_arcsec=10, edge_px=20)
        assert len(comps) == 4 and chk is not None and tbv == pytest.approx(0.6)
        assert all(c['name'] not in ('S0', t['name']) for c in comps)
        targets.append({'name': t['name'], 'ra': t['ra'], 'dec': t['dec'], 'ensemble': comps, 'check': chk,
                        'target_bv': tbv, 'lc_mode': 'calibrated'})
    targets.append(dict(targets[0], name='VAR raw', lc_mode='raw', ensemble=[], check=None))
    out = run_multi_target_photometry(files, targets, aperture_radius=6, annulus_inner=9, annulus_outer=14,
                                      gain=1.0, k_coeff=0.0, verbose=False)
    st_var = fvm.summarize_light_curve(out[0][0]); st_c = fvm.summarize_light_curve(out[1][0])
    assert st_var['n'] == 3 and st_c['n'] == 3
    assert st_var['p2p'] > 0.3 and st_c['std'] < 0.02
    assert out[1][0][0]['mag'] == pytest.approx(cat[5]['V_mag'], abs=0.03)
    assert out[2][0][0]['lc_mode'] == 'raw'
    # identical to the single-target function
    r1, _ = run_time_series_photometry(files, targets[0]['ra'], targets[0]['dec'], targets[0]['ensemble'],
                                       targets[0]['check'], targets[0]['target_bv'], 0.0, 0.0, 6, 9, 14,
                                       gain=1.0, k_coeff=0.0)
    assert [r['mag'] for r in r1] == [r['mag'] for r in out[0][0]]
    png = fvm.plot_overview([(t['name'], r) for t, (r, _) in zip(targets, out)], str(tmp_path / "ov.png"))
    assert os.path.exists(png)


def test_footprints_and_shifted_nights(tmp_path):
    """v4.20: pointing differs between nights - target off the image on one night,
    a comparison star missing on another: frames are skipped / the relative-flux
    ensemble is rescaled, so the light curve of a constant star stays flat."""
    from python.time_series import run_multi_target_photometry
    shifts = [(0, 0), (0, 0), (120, 0), (-100, 0), (-100, 0)]
    files, cat, w, shape = _star_field(tmp_path, n_frames=5, var_amp=0.0, shifts=shifts)
    fps = fvm.image_footprints(files)
    assert all(f[1] is not None for f in fps)
    ra = np.array([c['ra_deg'] for c in cat]); dec = np.array([c['dec_deg'] for c in cat])
    inside = fvm.in_footprints(ra, dec, fps, margin_px=20)
    assert inside.shape == (5, 31)
    # a star near the right edge: on the image in frames 0,1,3,4 but not in frame 2
    xs, ys = w.world_to_pixel_values(ra, dec)
    tgt = int(np.argmax(np.where((xs > 200) & (xs < 250), xs, -1)))
    assert not inside[2, tgt] and inside[0, tgt]
    # comparison stars: one of them off the image in frames 3/4 (left part of the field)
    comps = [c for k, c in enumerate(cat) if k != tgt and k != 0][:4]
    left = int(np.argmin(np.where(np.arange(31) != tgt, xs, 1e9)))
    if all(c['id'] != cat[left]['id'] for c in comps):
        comps = comps[:3] + [cat[left]]
    ens = [{'name': c['id'], 'ra': c['ra_deg'], 'dec': c['dec_deg'], 'mag_std': c['V_mag'], 'bv_std': 0.6} for c in comps]
    out = run_multi_target_photometry(files, [{'name': 'T', 'ra': ra[tgt], 'dec': dec[tgt], 'ensemble': ens,
                                               'check': None, 'target_bv': 0.6, 'lc_mode': 'relative'}],
                                      aperture_radius=6, annulus_inner=9, annulus_outer=14, verbose=False)
    res, msg = out[0]
    assert len(res) == 4                       # frame 2 skipped (target outside)
    f = np.array([r['flux'] for r in res])
    assert np.std(f) / np.mean(f) < 0.01       # flat although one comparison star is missing in 2 frames
    assert any(r.get('ens_complete') is False for r in res)
    # target off every image
    far = {'name': 'far', 'ra': 151.0, 'dec': 30.0, 'ensemble': [], 'check': None, 'lc_mode': 'raw'}
    r2, m2 = run_multi_target_photometry(files, [far], verbose=False)[0]
    assert r2 is None and 'outside' in m2
    # automatic comparison stars respect all footprints that contain the target
    comps2, chk, _, _ = fvm.choose_catalog_comparisons({'name': 'T', 'ra': ra[tgt], 'dec': dec[tgt]}, cat, (),
                                                        w, shape, n_comp=3, radius_arcmin=15, blend_arcsec=5,
                                                        edge_px=20, footprints=fps)
    t_in = fvm.in_footprints(ra[tgt], dec[tgt], fps, margin_px=10)
    cin = fvm.in_footprints(np.array([c['ra'] for c in comps2]), np.array([c['dec'] for c in comps2]),
                            [f for f, k in zip(fps, t_in) if k], margin_px=20)
    assert cin.all()


# ---------------------------------------------------------------- period analysis (v4.21)
import python.period_analysis as pam

def _multi_periodic(seed=1):
    rng = np.random.default_rng(seed)
    t = np.concatenate([2461144.35 + n + np.arange(0, 0.25, 5 / 1440) for n in (0, 1, 3, 7, 8)])
    y = (11.3 + 0.12 * np.sin(2 * np.pi * 11.6257 * (t - 2461144)) + 0.04 * np.sin(2 * np.pi * 2 * 11.6257 * (t - 2461144) + 1)
         + 0.03 * np.sin(2 * np.pi * 14.9 * (t - 2461144)) + rng.normal(0, 0.01, t.size))
    return t, y, np.full(t.size, 0.01)


def test_prewhitening_finds_main_and_secondary_frequency():
    t, y, e = _multi_periodic()
    fr = pam.frequency_grid(t)
    s = pam.data_summary(t)
    assert s['nights'] == 5 and s['nyquist'] == pytest.approx(144, rel=0.01)
    amp = pam.amplitude_spectrum(t, y, fr)
    f1 = pam.find_peak(fr, amp)
    assert f1 == pytest.approx(11.6257, abs=0.02)
    fit = pam.fit_frequencies(t, y, [f1], [2], e)
    f2 = pam.find_peak(fr, pam.amplitude_spectrum(t, fit['residuals'], fr), exclude=fit['freqs'], resolution=s['resolution'])
    fit = pam.fit_frequencies(t, y, fit['freqs'] + [f2], [2, 1], e)
    assert fit['freqs'][0] == pytest.approx(11.6257, abs=0.002) and fit['freqs'][1] == pytest.approx(14.9, abs=0.005)
    assert fit['components'][0][0][1] == pytest.approx(0.12, abs=0.006)
    assert fit['components'][0][1][1] == pytest.approx(0.04, abs=0.005)
    assert fit['components'][1][0][1] == pytest.approx(0.03, abs=0.005)
    assert fit['rms'] == pytest.approx(0.01, abs=0.002)
    snr, _ = pam.snr_all(t, fit, fr)
    assert min(snr) > 10
    assert np.allclose(pam.model_curve(fit, t), y - fit['residuals'])


def test_identify_alias_harmonic_and_window():
    assert pam.identify(23.2514, [11.6257], 0.1) == "2f1"
    assert "alias" in pam.identify(12.6257, [11.6257], 0.1)
    assert pam.identify(11.6257 + 14.9, [11.6257, 14.9], 0.1) == "f1+f2"
    t = np.concatenate([n + np.linspace(0, 0.25, 50) for n in range(6)])
    f = np.linspace(-3, 3, 6001)
    w = pam.spectral_window(t, f)
    assert w[3000] == pytest.approx(1.0)
    assert w[np.argmin(np.abs(f - 1.0))] > 0.7          # daily alias of single-site data


def test_pdm_and_bls_and_csv(tmp_path):
    t, y, e = _multi_periodic()
    fr = pam.frequency_grid(t, fmin=5, fmax=20, oversample=10)
    th = pam.pdm(t, y, fr)
    assert fr[np.argmin(th)] == pytest.approx(11.6257, abs=0.05)
    # eclipse (box) signal
    tt = np.linspace(0, 20, 3000); yy = np.where(((tt * 0.5) % 1.0) < 0.04, 0.5, 0.0) + 10
    p, _ = pam.bls(tt, yy, np.linspace(0.2, 1.5, 3000), magnitudes=True)     # eclipse = fainter = larger mag
    assert np.linspace(0.2, 1.5, 3000)[np.argmax(p)] == pytest.approx(0.5, abs=0.01)
    # reading Calibra and generic CSV files, combining with mean subtraction
    p1 = tmp_path / "a.csv"
    p1.write_text("file,hjd,mag,mag_err,flag,lc_mode\n" + "".join(
        f"x,{a},{b},0.01,{'OK' if i % 7 else 'SUSPECT'},calibrated\n" for i, (a, b) in enumerate(zip(t[:100], y[:100]))))
    p2 = tmp_path / "b.csv"
    p2.write_text("JD;V;err\n" + "".join(f"{a};{b + 0.3};0.01\n" for a, b in zip(t[100:], y[100:])))
    lc1, lc2 = pam.read_light_curve(str(p1)), pam.read_light_curve(str(p2))
    assert lc1['value_col'] == 'mag' and lc2['time_col'] == 'JD' and lc2['value_col'] == 'V'
    s1 = pam.extract_series(lc1); s2 = pam.extract_series(lc2, 'V')
    assert len(s1[0]) == 100 - 15 and pam.error_column(lc2['columns'], 'V') is None
    tc, yc, ec, idx = pam.combine_series([s1, s2], subtract_mean=True)
    assert abs(yc[idx == 0].mean()) < 1e-9 and abs(yc[idx == 1].mean()) < 1e-9 and ec is not None
    fit = pam.fit_frequencies(tc, yc, [11.6257], [1], ec)
    fit['snr'] = [20.0]; fit['notes'] = ['']
    pam.save_results(str(tmp_path / "r.csv"), fit, {'test': 1})
    assert "f1,1,11.62" in (tmp_path / "r.csv").read_text()


# ---------------------------------------------------------------- plate solving guess (v4.22)
import python.plate_solve as pls

def test_header_position_variants():
    from astropy.io import fits
    h = fits.Header(); h['OBJCTRA'] = '09 36 53.2'; h['OBJCTDEC'] = '+44 04 00'
    ra, dec = pls.header_position(h)
    assert ra == pytest.approx(144.2217, abs=1e-3) and dec == pytest.approx(44.0667, abs=1e-3)
    h = fits.Header(); h['RA'] = 144.2217; h['DEC'] = 44.0667
    assert pls.header_position(h) == pytest.approx((144.2217, 44.0667))
    h = fits.Header(); h['RA'] = '09:36:53.2'; h['DEC'] = '+44:04:00'
    assert pls.header_position(h)[0] == pytest.approx(144.2217, abs=1e-3)
    assert pls.header_position(fits.Header()) is None


def test_astap_command_with_guess(tmp_path, monkeypatch):
    from astropy.io import fits
    fn = tmp_path / "a.fits"; fits.PrimaryHDU(np.zeros((10, 10), np.uint16)).writeto(fn)
    calls = []
    class R:  # no solution produced
        stdout = ""; stderr = ""
    monkeypatch.setattr(pls.subprocess, "run", lambda cmd, **k: (calls.append(cmd), R())[1])
    monkeypatch.setattr(pls.time, "sleep", lambda s: None)
    assert pls.solve_with_astap(str(fn), "astap", 3.0, ra_hint_deg=144.2217, dec_hint_deg=44.0667, fov=1.2) is None
    c = calls[-1]
    assert c[c.index("-ra") + 1] == f"{144.2217 / 15:.6f}" and c[c.index("-spd") + 1] == f"{134.0667:.6f}"
    assert c[c.index("-r") + 1] == "3" and c[c.index("-fov") + 1] == "1.2000"
    pls.solve_with_astap(str(fn), "astap", 3.0)                       # no header position -> blind
    assert calls[-1][calls[-1].index("-r") + 1] == "180" and "-ra" not in calls[-1]
    n = len(calls)
    assert pls.solve_with_astap(str(fn), "astap", 3.0, allow_blind=False) is None
    assert len(calls) == n                                            # skipped, ASTAP not called


def test_solve_series_chains_solutions(tmp_path):
    from astropy.io import fits
    from astropy.wcs import WCS
    paths = []
    for k in range(4):
        fn = tmp_path / f"f{k}.fits"; fits.PrimaryHDU(np.zeros((100, 200), np.uint16)).writeto(fn); paths.append(str(fn))
    log = []
    def fake(p, ra_hint_deg=None, dec_hint_deg=None, **kw):
        log.append((os.path.basename(p), None if ra_hint_deg is None else round(ra_hint_deg, 3)))
        if os.path.basename(p) == "f2.fits" and ra_hint_deg is not None and ra_hint_deg > 100.5:
            return None          # the chained guess fails for f2 -> falls back to the user's guess
        if ra_hint_deg is None:
            return None          # no header, no blind
        w = WCS(naxis=2); w.wcs.ctype = ["RA---TAN", "DEC--TAN"]; w.wcs.crpix = [100.5, 50.5]
        w.wcs.cdelt = [-0.001, 0.001]; w.wcs.crval = [ra_hint_deg + 1.0, dec_hint_deg]   # pointing drifts by 1 deg
        return w
    res = pls.solve_series(paths, ra_hint_deg=100.0, dec_hint_deg=20.0, chain=True, solver=fake)
    assert [r is not None for r in res] == [True, True, True, True]
    assert log[0] == ("f0.fits", 100.0) and log[1] == ("f1.fits", 101.0)       # 2nd image guided by the 1st
    assert ("f2.fits", 102.0) in log and ("f2.fits", 100.0) in log            # fallback to the user's guess
    res2 = pls.solve_series(paths[:2], chain=False, solver=fake)
    assert res2 == [None, None]


# ---------------------------------------------------------------- v4.23
def test_parse_saaf_gcvs_export(tmp_path):
    p = tmp_path / "GCVS.csv"
    p.write_bytes(('"Var ID","Namn","Typ","RA","Dekl","Max","Min","Band","Epok","Period","Stig%","Sp Type","Nova"\r\n'
                   '"6301090","V1090 Per","DSCT","03 22 42.50","+39 06 34.6","11.600","12.300","CV","2455515.73900","0.1101054100","28","",""\r\n'
                   '"6301015","V1015 Per","RS","03 20 43.87","+39 23 48.2","11.800","(0.20)","*","","12.2800000000","","",""\r\n'
                   '"6301016","V1016 Per","SR","","","11.8","12.0","*","","","","",""\r\n').encode('latin-1'))
    t, probs = fvm.parse_target_list(str(p))
    assert [x['name'] for x in t] == ['V1090 Per', 'V1015 Per']
    assert t[0]['ra'] == pytest.approx(50.67708, abs=1e-4) and t[0]['dec'] == pytest.approx(39.10961, abs=1e-4)
    assert t[0]['type'] == 'DSCT' and t[0]['period'] == pytest.approx(0.11010541) and t[0]['epoch'] == pytest.approx(2455515.739)
    assert t[1]['min'] == pytest.approx(12.0) and t[1]['epoch'] is None        # amplitude in parentheses
    assert len(probs) == 1 and 'V1016 Per' in probs[0] and 'missing' in probs[0]


def test_parse_list_requires_ra_dec_and_reminds_name(tmp_path):
    p = tmp_path / "noradec.csv"
    p.write_text("Namn,Typ,Period\nX Per,M,300\n")
    with pytest.raises(ValueError) as e:
        fvm.parse_target_list(str(p))
    assert "RA and Dec" in str(e.value) and "name, RA and Dec" in str(e.value)
    p2 = tmp_path / "noname.csv"
    p2.write_text("RA,Dec,Type\n03 22 42.5,+39 06 34.6,DSCT\n")
    t, probs = fvm.parse_target_list(str(p2))
    assert t[0]['name'] == 'Star_1' and any('no name column' in x for x in probs)


def test_classify_band_luminance():
    from python.filters import classify_band
    for f in ('L', 'Lum', 'Luminance', 'Baader L', 'Lmag', 'UV/IR-cut'):
        assert classify_band(f, 'Vmag', 'Bmag', 'L') == 'L', f
    assert classify_band('Vmag') == 'V' and classify_band('Bmag') == 'B' and classify_band('Red') is None   # v5.3: 'R' is Cousins R
    assert classify_band('Clear', 'Vmag', 'Bmag', 'Clear') == 'L'          # user keyword
    assert classify_filter('L', 'Vmag', 'Bmag') is None                    # B/V-only function unchanged


def test_classify_band_ubvri():
    """v5.3: Johnson-Cousins U, R, I recognised; RGB ('Red', 'Blue') and Sloan filters are not."""
    from python.filters import classify_band
    cases = {"U": "U", "B": "B", "V": "V", "R": "R", "I": "I", "Rc": "R", "Ic": "I", "Johnson U": "U",
             "Bessell R": "R", "Baader I": "I", "Cousins Ic": "I", "BessellR": "R", "Lum": "L",
             "Red": None, "Green": None, "Blue": None, "Tri-Color Red": None, "Sloan r": None, "r'": None,
             "SR": None, "Sloan i": None, "Ha": None, "OIII": None, "Clear": None, "IR": None, "Grating": None}
    for name, want in cases.items():
        assert classify_band(name) == want, name
    assert classify_band("Uj", u_key="Uj") == "U" and classify_band("Astrodon-R", r_key="Astrodon") == "R"


def test_catalogue_ri_conversions():
    """v5.3: R, I from Gaia (Riello 2021), Pan-STARRS (Tonry 2012), Sloan (Lupton 2005), Landolt
    colours; band_mag() picks the band (L -> V)."""
    from python import calibration as cal
    R, I = cal.gaia_to_ri(12.0, 12.5, 11.7)             # BP-RP = 0.8
    c = 0.8
    assert abs(R - (12.0 - (-0.02275 + 0.3961 * c - 0.1243 * c ** 2 - 0.01396 * c ** 3 + 0.003775 * c ** 4))) < 1e-12
    assert abs(I - (12.0 - (0.01753 + 0.76 * c - 0.0991 * c ** 2))) < 1e-12
    assert 11.5 < R < 12.0 and 11.0 < I < R
    R2, I2 = cal.ps1_to_ri(12.6, 12.1, 11.9)
    assert abs(R2 - (12.1 - 0.137 - 0.108 * 0.5 - 0.029 * 0.25)) < 1e-12
    assert all(np.isnan(x) for x in cal.gaia_to_ri(np.nan, 1, 1) + cal.ps1_to_ri(1, None, 1) + cal.sdss_to_ri(np.nan, 1))
    rows = [{'name': '92 409', 'vmag': '10.627', 'b-v': '1.138', 'u-b': '1.136', 'v-r': '0.734', 'v-i': '1.361',
             '_ra': 13.8, '_dec': 0.9},
            {'name': 'blue', 'vmag': '12.000', 'b-v': '-0.200', 'u-b': '-1.100', 'v-r': '-0.100', 'v-i': '-0.250',
             '_ra': 13.81, '_dec': 0.9}]
    st = cal.stars_from_local_rows(rows, 'LANDOLT')
    assert abs(st[0]['U_mag'] - (10.627 + 1.138 + 1.136)) < 1e-9 and abs(st[0]['R_mag'] - (10.627 - 0.734)) < 1e-9
    assert abs(st[1]['U_mag'] - (11.8 - 1.1)) < 1e-9 and abs(st[1]['I_mag'] - 12.25) < 1e-9   # negative colours kept
    assert cal.band_mag(st[0], 'I') == st[0]['I_mag'] and cal.band_mag(st[0], 'L') == st[0]['V_mag']
    assert np.isnan(cal.band_mag({'V_mag': 10.0}, 'U'))


# ---------------------------------------------------------------- v4.24: fit quality, O-C
def _hads(t, dphase=None, f0=11.6257, f1=15.0314, a1=0.03):
    ph = f0 * (t - 2461144) + (0 if dphase is None else dphase)
    x = 2 * np.pi * ph
    y = 11.3 - (0.20 * np.sin(x) + 0.08 * np.sin(2 * x + 0.6) + 0.04 * np.sin(3 * x + 1.2) + 0.02 * np.sin(4 * x + 1.8))
    return y + a1 * np.sin(2 * np.pi * f1 * (t - 2461144))


def test_fit_quality_and_period_ratio():
    rng = np.random.default_rng(3)
    t = np.concatenate([2461144.35 + n + np.arange(0, 0.17, 2 / 1440) for n in (0, 1, 2, 5, 6, 9)])
    e = np.full(t.size, 0.008)
    y = _hads(t) + rng.normal(0, 0.008, t.size)
    q1 = pam.fit_quality(pam.fit_frequencies(t, y, [11.6257], [1], e), t, e)
    q4 = pam.fit_quality(pam.fit_frequencies(t, y, [11.6257], [4], e), t, e)
    fit = pam.fit_frequencies(t, y, [11.6257, 15.0314], [4, 1], e)
    q = pam.fit_quality(fit, t, e)
    assert q1['ratio'] > 5 and 1.5 < q4['ratio'] < q1['ratio'] and q['ratio'] == pytest.approx(1.0, abs=0.1)
    assert len(q['nights']) == 6 and q['night_scatter'] < 0.003
    assert "HADS" in pam.period_ratio_note(15.0314, 11.6257)
    assert "HADS" in pam.identify(15.0314, [11.6257], 0.1)
    assert pam.period_ratio_note(1.0, 3.0) == ""


def test_times_of_maximum_and_oc():
    rng = np.random.default_rng(4)
    e0 = 0.008
    # 20 nights over 190 d, slowly increasing period: phase lag = c*E^2 cycles
    t = np.concatenate([2461144.35 + n + np.arange(0, 0.17, 2 / 1440) for n in range(0, 200, 10)])
    E = (t - 2461144) * 11.6257
    lag = 2e-8 * E ** 2
    y = _hads(t - lag / 11.6257) + rng.normal(0, e0, t.size)
    e = np.full(t.size, e0)
    fit = pam.fit_frequencies(t, y, [11.6257, 15.0314], [4, 1], e)
    T0, P, sP = pam.ephemeris(fit, 0)
    assert P == pytest.approx(1 / 11.6257, rel=1e-4)
    mx = pam.times_of_maximum(t, y, fit, 0, e, magnitudes=True, method='template')
    assert len(mx) >= 30 and np.median([m['err'] for m in mx]) < 0.0005
    oc = pam.oc_analysis(mx, T0, P, quadratic=True)
    c_true = 2e-8 / 11.6257                       # O-C = c*E^2 (days)
    assert oc['coef'][2] == pytest.approx(c_true, rel=0.15)
    assert oc['dP_dE'] > 0 and oc['dP_dE'] / oc['dP_dE_err'] > 5
    # constant period: straight line, period recovered
    y2 = _hads(t) + rng.normal(0, e0, t.size)
    fit2 = pam.fit_frequencies(t, y2, [11.6257, 15.0314], [4, 1], e)
    T0, P, _ = pam.ephemeris(fit2, 0)
    oc2 = pam.oc_analysis(pam.times_of_maximum(t, y2, fit2, 0, e), T0, P)
    assert oc2['P_new'] == pytest.approx(1 / 11.6257, abs=3 * oc2['P_new_err'] + 1e-8)
    assert oc2['chi2_red'] < 2.5
    mxp = pam.times_of_maximum(t, y2, fit2, 0, e, method='poly')
    assert len(mxp) > 10


def test_harmonic_family():
    fit = {'freqs': [11.6257, 23.2514, 15.0314, 34.8771, 26.6571]}
    assert pam.harmonic_family(fit, 0) == [0, 1, 3]
    assert pam.harmonic_family(fit, 2) == [2]


# ---------------------------------------------------------------- v4.26: local catalogues
def _make_local_root(tmp_path):
    root = tmp_path / "catalogs"
    rng = np.random.default_rng(1)
    ra = 144.0 + rng.uniform(0.2, 0.8, 60); dec = 44.0 + rng.uniform(0.2, 0.8, 60)
    g = rng.uniform(11, 17.5, 60); r = g - rng.uniform(0.2, 0.9, 60)
    for sub, sel in (("00_m_16", r < 16), ("16_m_17", (r >= 16) & (r < 17)), ("17_m_18", r >= 17)):
        d = root / "ATLAS_refcat2" / sub; d.mkdir(parents=True)
        with open(d / "144+44.rc2", "w") as f:
            for k in np.where(sel)[0]:
                v = [0] * 44; v[0] = int(round(ra[k] * 1e8)); v[1] = int(round(dec[k] * 1e8))
                v[21] = int(round(g[k] * 1000)); v[25] = int(round(r[k] * 1000))
                f.write(",".join(map(str, v)) + "\n")
    (root / "ATLAS_refcat2" / "18_m_19").mkdir()
    (root / "ATLAS_refcat2" / "18_m_19" / "144+44.rc2").write_text("14450000000,4450000000" + ",0" * 19 + ",18500,0,0,0,18200\n")
    d = root / "gaia"; d.mkdir()
    with open(d / "extract.csv", "w") as f:
        f.write("# comment\nsource_id,ra,dec,b,phot_g_mean_mag,phot_bp_mean_mag,phot_rp_mean_mag\n")
        for k in range(60):
            f.write(f"{5000 + k},{ra[k]},{dec[k]},48.0,{g[k] - 0.3},{g[k] - 0.1},{g[k] - 0.8}\n")
    (root / "GCVS_selected.csv").write_text(
        '"Var ID","Namn","Typ","RA","Dekl","Max","Min","Band","Epok","Period"\n'
        '"1","AA Tst","M","09 37 12.0","+44 30 00","11.0","14.0","V","","300.0"\n'
        '"2","BB Tst","EA","03 22 42.5","+39 06 34","12.0","13.0","V","","2.0"\n')
    return root, ra, dec, g, r


def test_local_catalogs_detection_and_query(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from python import local_catalogs as lc
    from python import calibration as cal
    monkeypatch.setattr(lc, "_STATE", {'root': None, 'catalogs': {}, 'use_local': True, 'allow_online': True, 'loaded': True})
    root, ra, dec, g, r = _make_local_root(tmp_path)
    found = lc.set_root(str(root))
    assert set(found) >= {'ATLAS', 'GAIA_DR3', 'GCVS'} and found['ATLAS']['layout'] == 'tiles'
    assert os.path.exists(paths.LOCAL_CATALOGS_FILE)
    class NoViz:                                  # any online access fails the test
        def __init__(self, *a, **k): raise AssertionError("went online")
    monkeypatch.setattr(cal, "Vizier", NoViz)
    st = cal.fetch_online_catalog(144.5, 44.5, 30, "ATLAS refcat2", verbose=False)
    k = int(np.argmin(np.abs(np.array(ra) - st[0]['ra_deg'])))
    v_exp, _ = cal.atlas_to_vb(round(g[k], 3), round(r[k], 3))
    assert st[0]['V_mag'] == pytest.approx(v_exp, abs=1e-6)
    assert len(st) == sum(1 for kk in range(60) if cal.atlas_to_vb(g[kk], r[kk])[0] < 18)    # 18_m_19 ignored
    assert all(s['gaia_id'].startswith('Gaia 50') for s in st)                               # local Gaia cross-match
    gs = cal.fetch_online_catalog(144.5, 44.5, 30, "GAIA_DR3", verbose=False)
    assert len(gs) > 0 and gs[0]['cat_id'].startswith('Gaia ')
    assert lc.query("ATLAS", 10.0, 10.0, 10) is None            # not covered -> caller goes online
    gc = lc.gcvs_in_field(144.3, 44.3, 60)
    assert [t['name'] for t in gc] == ['AA Tst'] and gc[0]['period'] == 300.0
    from python.field_variables import query_field_variables
    assert [t['name'] for t in query_field_variables('GCVS', 144.3, 44.3, 60)] == ['AA Tst']
    lc.set_options(allow_online=False)
    assert cal.fetch_online_catalog(10, 10, 15, "ATLAS", verbose=False) == []


# ---------------------------------------------------------------- v4.27: master frames, calibration
def _cal_set(tmp_path, n_bias=5, n_flat=5, darks=False):
    from astropy.io import fits
    rng = np.random.default_rng(7)
    ny, nx = 64, 80
    yy, xx = np.mgrid[0:ny, 0:nx]
    bias = 500 + 20 * np.sin(xx / 7.0)                                  # fixed pattern
    flat_true = {'L': 1 - 0.3 * ((xx - 40) ** 2 + (yy - 32) ** 2) / 2600.0, 'Vmag': 1 - 0.2 * (xx / 80.0)}
    hot = np.zeros((ny, nx)); hot[10, 10] = 800.0                        # dark current hot pixel (per 60 s)
    def hdr(typ, filt=None, exp=0.001):
        h = fits.Header(); h['IMAGETYP'] = typ; h['XBINNING'] = 1; h['YBINNING'] = 1; h['GAIN'] = 100; h['OFFSET'] = 50
        h['EXPTIME'] = exp; h['CCD-TEMP'] = -10.0
        if filt: h['FILTER'] = filt
        return h
    def write(p, data, h):
        p.parent.mkdir(parents=True, exist_ok=True)
        fits.PrimaryHDU(np.clip(data, 0, 65535).astype(np.uint16), header=h).writeto(p)
    for k in range(n_bias):
        write(tmp_path / "calib" / "Bias" / f"b{k}.fits", bias + rng.normal(0, 5, (ny, nx)), hdr('Bias Frame'))
    for filt in ('L', 'Vmag'):
        for k in range(n_flat):
            write(tmp_path / "calib" / f"Flats_{filt}" / f"f{k}.fits",
                  bias + 20000 * (1 + 0.1 * k) * flat_true[filt] + rng.normal(0, 50, (ny, nx)), hdr('Flat Field', filt, 2.0))
    if darks:
        for k in range(5):
            write(tmp_path / "calib" / "Darks" / f"d{k}.fits", bias + hot + rng.normal(0, 5, (ny, nx)), hdr('Dark Frame', None, 60.0))
    star = 3000 * np.exp(-((xx - 50) ** 2 + (yy - 20) ** 2) / 8.0) + 300
    light = bias + hot + star * flat_true['L'] + rng.normal(0, 3, (ny, nx))
    lp = tmp_path / "lights" / "light1.fits"
    write(lp, light, hdr('Light Frame', 'Lum', 60.0))
    return str(tmp_path / "calib"), str(lp), bias, flat_true, star, hot


def test_build_masters_and_reuse(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from python import master_frames as mf
    folder, lp, bias, flat_true, star, hot = _cal_set(tmp_path)
    res = mf.build_masters(folder, log=lambda *a: None)
    names = sorted(os.path.basename(r['path']) for r in res)
    assert names == ['master_bias_80x64_bin1_g100_o50.fits', 'master_flat_L_80x64_bin1_g100_o50.fits',
                     'master_flat_Vmag_80x64_bin1_g100_o50.fits']        # v5.22.1: filter name, not band
    assert all(r['status'] == 'built' for r in res)
    from astropy.io import fits
    # memmap=False: a memory-mapped master cannot be overwritten on Windows (WinError 32)
    mb = fits.getdata(os.path.join(folder, 'Bias', names[0]), memmap=False)
    assert np.abs(mb - bias).max() < 12                                   # 5 frames, noise 5
    mfl = fits.getdata(os.path.join(folder, 'Flats_L', names[1]), memmap=False)
    ref = flat_true['L'] / np.median(flat_true['L'])
    assert np.abs(mfl - ref).max() < 0.01 and fits.getheader(os.path.join(folder, 'Flats_L', names[1]))['NCOMBINE'] == 5
    res2 = mf.build_masters(folder, log=lambda *a: None)
    assert all(r['status'] == 'reused' for r in res2)
    import shutil
    shutil.copy(os.path.join(folder, 'Bias', 'b0.fits'), os.path.join(folder, 'Bias', 'b5.fits'))
    res3 = {os.path.basename(r['path']): r['status'] for r in mf.build_masters(folder, log=lambda *a: None)}
    assert res3['master_bias_80x64_bin1_g100_o50.fits'] == 'built'


def test_calibration_on_the_fly_and_files(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from python import master_frames as mf
    from astropy.io import fits
    folder, lp, bias, flat_true, star, hot = _cal_set(tmp_path, darks=True)
    mf.build_masters(folder, log=lambda *a: None)
    monkeypatch.setattr(mf, "_STATE", dict(mf._STATE, loaded=True))
    mf.configure(save=False, on_the_fly=False, folder=folder, mode='auto', use_darks=False, sat_limit=63000)
    raw = fits.getdata(lp).astype(float); h = fits.getheader(lp)
    d, done = mf.apply_on_the_fly(raw, h, lp)
    assert done is False and d is raw and mf.state_tag() == ''
    mf.configure(save=False, on_the_fly=True)
    d, done = mf.apply_on_the_fly(raw, h, lp)
    fm = float(np.median(flat_true['L']))                               # flats are normalised to median 1
    assert done and abs(np.median(d) - 300 * fm) < 5                    # flat sky after bias + flat
    assert np.std(d[30:40, 0:20]) < 10                                  # vignetting removed
    assert abs(d[10, 10] - 300 * fm) > 400                              # hot pixel left without darks
    assert mf.state_tag().startswith('cal')
    mf.configure(save=False, use_darks=True)
    d2, _ = mf.apply_on_the_fly(raw, h, lp)
    assert abs(d2[10, 10] - 300 * fm) < 30                              # dark removes the hot pixel
    peak = d2[20, 50] - 300 * fm
    assert peak == pytest.approx(3000 * fm, rel=0.03)                   # flat-field corrected star
    out, msg = mf.calibrate_to_file(lp)
    assert out and os.path.basename(out) == 'cal_light1.fits' and 'calibrated' in out
    assert fits.getheader(out)['FLATFILE'].startswith('master_flat_L')
    out2, msg2 = mf.calibrate_to_file(lp)
    assert 'reused' in msg2
    d3, done3 = mf.apply_on_the_fly(fits.getdata(out), fits.getheader(out), out)
    assert done3 is False                                               # already calibrated
    h2 = h.copy(); h2['FILTER'] = 'R'
    d4, done4 = mf.apply_on_the_fly(raw, h2, lp)
    assert done4 is False                                               # no flat for R -> raw, warning
    assert mf.frame_type({'IMAGETYP': 'Flat Field'}) == 'FLAT' and mf.frame_type({'IMAGETYP': 'Dark Frame'}) == 'DARK'
    assert mf.frame_type({}, '/x/FlatDarks/fd1.fits') == 'DARKFLAT'
    assert mf.skip_reason({'PEDESTAL': 0}) == ''                        # raw MaxIm frames have PEDESTAL


def test_catalog_overview_tool(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'tools'))
    import catalog_overview as co
    root, *_ = _make_local_root(tmp_path)
    (root / "ATLAS_refcat2" / "00_m_16" / "010-45.rc2").write_text("1000000000,-4450000000" + ",0" * 19 + ",12000,0,0,0,11500\n")
    (root / "gaia" / "south.csv").write_text("source_id,ra,dec,phot_g_mean_mag\n1,10,-50,12\n")
    assert co.main([str(root), '--report', 'ov.csv', '--reduce', str(tmp_path / 'red')]) == 0
    # Windows: the report has native paths ('\'); one backslash, not two (v5.0.1)
    rows = {r['file'].replace('\\', '/'): r['verdict'] for r in csv.DictReader(open('ov.csv'))}
    assert rows['ATLAS_refcat2/00_m_16/010-45.rc2'].startswith('DELETE: all Dec')
    assert rows['ATLAS_refcat2/18_m_19/144+44.rc2'].startswith('DELETE: all fainter')
    assert rows['ATLAS_refcat2/00_m_16/144+44.rc2'] == 'keep'
    assert rows['gaia/south.csv'].startswith('DELETE') and rows['gaia/extract.csv'] == 'keep'
    assert (tmp_path / 'red' / 'gaia' / 'extract.csv').exists() and not (tmp_path / 'red' / 'gaia' / 'south.csv').exists()
    assert (root / "gaia" / "south.csv").exists()                         # nothing deleted


def test_master_frames_from_type_folders(tmp_path, monkeypatch):
    """v4.29: one folder per type - names and IMAGETYP do not matter, masters written there,
    flats bias-corrected once, a rebuilt bias forces new flats, a 'Light' header in the bias folder
    is used as bias with a warning (v4.33)."""
    monkeypatch.chdir(tmp_path)
    from python import master_frames as mf
    from astropy.io import fits
    rng = np.random.default_rng(3)
    ny, nx = 48, 60
    yy, xx = np.mgrid[0:ny, 0:nx]
    bias = 500 + 0.5 * xx
    flat_true = 1 - 0.25 * ((xx - 30) ** 2 + (yy - 24) ** 2) / 1500.0
    def write(p, data, **kw):
        p.parent.mkdir(parents=True, exist_ok=True)
        h = fits.Header(); h['XBINNING'] = 1; h['YBINNING'] = 1
        for k, v in kw.items():
            h[k] = v
        fits.PrimaryHDU(np.clip(data, 0, 65535).astype(np.uint16), header=h).writeto(p)
    for k in range(5):                                       # no IMAGETYP, meaningless names
        write(tmp_path / "B1" / f"IMG_{k:04d}.fits", bias + rng.normal(0, 4, (ny, nx)), EXPTIME=0.001)
    write(tmp_path / "B1" / "IMG_9999.fits", bias + rng.normal(0, 4, (ny, nx)), IMAGETYP='Light Frame',
          EXPTIME=0.001)                                     # bias with a wrong header: used, with a warning
    for k in range(4):                                       # filter in header
        write(tmp_path / "F1" / f"x{k}.fit", bias + 25000 * flat_true + rng.normal(0, 40, (ny, nx)), EXPTIME=2.0, FILTER='V')
    for k in range(4):                                       # filter only in the name
        write(tmp_path / "F1" / f"flat_B_{k}.fit", bias + 15000 * flat_true + rng.normal(0, 40, (ny, nx)), EXPTIME=3.0)
    logs = []
    res = mf.build_masters(bias_folder=str(tmp_path / "B1"), flat_folder=str(tmp_path / "F1"), log=logs.append)
    names = sorted(os.path.basename(r['path']) for r in res)
    assert names == ['master_bias_60x48_bin1_gx_ox.fits', 'master_flat_B_60x48_bin1_gx_ox.fits',
                     'master_flat_V_60x48_bin1_gx_ox.fits']
    assert any('IMG_9999' in m and 'WARNING' in m and 'used as bias' in m for m in logs)
    assert (tmp_path / "B1" / names[0]).exists() and (tmp_path / "F1" / names[2]).exists()
    # memmap=False: a memory-mapped master cannot be overwritten on Windows (WinError 32)
    mb = fits.getdata(tmp_path / "B1" / names[0], memmap=False)
    assert np.abs(mb - bias).max() < 10 and fits.getheader(tmp_path / "B1" / names[0])['NCOMBINE'] == 6
    fv = fits.getdata(tmp_path / "F1" / names[2], memmap=False)
    assert np.abs(fv - flat_true / np.median(flat_true)).max() < 0.01  # bias removed before normalising
    assert fits.getheader(tmp_path / "F1" / names[2])['FLATCORR'].startswith('master_bias')
    # light: bias subtracted once, divided by the normalised flat -> flat sky
    write(tmp_path / "L" / "l1.fits", bias + 400 * flat_true + rng.normal(0, 2, (ny, nx)), EXPTIME=30.0, FILTER='V',
          IMAGETYP='Light Frame')
    monkeypatch.setattr(mf, "_STATE", dict(mf._STATE, loaded=True))
    mf.configure(save=False, on_the_fly=True, folder='', bias_folder=str(tmp_path / "B1"),
                 flat_folder=str(tmp_path / "F1"), dark_folder='', mode='auto', use_darks=False)
    lp = str(tmp_path / "L" / "l1.fits")
    d, done = mf.apply_on_the_fly(fits.getdata(lp).astype(float), fits.getheader(lp), lp)
    assert done
    level = 400 * np.median(flat_true)
    assert abs(np.median(d) - level) < 3 and np.std(d) < 6            # no residual vignetting / bias pattern
    # second run: everything reused; a changed bias set rebuilds the bias AND the flats
    assert all(r['status'] == 'reused' for r in mf.build_masters(bias_folder=str(tmp_path / "B1"),
                                                                  flat_folder=str(tmp_path / "F1"), log=lambda *a: None))
    write(tmp_path / "B1" / "IMG_0005.fits", bias + rng.normal(0, 4, (ny, nx)), EXPTIME=0.001)
    st = {os.path.basename(r['path']): r['status'] for r in mf.build_masters(
        bias_folder=str(tmp_path / "B1"), flat_folder=str(tmp_path / "F1"), log=lambda *a: None)}
    assert set(st.values()) == {'built'}


def test_name_lookup_local_gcvs(tmp_path, monkeypatch):
    """v4.30: names are looked up in the local GCVS list first (no internet needed)."""
    monkeypatch.chdir(tmp_path)
    from python import local_catalogs as lc, names
    from astropy.coordinates import SkyCoord
    monkeypatch.setattr(lc, "_STATE", {'root': None, 'catalogs': {}, 'use_local': True, 'allow_online': True, 'loaded': True})
    root, *_ = _make_local_root(tmp_path)
    with open(root / "GCVS_selected.csv", "a") as f:
        f.write('"3","HU Aqr","AM","21 07 58.2","-05 17 40","14.6","18.5","V","",""\n')
    lc.set_root(str(root))
    def no_net(*a, **k):
        raise AssertionError("went online")
    monkeypatch.setattr(SkyCoord, "from_name", staticmethod(no_net))
    for nm in ("HU Aqr", "hu aqr", "HU  AQR", "HU_Aqr"):
        c = names.from_name(nm)
        assert c.ra.deg == pytest.approx(316.99250, abs=1e-4) and c.dec.deg == pytest.approx(-5.29444, abs=1e-4)
    assert names.LAST_SOURCE['source'] == 'local GCVS list'
    t = lc.gcvs_lookup("bb tst")
    assert t['type'] == 'EA' and t['source'] == 'GCVS (local)'
    assert lc.name_key("V 1500 Cyg") == lc.name_key("V1500 Cyg")
    with pytest.raises(AssertionError):                 # unknown name -> online (SIMBAD)
        names.from_name("SS Cyg")
    with pytest.raises(ValueError):                     # v4.34: SIMBAD failed -> skipped for a while
        names.from_name("SS Cyg")
    from python import online
    online.ok('simbad')
    lc._STATE['allow_online'] = False
    with pytest.raises(ValueError):                     # online switched off -> clear message
        names.from_name("SS Cyg")
    lc._STATE['allow_online'] = True
    lc._STATE['use_local'] = False                      # local copies off -> straight to SIMBAD
    with pytest.raises(AssertionError):
        names.from_name("HU Aqr")
    from python import field_variables as fv
    lc._STATE['use_local'] = True
    tg = [{'name': 'HU Aqr', 'ra': None, 'dec': None}]
    assert fv.resolve_missing_coordinates(tg) == [] and tg[0]['ra'] == pytest.approx(316.9925, abs=1e-4)


APASS_DR10_SAMPLE = (
    'radeg,raerr("),decdeg,decerr("),Johnson_V (V),Verr,Vnobs,Johnson_B (B),Berr,Bnobs,Sloan_u (SU),SUerr,SUnobs,'
    'Sloan_g (SG),SGerr,SGnobs,Sloan_r (SR),SRerr,SRnobs,Sloan_i (SI),SIerr,SInobs,Sloan_z (SZ),SZerr,SZnobs,'
    'PanSTARRS_Y (Y),Yerr,Ynobs\n'
    '316.966311,0.367,-5.29276,0.13,NA,NA,0,NA,NA,0,NA,NA,0,17.906,0.153,1,16.621,0.137,1,NA,NA,0,NA,NA,0,NA,NA,0\n'
    '316.967633,0.258,-5.3209,0.171,13.69,0.06,42,14.368,0.068,42,NA,NA,0,14,0.04,42,13.487,0.108,42,13.258,0.163,42,13.301,0.066,3,NA,NA,0\n'
    '316.982072,0.49,-5.271034,0.408,15.133,0.113,41,15.719,0.144,41,NA,NA,0,15.387,0.07,42,14.924,0.156,42,14.666,0.259,21,NA,NA,0,NA,NA,0\n')


def test_apass_dr10_download_files(tmp_path, monkeypatch):
    """v4.31: CSV files from archive.aavso.org/download-apass-data (APASS DR10): column names
    'Johnson_V (V)', 'NA' for missing values, overlapping downloads without duplicates,
    recognised by content also in a folder without 'apass' in its name."""
    monkeypatch.chdir(tmp_path)
    from python import local_catalogs as lc, calibration as cal
    monkeypatch.setattr(lc, "_STATE", {'root': None, 'catalogs': {}, 'use_local': True, 'allow_online': True, 'loaded': True})
    d = tmp_path / "cat" / "dr10_downloads"; d.mkdir(parents=True)
    (d / "apass_316.9925_-5.29444444444444_0.05_20_none.csv").write_text(APASS_DR10_SAMPLE)
    (d / "apass_316.99_-5.30_0.10_20_none.csv").write_text(APASS_DR10_SAMPLE)          # overlapping box
    found = lc.set_root(str(tmp_path / "cat"))
    assert found['APASS']['layout'] == 'table'
    rows = lc.query("APASS", 316.975, -5.29, 3.0)
    assert len(rows) == 3                                                           # no duplicates
    st = cal.stars_from_local_rows(rows, "APASS")
    assert len(st) == 2 and {round(s['V_mag'], 3) for s in st} == {13.69, 15.133}   # 'NA' row skipped
    assert next(s for s in st if abs(s['V_mag'] - 13.69) < 1e-6)['B_mag'] == pytest.approx(14.368)
    assert lc._norm_col('Johnson_V (V)') == 'johnson_v' and lc._norm_col('ra(deg)') == 'ra'


def test_apass_dr10_download_and_auto(tmp_path, monkeypatch):
    """v4.32: APASS DR10 download (server answer simulated), reuse, automatic download for a
    missing field in fetch_online_catalog, pause after a failure, fields from images."""
    monkeypatch.chdir(tmp_path)
    from python import local_catalogs as lc, calibration as cal, apass_dr10 as ad
    monkeypatch.setattr(lc, "_STATE", {'root': None, 'catalogs': {}, 'use_local': True, 'allow_online': True,
                                       'apass_auto': False, 'loaded': True})
    (tmp_path / "cat").mkdir()
    lc.set_root(str(tmp_path / "cat"))
    calls = []
    def fake_post(params, timeout):
        calls.append(params)
        return APASS_DR10_SAMPLE.encode(), 'attachment;filename=apass_316.9925_-5.29_0.2_20_none.csv'
    monkeypatch.setattr(ad, "_http_post", fake_post)
    assert ad.sexagesimal(316.9925, -5.294444) == ('21:07:58.20', '-05:17:40.0')
    path, n, msg = ad.download_field(316.975, -5.29, 0.2, log=lambda *a: None)
    assert n == 3 and os.path.basename(path) == 'apass_316.9925_-5.29_0.2_20_none.csv'
    assert os.path.dirname(path) == os.path.join(str(tmp_path / "cat"), "APASS")
    assert calls[0]['outtype'] == '1' and calls[0]['radius'] == '0.2' and calls[0]['ra'].startswith('21:07:54')
    assert lc.get_config()['catalogs']['APASS']['layout'] == 'table'
    assert ad.download_field(316.975, -5.29, 0.1, log=lambda *a: None)[1] is None and len(calls) == 1   # reused
    class NoViz:
        def __init__(self, *a, **k): raise AssertionError("went to VizieR")
    monkeypatch.setattr(cal, "Vizier", NoViz)
    st = cal.fetch_online_catalog(316.975, -5.29, 3, "APASS DR9", verbose=False)
    assert len(st) == 2                                                     # from the downloaded file
    # automatic: a field that is not local is downloaded once
    def post2(params, timeout):
        calls.append(params)
        return APASS_DR10_SAMPLE.replace('316.9', '100.9').replace(',-5.', ',+20.').encode(), ''
    monkeypatch.setattr(ad, "_http_post", post2)
    monkeypatch.setattr(ad, "MIN_INTERVAL", 0.0)
    lc.set_options(apass_auto=True)
    st2 = cal.fetch_online_catalog(100.975, 20.29, 3, "APASS DR9", verbose=False)
    assert len(calls) == 2 and len(st2) == 2 and st2[0]['dec_deg'] > 20
    assert ad.radius_for_field(3) == ad.MIN_RADIUS and ad.radius_for_field(60) == 1.2
    # failure (server answers HTML) -> no further automatic tries for a while
    monkeypatch.setattr(ad, "_http_post", lambda p, t: (calls.append(p) or (b"<html>Error</html>", '')))
    assert ad.auto_download(200.0, 10.0, 10, log=lambda *a: None) is False
    assert ad.auto_download(201.0, 10.0, 10, log=lambda *a: None) is False and len(calls) == 3
    with pytest.raises(RuntimeError):
        ad.download_field(202.0, 10.0, 0.2, log=lambda *a: None)
    # fields from plate-solved images: two pointings -> two fields
    from astropy.io import fits
    from astropy.wcs import WCS
    def img(name, ra, dec):
        w = WCS(naxis=2); w.wcs.crpix = [50.5, 40.5]; w.wcs.crval = [ra, dec]
        w.wcs.cdelt = [-0.005, 0.005]; w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        p = tmp_path / name
        fits.PrimaryHDU(np.zeros((80, 100), np.float32), header=w.to_header()).writeto(p)
        return str(p)
    paths = [img('a1.fits', 150.0, 30.0), img('a2.fits', 150.02, 30.01), img('b.fits', 155.0, 30.0)]
    fits.PrimaryHDU(np.zeros((10, 10), np.float32)).writeto(tmp_path / 'nowcs.fits')
    fields, no_wcs = ad.fields_from_images(paths + [str(tmp_path / 'nowcs.fits')])
    assert len(fields) == 2 and no_wcs == [str(tmp_path / 'nowcs.fits')]
    f1 = next(f for f in fields if f[3] == 2)
    assert f1[0] == pytest.approx(150.01, abs=0.01) and ad.MIN_RADIUS <= f1[2] < 0.5


def test_online_service_pause(tmp_path, monkeypatch):
    """v4.34: after a failed VizieR request further requests are skipped (no long timeouts)."""
    monkeypatch.chdir(tmp_path)
    from python import online, calibration as cal, local_catalogs as lc
    monkeypatch.setattr(lc, "_STATE", {'root': None, 'catalogs': {}, 'use_local': True, 'allow_online': True,
                                       'apass_auto': False, 'loaded': True})
    n = {'calls': 0}
    class DeadViz:
        def __init__(self, *a, **k): pass
        def query_region(self, *a, **k):
            n['calls'] += 1
            raise ConnectionError("timed out")
    monkeypatch.setattr(cal, "Vizier", DeadViz)
    assert cal.fetch_online_catalog(10.0, 20.0, 5, "ATLAS refcat2", verbose=False) == []
    assert not online.available('vizier') and n['calls'] == 1
    assert cal.fetch_online_catalog(11.0, 20.0, 5, "ATLAS refcat2", verbose=False) == []
    assert cal.fetch_vsx_catalog(11.0, 20.0, 5, verbose=False) == []
    assert n['calls'] == 1                                   # skipped, no second timeout
    monkeypatch.setattr(online, "PAUSE", 0.0)
    assert online.available('vizier')                        # pause over -> tried again


def test_offline_first_catalogues(tmp_path, monkeypatch):
    """v4.46: offline first - chosen catalogue's local copy, then cache, then the local
    ATLAS-RefCat2 copy as substitute, VizieR only after that; old online caches no longer
    hide the local copy; Gaia IDs not fetched online; VSX falls back to the local GCVS list."""
    import shutil
    monkeypatch.chdir(tmp_path)
    from python import local_catalogs as lc, calibration as cal, online
    import astroquery.vizier as aqv
    monkeypatch.setattr(lc, "_STATE", {'root': None, 'catalogs': {}, 'use_local': True, 'allow_online': True,
                                       'apass_auto': False, 'loaded': True})
    monkeypatch.setattr(online, "_DOWN", {}); monkeypatch.setattr(online, "_FAILS", {})
    root, ra, dec, g, r = _make_local_root(tmp_path)
    shutil.rmtree(root / "gaia")                                   # RefCat2 + GCVS list only (Stephan's case)
    found = lc.set_root(str(root))
    assert 'GAIA_DR3' not in found and 'ATLAS' in found and lc.prefer_offline()
    n = {'viz': 0}
    class CountViz:
        def __init__(self, *a, **k): pass
        def query_region(self, *a, **k):
            n['viz'] += 1
            raise ConnectionError("VizieR down")
    monkeypatch.setattr(cal, "Vizier", CountViz); monkeypatch.setattr(aqv, "Vizier", CountViz)
    n_ref = sum(1 for kk in range(60) if cal.atlas_to_vb(g[kk], r[kk])[0] < 18)
    for name in ("GAIA_DR3", "APASS DR9", "Landolt Standard Star Catalogue"):
        st = cal.fetch_online_catalog(144.5, 44.5, 30, name, verbose=False)
        assert len(st) == n_ref and st[0]['cat_source'].startswith("local ATLAS copy instead of")
        assert st[0]['cat_id'].startswith("ATLAS") and st[0]['gaia_id'] == ''
    assert n['viz'] == 0                                           # no online query at all (also no Gaia IDs)
    rows, used = lc.query_best("GAIA_DR3", 144.5, 44.5, 10)
    assert used == 'ATLAS' and rows
    assert lc.query_best("GAIA_DR3", 10.0, 10.0, 10) == (None, None)
    # an old online cache file of the same catalogue no longer wins over the local copy
    os.makedirs(paths.CATALOG_CACHE_DIR, exist_ok=True)
    cal.save_to_cache([{'id': 'x', 'cat_id': 'OLD', 'ra_deg': 144.5, 'dec_deg': 44.5, 'V_mag': 9.0, 'B_mag': 9.5}],
                      144.5, 44.5, 30, "ATLAS REFCAT2", verbose=False)
    st = cal.get_ref_stars("ATLAS refcat2", 144.5, 44.5, radius_arcmin=30, verbose=False)
    assert len(st) == n_ref and all(s['cat_id'] != 'OLD' for s in st)
    # ...but a cached (online) result of the chosen catalogue comes before the substitute
    cal.save_to_cache([{'id': 'y', 'cat_id': 'APASS 1', 'ra_deg': 144.5, 'dec_deg': 44.5, 'V_mag': 12.0, 'B_mag': 12.5}],
                      144.5, 44.5, 30, "APASS DR9", verbose=False)
    st = cal.fetch_online_catalog(144.5, 44.5, 30, "APASS DR9", verbose=False)
    assert [s['cat_id'] for s in st] == ['APASS 1'] and st[0]['cat_source'].startswith("cache")
    # option off: VizieR first, the local substitute only as last resort
    lc.set_options(prefer_offline=False)
    assert not lc.prefer_offline()
    st = cal.fetch_online_catalog(144.6, 44.6, 20, "GAIA_DR3", verbose=False)
    assert n['viz'] >= 1 and st and st[0]['cat_source'].startswith("local ATLAS")
    lc.set_options(prefer_offline=True)
    # not covered locally, online off -> nothing (and no query)
    lc.set_options(allow_online=False)
    k0 = n['viz']
    assert cal.fetch_online_catalog(10.0, 10.0, 10, "GAIA_DR3", verbose=False) == [] and n['viz'] == k0
    # VSX: no local copy and VizieR off -> variables of the local GCVS list
    vs = cal.get_vsx_stars(144.3, 44.3, 60, verbose=False)
    assert [v['id'] for v in vs] == ['AA Tst'] and vs[0]['Type'] == 'M' and vs[0]['Period'] == 300.0
    assert not any(f.startswith("VSX_") for f in os.listdir(paths.CATALOG_CACHE_DIR))   # not cached as VSX
    marked = cal.mark_variable_stars([{'ra_deg': 144.3, 'dec_deg': 44.5}], 144.3, 44.3, 60, verbose=False)
    assert marked[0]['is_variable'] and marked[0]['vsx_name'] == 'AA Tst'
    # online back-off: the pause grows with repeated failures
    online.ok('vizier')
    online.failed('vizier', 'x'); p1 = online.pause('vizier')
    online._DOWN.pop('vizier'); online.failed('vizier', 'x'); p2 = online.pause('vizier')
    for _ in range(5):
        online.failed('vizier', 'x')
    assert p1 == online.PAUSE and p2 == 2 * online.PAUSE and online.pause('vizier') == online.PAUSE_MAX
    online.ok('vizier')
    assert online.available('vizier') and online.pause('vizier') == online.PAUSE


def test_unreadable_local_catalogue_and_vsx_gcvs_first(tmp_path, monkeypatch):
    """v5.0.1: a local table catalogue that cannot be read (Cartes du Ciel binary Gaia,
    'CDCSTAR1' .dat files) is marked once and then skipped (before: every look-up re-checked
    all files, ~30 s); with 'prefer local catalogues' VSX comes from the local GCVS list
    without asking VizieR, even when online queries are allowed."""
    import shutil, json
    monkeypatch.chdir(tmp_path)
    from python import local_catalogs as lc, calibration as cal, online
    import astroquery.vizier as aqv
    monkeypatch.setattr(lc, "_STATE", {'root': None, 'catalogs': {}, 'use_local': True, 'allow_online': True,
                                       'apass_auto': False, 'loaded': True})
    monkeypatch.setattr(online, "_DOWN", {}); monkeypatch.setattr(online, "_FAILS", {})
    root, ra, dec, g, r = _make_local_root(tmp_path)
    shutil.rmtree(root / "gaia")
    gd = root / "Gaia DR3" / "gaia" / "gaia1"; (gd / "n0000").mkdir(parents=True)
    (gd / "gaia.hdr").write_bytes(bytes(2) + b"CDCSTAR1GaiaGaia DR3" + bytes(200))
    for k in range(3):
        (gd / "n0000" / f"gaia00{k}.dat").write_bytes(bytes(range(256)) * 4)
    found = lc.set_root(str(root))
    assert 'GAIA_DR3' in found and lc.has_local("GAIA_DR3")
    n = {'viz': 0}
    class CountViz:
        def __init__(self, *a, **k): pass
        def query_region(self, *a, **k):
            n['viz'] += 1
            raise ConnectionError("VizieR down")
    monkeypatch.setattr(cal, "Vizier", CountViz); monkeypatch.setattr(aqv, "Vizier", CountViz)
    assert lc.query("GAIA_DR3", 144.5, 44.5, 20) is None              # not readable -> not local
    assert lc.get_config()['catalogs']['GAIA_DR3'].get('unreadable') and not lc.has_local("GAIA_DR3")
    saved = json.load(open(paths.LOCAL_CATALOGS_FILE, encoding='utf-8'))
    assert saved['catalogs']['GAIA_DR3']['unreadable'] is True        # remembered for the next start
    assert any("NOT READABLE" in line for line in lc.summary_lines())
    called = []
    monkeypatch.setattr(lc, "_table_index", lambda *a, **k: called.append(1) or {})
    assert lc.query("GAIA_DR3", 144.5, 44.5, 20) is None and not called   # skipped without checking files
    st = cal.fetch_online_catalog(144.5, 44.5, 30, "GAIA_DR3", verbose=False)
    assert st and st[0]['cat_source'].startswith("local ATLAS copy instead of") and n['viz'] == 0
    lc.set_root(str(root))                                            # rescan clears the mark
    assert not lc.get_config()['catalogs']['GAIA_DR3'].get('unreadable')
    # VSX: online allowed and VizieR "available", but the local GCVS list comes first
    assert lc.online_allowed() and online.available('vizier')
    fetched = []
    monkeypatch.setattr(cal, "fetch_vsx_catalog", lambda *a, **k: fetched.append(1) or [])
    vs = cal.get_vsx_stars(144.3, 44.3, 60, verbose=False)
    assert [v['id'] for v in vs] == ['AA Tst'] and not fetched
    lc.set_options(prefer_offline=False)                              # option off: VizieR (VSX) first
    cal.get_vsx_stars(144.3, 44.3, 60, verbose=False)
    assert fetched


def test_aavso_sequences_store(tmp_path, monkeypatch):
    """v4.35: AAVSO sequences stored per variable, names matched loosely, cross-match kept."""
    monkeypatch.chdir(tmp_path)
    from python import aavso_sequences as aseq
    stars = [{'auid': '000-AAA-001', 'name': '120', 'ra': 316.9, 'dec': -5.3, 'V_mag': 12.0, 'B_mag': 12.6,
              'cat_v': 12.01, 'cat_b': float('nan'), 'cat_match': True}]
    p = aseq.save("HU Aqr", stars, 30.0, "ATLAS refcat2")
    assert os.path.basename(p) == "huaqr.json"
    d = aseq.load("hu  aqr")
    assert d and d['stars'][0]['auid'] == '000-AAA-001' and d['fov_arcmin'] == 30.0 and d['catalog'] == "ATLAS refcat2"
    assert np.isnan(d['stars'][0]['cat_b']) and aseq.age_days(d) < 0.01
    assert aseq.load("SS Cyg") is None
    d['stars'][0]['cat_v'] = 12.5
    aseq.update_crossmatch("HU_Aqr", d['stars'], "APASS DR9")
    d2 = aseq.load("HU Aqr")
    assert d2['catalog'] == "APASS DR9" and d2['stars'][0]['cat_v'] == 12.5 and d2['fetched'] == d['fetched']
    assert [t for t, *_ in aseq.list_stored()] == ["HU Aqr"]


def test_instrument_setups(tmp_path, monkeypatch):
    """v4.36: instrument setups - store/load, settings snapshot, site/filter sync, derived
    pixel scale and field, values from a FITS header, recognising frames of a setup."""
    monkeypatch.chdir(tmp_path)
    from python import instruments as ins
    from astropy.io import fits
    s = ins.template("Refractor 102")
    s['instrument'].update(focal_length_mm=714.0, aperture_mm=102.0, pixel_um=3.76, sensor_x=6248, sensor_y=4176,
                           camera='ZWO ASI6200MM Pro', telescope='TS 102 APO')
    s['site'].update(name='Uppsala', lat=59.86, lon=17.64)
    s['filters']['V']['fits_name'] = 'Vmag'; s['filters']['V']['nina_position'] = 6
    ins.snapshot(s, {'ccd_gain': 0.25, 'saturation_limit': 60000.0, 'ts_lat': 59.8, 'not_a_setup_key': 1,
                     'filter_b_keyword': 'Bmag'}, sync_descriptive=False)
    ins.save(s)
    d = ins.derived(s)
    assert d['pixel_scale'] == pytest.approx(1.086, abs=0.002) and d['fov_x_deg'] == pytest.approx(1.885, abs=0.005)
    assert d['focal_ratio'] == pytest.approx(7.0, abs=0.01)
    s2 = ins.load("Refractor 102")
    assert s2['settings'] == {'ccd_gain': 0.25, 'saturation_limit': 60000.0, 'ts_lat': 59.8, 'filter_b_keyword': 'Bmag'}
    v = ins.values_to_apply(s2)
    assert v['ts_lat'] == 59.86 and v['ts_lon'] == 17.64 and v['filter_v_keyword'] == 'Vmag' and v['ccd_gain'] == 0.25
    ins.snapshot(s2, {'ts_lat': 59.85, 'filter_v_keyword': 'V'})          # edits in the Settings tab
    assert s2['site']['lat'] == 59.85 and s2['filters']['V']['fits_name'] == 'V'
    assert "1.09\"/px" in ins.summary(s) and "Uppsala" in ins.summary(s)
    # a second setup and frames from it
    m = ins.template("MWT"); m['instrument'].update(focal_length_mm=2900.0, sensor_x=4096, sensor_y=4096, pixel_um=9.0)
    ins.save(m)
    assert ins.list_names() == ["MWT", "Refractor 102"]
    h = fits.Header()
    h['NAXIS'] = 2; h['NAXIS1'] = 3124; h['NAXIS2'] = 2088; h['XBINNING'] = 2; h['XPIXSZ'] = 7.52
    h['FOCALLEN'] = 714; h['INSTRUME'] = 'ZWO ASI6200MM Pro'; h['SITELAT'] = '59 51 36'; h['FILTER'] = 'Vmag'
    fh = ins.from_header(h)
    assert fh['instrument']['sensor_x'] == 6248 and fh['instrument']['pixel_um'] == pytest.approx(3.76)
    assert fh['site']['lat'] == pytest.approx(59.86, abs=0.001) and fh['filter'] == 'Vmag'
    assert ins.best_match(h)[0] == "Refractor 102"
    assert ins.match_score(ins.load("MWT"), h) < 0
    new = ins.template("Vespera 2")
    filled = ins.fill_from_header(new, h)
    assert new['instrument']['focal_length_mm'] == 714 and 'instrument.camera' in filled
    ins.rename("MWT", "MWT Raspay")
    assert ins.list_names() == ["MWT Raspay", "Refractor 102"] and ins.load("MWT Raspay")['instrument']['focal_length_mm'] == 2900
    with pytest.raises(ValueError):
        ins.rename("MWT Raspay", "Refractor 102")
    assert ins.delete("MWT Raspay") and ins.list_names() == ["Refractor 102"]


def test_observation_planner(tmp_path, monkeypatch):
    """v4.37: planner - time window over midnight, sectors, filters, observability, Sun/Moon
    (checked against astropy), priority list, cluster file."""
    monkeypatch.chdir(tmp_path)
    import datetime as dt
    from python import planner as P
    tz = dt.timezone(dt.timedelta(hours=1))
    times, jd = P.time_grid("2026-11-08", "18:00", "02:00", tz, step_min=30)
    assert times[0].hour == 18 and times[-1].day == 9 and times[-1].hour == 2 and len(times) == 17
    assert P.parse_sector("E") == (45, 135) and P.parse_sector("60-200") == (60.0, 200.0)
    assert P.in_sector(np.array([350.0, 10.0, 100.0]), P.SECTORS['N']).tolist() == [True, True, False]
    assert P.type_matches("EA/SD", ["EA"]) and P.type_matches("DSCTC", ["DSCT*"]) and not P.type_matches("M", ["EA"])
    assert P.mag_ok({'max': 2.0, 'min': 3.3}, bright=6, faint=14) is False          # always too bright
    assert P.mag_ok({'max': 11.5, 'min': 12.2}, bright=6, faint=14) and P.mag_ok({}, 6, 14)
    tg = [{'name': 'AE UMa', 'ra': 144.22, 'dec': 44.07, 'type': 'DSCT', 'period': 0.086, 'max': 10.9, 'min': 11.5},
          {'name': 'Sgr star', 'ra': 270.0, 'dec': -40.0, 'type': 'EA', 'period': 2.0, 'max': 10, 'min': 11},
          {'name': 'bet Per', 'ra': 47.04, 'dec': 40.96, 'type': 'EA/SD', 'period': 2.867, 'max': 2.1, 'min': 3.3}]
    f = P.filter_targets(tg, bright=6, faint=14, types=None, pmin=0.05, pmax=10)
    assert [t['name'] for t in f] == ['AE UMa', 'Sgr star']
    rows, night = P.plan(f, times, jd, 59.86, 17.64, alt_min=30, sector=(0, 360), dark_sun_alt=90)
    assert [r['target']['name'] for r in rows] == ['AE UMa']               # never above 30 deg: not listed
    r = rows[0]
    assert r['first'].hour == 23 and 40 < r['max_alt'] < 55                # rising until 02:00
    # same altitude with astropy (independent check)
    from astropy.utils import iers
    iers.conf.auto_download = False
    from astropy.coordinates import SkyCoord, EarthLocation, AltAz
    from astropy.time import Time
    import astropy.units as u
    aa = SkyCoord(144.22 * u.deg, 44.07 * u.deg).transform_to(
        AltAz(obstime=Time(jd, format='jd'), location=EarthLocation(lat=59.86 * u.deg, lon=17.64 * u.deg)))
    assert np.max(np.abs(aa.alt.deg - r['alt'])) < 0.05
    ev, mo = P.twilight_times("2026-11-08", tz, 59.86, 17.64, -12)
    assert ev.hour == 17 and mo.hour == 5
    assert P.twilight_times("2026-06-21", tz, 59.86, 17.64, -12) == (None, None)    # bright summer night
    # priority list and clusters
    assert P.add_priority(tg[:2], notes="campaign") == 2 and P.add_priority(tg[:1]) == 0
    pl = P.load_priority()
    assert [t['name'] for t in pl] == ['AE UMa', 'Sgr star'] and pl[0]['notes'] == 'campaign'
    assert [t['name'] for t in P.remove_priority(['ae uma'])] == ['Sgr star']
    cl = P.load_clusters()
    assert os.path.exists(paths.CLUSTER_FILE) and len(cl) == 10
    h = next(c for c in cl if c['name'] == 'NGC 869')
    assert h['ra'] == pytest.approx(34.75, abs=0.01) and h['dec'] == pytest.approx(57.133, abs=0.01)
    vs = P.cluster_variables(h, [{'name': 'X', 'ra': 34.80, 'dec': 57.15}, {'name': 'Y', 'ra': 40.0, 'dec': 57.0}])
    assert [v['name'] for v in vs] == ['X'] and vs[0]['dist_arcmin'] < 3


def test_nina_night_plan(tmp_path, monkeypatch):
    """v4.38: exposure choice, eclipse prediction, what/how long, schedule without overlaps,
    NINA simple-sequencer XML (structure like NINA's own target sets), filters from NINA files."""
    monkeypatch.chdir(tmp_path)
    import xml.etree.ElementTree as ET
    from python import nina_export as NE, instruments as I
    s = I.template("Refractor")
    s['instrument'].update(aperture_mm=102, focal_length_mm=714, pixel_um=3.76, sensor_x=6248, sensor_y=4176, gain=0, offset=50)
    s['settings'].update(ccd_gain=0.8, saturation_limit=60000, ccd_read_noise=3.5, detect_fwhm=3.0)
    s['filters']['V'].update(fits_name='Vmag', nina_position=6)
    t_ae = {'name': 'AE UMa', 'ra': 144.22, 'dec': 44.07, 'type': 'DSCT', 'max': 10.86, 'min': 11.52, 'period': 0.086}
    e, inf = NE.choose_exposure(t_ae, s, 'V')
    assert e == 120 and 0 < inf['peak_frac'] < 0.7 and inf['snr_faint'] > 50
    e2, inf2 = NE.choose_exposure({'max': 2.1, 'min': 3.3}, s, 'V')
    assert e2 < 30 and 'saturat' in inf2['note']
    assert NE.choose_exposure(dict(t_ae, period=0.02), s, 'V')[0] <= 0.02 * 86400 / 50   # time resolution
    s['planning']['zp_v_e'] = 16.0                                     # measured, 2.6 mag less sensitive
    assert NE.choose_exposure({'max': 15.5, 'min': 17}, s, 'V')[1]['snr_faint'] < 5
    s['planning']['zp_v_e'] = None
    # eclipses and requests
    jd0, jd1 = 2461353.2, 2461353.7
    ea = {'name': 'EA star', 'ra': 47.0, 'dec': 41.0, 'type': 'EA', 'period': 2.0, 'epoch': 2461353.45 - 20 * 2.0}
    assert NE.minima_in(ea, jd0, jd1) == pytest.approx([2461353.45])
    r = NE.block_request(ea, jd0, jd1)
    assert r['kind'] == 'eclipse' and r['center_jd'] == pytest.approx(2461353.45) and 1.5 <= r['hours'] <= 6
    assert NE.block_request(dict(ea, epoch=2461353.45 - 20 * 2.0 + 1.0), jd0, jd1)['kind'] == 'snapshot'
    assert NE.block_request(t_ae, jd0, jd1)['kind'] == 'series'
    assert NE.block_request({'type': 'M', 'period': 332}, jd0, jd1) == {'kind': 'snapshot', 'frames': 3,
                                                                       'why': "long period - a few exposures"}
    # schedule
    jd = np.arange(jd0, jd1 + 1e-9, 10 / 1440.0)
    ok_all = np.ones(len(jd), bool)
    items = [{'target': ea, 'ok': ok_all, 'best_jd': jd0 + 0.1, 'exposure': 60, 'filters': ['Vmag'],
              'request': NE.block_request(ea, jd0, jd1)},
             {'target': t_ae, 'ok': ok_all, 'best_jd': 2461353.45, 'exposure': 120, 'filters': ['Vmag'],
              'request': NE.block_request(t_ae, jd0, jd1)},
             {'target': {'name': 'Mira', 'ra': 34.8, 'dec': -3.0, 'type': 'M', 'period': 332}, 'ok': ok_all,
              'best_jd': 2461353.45, 'exposure': 30, 'filters': ['Vmag'], 'request': {'kind': 'snapshot', 'frames': 3}}]
    blocks, rej = NE.make_plan(items, jd)
    assert not rej and len(blocks) == 3
    for a, b in zip(blocks, blocks[1:]):
        assert a['end_jd'] <= b['start_jd'] + 1e-9                     # no overlaps, in time order
    ecl = next(b for b in blocks if b['request']['kind'] == 'eclipse')
    assert abs((ecl['start_jd'] + ecl['end_jd']) / 2 - 2461353.45) < 0.01          # centred on the minimum
    assert next(b for b in blocks if b['target']['name'] == 'Mira')['frames'] == 3
    # NINA XML
    entries = NE.plan_to_entries(blocks, s, [('Vmag', 6)], start_jd=jd0)
    p = NE.write_target_set(str(tmp_path / "plan.ninaTargetSet.xml"), entries)
    root = ET.parse(p).getroot()
    assert root.tag == 'ArrayOfCaptureSequenceList' and len(root) == 3
    tl = root.find("CaptureSequenceList[@TargetName='AE UMa']")
    assert tl.find('CaptureSequence/FilterType/Position').text == '6' and tl.find('CaptureSequence/Gain').text == '0'
    assert tl.find('CaptureSequence/ExposureTime').text == '120' and float(tl.find('Coordinates/RA').text) == pytest.approx(9.6147, abs=1e-3)
    assert [c.tag for c in tl.find('CaptureSequence')][:4] == ['Enabled', 'ExposureTime', 'ImageType', 'FilterType']
    mira = root.find("CaptureSequenceList[@TargetName='Mira']")
    assert mira.get('DecDegrees') == '-3' and mira.find('NegativeDec').text == 'true'
    assert NE.filters_from_nina_file(p) == {'Vmag': 6}


def test_planner_refinements():
    """v4.39: sorting by constellation (GCVS order of designations), meridian passage."""
    import datetime as dt
    from python import planner as P
    names = ['V1090 Per', 'bet Per', 'AE UMa', 'RZ Cas', 'AA Per', 'ZZ Per', 'RR Per', 'S Per', 'NGC 869',
             'V335 Per', 'del Cep', 'R Sct']
    assert sorted(names, key=P.name_sort_key) == ['RZ Cas', 'del Cep', 'bet Per', 'S Per', 'RR Per', 'ZZ Per',
                                                  'AA Per', 'V335 Per', 'V1090 Per', 'R Sct', 'AE UMa', 'NGC 869']
    tz = dt.timezone(dt.timedelta(hours=1))
    times, jd = P.time_grid("2026-11-08", "18:00", "04:00", tz, step_min=5)
    rows, _ = P.plan([{'name': 'V1090 Per', 'ra': 35.25, 'dec': 57.17}], times, jd, 59.86, 17.64, alt_min=10,
                     dark_sun_alt=90)
    r = rows[0]
    k = int(np.argmax(r['alt']))
    assert r['transit_in_window'] and abs((r['transit'] - times[k]).total_seconds()) < 400   # = highest point
    assert r['transit'].strftime('%H:%M') == '22:59'


def test_hjd_sexagesimal_site():
    """v4.41: HJD with sexagesimal SITELAT/SITELONG (MaxIm/ACP at the MWT) - before, the
    heliocentric correction was dropped (JD used). Reference: ACP's HJD-OBS (start) + half
    the exposure, header of HU Aqr 2026-11-13 21:19:30.69 UTC, 60 s."""
    from astropy.utils import iers
    iers.conf.auto_download = False
    from astropy.io import fits
    from python.time_series import get_hjd, _site_deg
    h = fits.Header()
    h['DATE-OBS'] = '2026-11-13T21:19:30.690'; h['EXPTIME'] = 60.0; h['JD'] = 2461358.3885496529
    h['SITELAT'] = '38 27 33'; h['SITELONG'] = '-01 04 57'; h['ALT-OBS'] = 673.0
    assert _site_deg(h, ('SITELAT',)) == pytest.approx(38.4592, abs=1e-4)
    assert _site_deg(h, ('SITELONG',)) == pytest.approx(-1.0825, abs=1e-4)
    hjd = get_hjd(None, 316.991, -5.29444, h)
    assert hjd is not None
    assert (hjd - (2461358.3882240 + 30 / 86400)) * 86400 == pytest.approx(0, abs=0.1)     # ACP HJD-OBS + 30 s
    assert (hjd - (2461358.3885496529 + 30 / 86400)) * 86400 == pytest.approx(-28.1, abs=0.2)  # correction -28 s
    h2 = h.copy(); h2['SITELAT'] = 'garbage'
    assert abs(get_hjd(None, 316.991, -5.29444, h2) - hjd) * 86400 < 0.05                 # site barely matters


def test_light_curve_ut_column():
    """v4.42: UT of mid-exposure (HH:MM:SS) instead of JD in light-curve tables / CSV."""
    from python.time_series import ut_hms, csv_fields
    assert ut_hms(2461358.3888969) == "21:20:01"            # 21:19:30.69 UTC start + 30 s
    assert ut_hms(2461358.5) == "00:00:00" and ut_hms(None) == "" and ut_hms(float('nan')) == ""
    assert csv_fields([{'file': 'a', 'ut_mid': '21:20:01', 'jd': 1.0, 'hjd': 2.0}, {'mag': 1}]) == \
        ['file', 'ut_mid', 'hjd', 'mag']


def test_light_curve_ut_date_column():
    """v4.43: UT date (YYYY-MM-DD) of mid-exposure next to ut_mid."""
    from python.time_series import ut_date, ut_hms, csv_fields
    assert ut_date(2461358.3888969) == "2026-11-13"
    assert ut_date(2461358.5) == "2026-11-14" and ut_hms(2461358.5) == "00:00:00"
    assert ut_date(2461358.4999999) == "2026-11-14"          # 23:59:59.99 rounds to 00:00:00 of the next day
    assert ut_date(None) == "" and ut_date(float('nan')) == ""
    assert csv_fields([{'file': 'a', 'date_ut': '2026-11-13', 'ut_mid': '21:20:01', 'jd': 1.0, 'hjd': 2.0}]) == \
        ['file', 'date_ut', 'ut_mid', 'hjd']


def _faint_frames(tmp_path, n=6, t_flux=300.0, shift=(0.6, -0.4), sky=100.0, seed=1):
    """Synthetic frames: 2 bright refs + faint target, WCS off by `shift` px, Gaussian noise."""
    from astropy.io import fits
    from astropy.wcs import WCS
    rng = np.random.default_rng(seed)
    w = WCS(naxis=2)
    w.wcs.crpix = [100, 100]; w.wcs.crval = [317.0, -5.3]; w.wcs.cdelt = [-1.0 / 3600, 1.0 / 3600]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    stars = {'T': (317.0, -5.3, t_flux), 'R1': (317.0 + 40 / 3600, -5.3 + 30 / 3600, 20000.0),
             'R2': (317.0 - 35 / 3600, -5.3 - 45 / 3600, 40000.0), 'C': (317.0 + 50 / 3600, -5.3 - 40 / 3600, 10000.0)}
    yy, xx = np.mgrid[0:200, 0:200]
    sig = 3.0 / 2.355
    files = []
    for k in range(n):
        img = np.full((200, 200), sky)
        for ra, dec, F in stars.values():
            x, y = w.world_to_pixel_values(ra, dec)
            x += shift[0]; y += shift[1]
            img += F / (2 * np.pi * sig ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig ** 2))
        img += rng.normal(0, 10.0, img.shape)
        h = w.to_header()
        h['EXPTIME'] = 60.0; h['JD'] = 2461358.4 + k * 70 / 86400; h['AIRMASS'] = 1.3; h['FWHM'] = 3.0
        p = tmp_path / f"f{k}.fits"
        fits.writeto(p, img.astype(np.float32), h)
        files.append(str(p))
    ens = [{'name': 'R1', 'ra': stars['R1'][0], 'dec': stars['R1'][1], 'mag_std': 14.0, 'bv_std': 0.5},
           {'name': 'R2', 'ra': stars['R2'][0], 'dec': stars['R2'][1], 'mag_std': 14.0 - 2.5 * np.log10(2), 'bv_std': 0.5}]
    chk = {'name': 'C', 'ra': stars['C'][0], 'dec': stars['C'][1], 'mag_std': 14.0 + 2.5 * np.log10(2), 'bv_std': 0.5}
    return files, stars, ens, chk


def test_faint_target_forced_photometry(tmp_path):
    """v4.44: forced photometry at the ref-corrected WCS position; combining = summing fluxes."""
    from python.faint_target import measure_frames, combine, groups_consecutive, groups_single
    files, stars, ens, chk = _faint_frames(tmp_path)
    frames, info = measure_frames(files, {'ra': stars['T'][0], 'dec': stars['T'][1]}, ens, chk,
                                  fwhm_factor=1.5, gain=1e9, log=lambda *a: None)
    assert len(frames) == 6
    assert info['offset_mean'][0] == pytest.approx(0.6, abs=0.1)
    assert info['offset_mean'][1] == pytest.approx(-0.4, abs=0.1)
    # same aperture for all stars -> ratio target / R1 independent of the aperture loss
    one = combine(frames, groups_single(frames), 'calibrated', ens, chk, snr_limit=3.0)
    all6 = combine(frames, groups_consecutive(frames, 6), 'calibrated', ens, chk, snr_limit=3.0)
    assert len(one) == 6 and len(all6) == 1 and all6[0]['n_frames'] == 6
    true_mag = 14.0 - 2.5 * np.log10(300.0 / 20000.0)            # 18.56
    assert all6[0]['mag'] == pytest.approx(true_mag, abs=3 * all6[0]['mag_err'] + 0.02)
    assert all6[0]['check_mag'] == pytest.approx(chk['mag_std'], abs=0.02)
    s1 = np.array([r['snr'] for r in one])
    assert all6[0]['snr'] == pytest.approx(np.sqrt(6) * np.mean(s1), rel=0.35)  # sum of 6 ~ sqrt(6) x S/N
    assert all6[0]['exptime'] == 360.0 and all6[0]['t_span_min'] == pytest.approx(5 * 70 / 60 + 1, abs=0.01)
    # relative mode = sum target / sum refs
    rel = combine(frames, groups_consecutive(frames, 3), 'relative', ens)
    assert len(rel) == 2 and rel[0]['flux'] == pytest.approx(300.0 / 60000.0, rel=0.25)


def test_faint_target_limits_and_groups(tmp_path):
    """v4.44: upper limits below the S/N threshold, grouping helpers, AAVSO '<' entries."""
    from python.faint_target import (measure_frames, combine, groups_consecutive, merge_groups,
                                         split_groups, groups_single)
    from python.time_series import save_aavso_report
    files, stars, ens, chk = _faint_frames(tmp_path, n=4, t_flux=0.0, seed=3)
    frames, _ = measure_frames(files, {'ra': stars['T'][0], 'dec': stars['T'][1]}, ens, None,
                               fwhm_factor=1.5, gain=1e9, log=lambda *a: None)
    res = combine(frames, groups_single(frames), 'calibrated', ens, None, snr_limit=3.0)
    assert all(r['upper_limit'] and r['flag'] == 'LIMIT' and np.isnan(r['mag']) for r in res)
    assert all(18.0 < r['mag_limit'] < 21.0 for r in res)
    out = tmp_path / "a.txt"
    save_aavso_report(res, str(out), "X", "V", "OBS")
    lines = [l for l in out.read_text().splitlines() if l.startswith("X,")]
    assert len(lines) == 4 and all(l.split(",")[2].startswith("<") and l.split(",")[3] == "na" for l in lines)
    # grouping helpers
    fr = [{'jd': t} for t in (0.0, 0.001, 0.002, 0.003, 0.5, 0.501, 0.502)]
    assert groups_consecutive(fr, 2) == [[0, 1], [2, 3], [4, 5], [6]]
    assert groups_consecutive(fr, 3) == [[0, 1, 2], [3], [4, 5, 6]]          # never across the gap
    g = merge_groups(groups_single(fr), [1, 3, 4])
    assert g == [[0], [1, 3, 4], [2], [5], [6]]
    assert split_groups(g, [1]) == groups_single(fr)


# ---------------------------------------------------------------- v4.45: real RefCat2 tile format
_RC2_LINES = [   # first lines of the real tile 000+00.rc2 (MAST RefCat2, 00_m_16): hex flags '2d', '0d'
    "192775,52528876,44,9,-71,21,-307,9,17091,1,17480,7,16528,4,0,0,2,78,256,999,999,17502,10,248,2d,17046,10,1041,2d,16880,10,415,0d,16838,10,21,0d,0,15891,65,15641,140,15267,148",
    "253790,10177984,307,16,3256,25,-2070,14,17654,1,19171,23,16412,4,0,0,2,87,999,999,999,19913,106,2,01,18086,101,1,01,16968,100,0,01,16364,100,0,01,0,14693,31,14000,55,13829,54",
    "1209324,91636405,295,13,-734,23,2782,10,17112,1,18220,12,16050,4,0,0,2,75,999,999,999,18611,10,97,0d,17356,10,55,0d,16460,10,158,0d,16036,9,72,0d,0,14719,34,14142,30,13907,46",
]


def test_refcat2_real_tile_format(tmp_path, monkeypatch):
    """v4.45: a tile whose first line contains hexadecimal flag fields ('2d') was taken as
    a header line and the whole file was lost (79 instead of ~1000 stars in a MWT frame)."""
    monkeypatch.chdir(tmp_path)
    from python import local_catalogs as lc
    from python import calibration as cal
    monkeypatch.setattr(lc, "_STATE", {'root': None, 'catalogs': {}, 'use_local': True, 'allow_online': True, 'loaded': True})
    d = tmp_path / "cats" / "ATLAS_refcat2" / "00_m_16"
    d.mkdir(parents=True)
    (d / "000+00.rc2").write_text("\n".join(_RC2_LINES) + "\n")
    found = lc.set_root(str(tmp_path / "cats"))
    assert found['ATLAS']['layout'] == 'tiles' and found['ATLAS']['tile_ext'] == ['.rc2']
    assert lc._file_layout(str(d / "000+00.rc2"))[1] is None          # data line, not a header
    rows = lc.query("ATLAS refcat2", 0.5, 0.5, 40)
    assert len(rows) == 3
    assert rows[0]['_ra'] == pytest.approx(0.00192775) and rows[0]['_dec'] == pytest.approx(0.52528876)
    st = cal.stars_from_local_rows(rows, "ATLAS refcat2")
    v, b = cal.atlas_to_vb(17.502, 17.046)
    assert st[0]['V_mag'] == pytest.approx(v) and st[0]['B_mag'] == pytest.approx(b)
    assert st[0]['cat_id'].startswith('ATLAS J0000')
    # a header line of a table catalogue is still recognised as a header
    t = tmp_path / "t.csv"
    t.write_text("RA,Dec,Vmag,Bmag\n10.0,20.0,12.0,12.5\n")
    assert lc._file_layout(str(t))[1] == ['ra', 'dec', 'vmag', 'bmag']


# ---------------------------------------------------------------- v5.0 user folder
def test_paths_layout_and_legacy_translation(tmp_path):
    paths.set_user_dir(tmp_path / "home", "test")
    assert paths.SESSION_FILE == str(tmp_path / "home" / "config" / "calibra_session.json")
    assert paths.CATALOG_CACHE_DIR == str(tmp_path / "home" / "cache" / "catalogs")
    tl = paths.translate_legacy
    assert tl("photometry_output\\targets_auto_x.csv") == os.path.join(paths.OUTPUT_DIR, "targets_auto_x.csv")
    assert tl("photometry_refstars/reference_stars.csv") == paths.REFERENCE_STARS_FILE
    assert tl("photometry_output/dm_cache/a.json") == os.path.join(paths.DM_CACHE_DIR, "a.json")
    assert tl("photometry_refstars/cache") == paths.CATALOG_CACHE_DIR
    old = str(tmp_path / "old")
    assert tl(old + "/photometry_output/period_analysis", old) == os.path.join(paths.OUTPUT_DIR, "period_analysis")
    # not part of the old layout: unchanged
    for v in ("ATLAS refcat2", "C:\\Astro\\bias.fits", "/data/frames/x.fits", "Standard", "", None, 3.5):
        assert tl(v) == v
    paths.ensure_user_dirs()
    assert os.path.isdir(paths.INSTRUMENTS_DIR) and os.path.isdir(paths.PLOTS_DIR)
    assert os.path.exists(paths.REFERENCE_STARS_FILE)          # example list copied


def test_migrate_from_old_calibra_folder(tmp_path):
    import json
    old = tmp_path / "Calibra_Photometry"
    for d in ("photometry_output/dm_cache", "photometry_output/logs", "photometry_plots",
              "photometry_refstars/cache", "photometry_refstars/aavso_sequences", "instruments", "setups",
              "python", "__pycache__"):
        (old / d).mkdir(parents=True)
    (old / "calibra_session.json").write_text(json.dumps({
        "color_b_csv": "photometry_output\\targets_auto_B.csv",
        "reference_catalog": "photometry_refstars/reference_stars.csv",
        "fv_target_list": [{"name": "X", "out": str(old / "photometry_output" / "lc.csv")}],
        "astap_path": "C:\\Program Files\\astap\\astap.exe"}))
    (old / "calibration_config.json").write_text("{}")
    (old / "photometry_output" / "light_curve_X.csv").write_text("a\n")
    (old / "photometry_output" / "dm_cache" / "d.json").write_text("{}")
    (old / "photometry_output" / "logs" / "log.txt").write_text("x")
    (old / "photometry_plots" / "p.png").write_bytes(b"png")
    (old / "photometry_refstars" / "cache" / "VSX_1_2_3.csv").write_text("id\n")
    (old / "photometry_refstars" / "aavso_sequences" / "x_cnc.json").write_text("{}")
    (old / "photometry_refstars" / "local_catalogs.json").write_text(json.dumps({"root": "/cat"}))
    (old / "instruments" / "mwt.json").write_text("{}")
    (old / "setups" / "s.json").write_text("{}")
    (old / "gui.py").write_text("# program file, not copied")
    (old / "python" / "x.py").write_text("")

    n, skipped, msgs = paths.migrate_from(old)
    assert n == 11 and skipped == 0
    with open(paths.SESSION_FILE) as f:
        sess = json.load(f)
    assert sess["color_b_csv"] == os.path.join(paths.OUTPUT_DIR, "targets_auto_B.csv")
    assert sess["reference_catalog"] == paths.REFERENCE_STARS_FILE
    assert sess["fv_target_list"][0]["out"] == os.path.join(paths.OUTPUT_DIR, "lc.csv")
    assert sess["astap_path"] == "C:\\Program Files\\astap\\astap.exe"
    for p in (paths.CALIBRATION_CONFIG_FILE, paths.LOCAL_CATALOGS_FILE,
              os.path.join(paths.OUTPUT_DIR, "light_curve_X.csv"), os.path.join(paths.DM_CACHE_DIR, "d.json"),
              os.path.join(paths.LOGS_DIR, "log.txt"), os.path.join(paths.PLOTS_DIR, "p.png"),
              os.path.join(paths.CATALOG_CACHE_DIR, "VSX_1_2_3.csv"),
              os.path.join(paths.AAVSO_SEQUENCES_DIR, "x_cnc.json"),
              os.path.join(paths.INSTRUMENTS_DIR, "mwt.json"), os.path.join(paths.SETUPS_DIR, "s.json")):
        assert os.path.exists(p), p
    assert not os.path.exists(os.path.join(paths.USER_DIR, "gui.py"))
    assert os.path.exists(old / "calibra_session.json")          # nothing moved or deleted
    # second run: everything already there -> kept
    n2, skipped2, _ = paths.migrate_from(old)
    assert n2 == 0 and skipped2 == 11


def test_user_dir_from_env_and_pointer_file(tmp_path, monkeypatch):
    monkeypatch.setenv("CALIBRA_HOME", str(tmp_path / "envhome"))
    assert paths._resolve_user_dir() == (str(tmp_path / "envhome"), "environment variable CALIBRA_HOME")
    monkeypatch.delenv("CALIBRA_HOME")
    ptr = tmp_path / "calibra_home.txt"
    monkeypatch.setattr(paths, "POINTER_FILE", str(ptr))
    ptr.write_text("# comment\n" + str(tmp_path / "ptrhome") + "\n")
    assert paths._resolve_user_dir()[0] == str(tmp_path / "ptrhome")
    monkeypatch.setattr(paths, "PROGRAM_DIR", str(tmp_path / "prog"))
    ptr.write_text(".\n")                                          # old behaviour: program folder
    assert paths._resolve_user_dir()[0] == str(tmp_path / "prog")
    ptr.unlink()
    assert paths._resolve_user_dir() == (paths.DEFAULT_USER_DIR, "default")


def test_migrate_replaces_shipped_reference_list(tmp_path):
    old = tmp_path / "old"
    (old / "photometry_refstars").mkdir(parents=True)
    (old / "calibra_session.json").write_text("{}")
    (old / "photometry_refstars" / "reference_stars.csv").write_text("AUID,RA,Dec,V,B-V\nmine,1,2,3,0.5\n")
    paths.ensure_user_dirs()                       # example list copied at first start
    paths.migrate_from(old)
    with open(paths.REFERENCE_STARS_FILE) as f:
        assert "mine" in f.read()                  # the user's own list wins over the example


# ---------------------------------------------------------------- v5.0 version and dependencies
def test_version_in_one_place():
    import re
    import python
    from python.version import __version__, VERSION_DATE
    assert python.__version__ == __version__
    assert re.fullmatch(r"\d+\.\d+(\.\d+)?", __version__)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", VERSION_DATE)
    root = os.path.join(os.path.dirname(__file__), "..")
    gui_src = open(os.path.join(root, "gui.py"), encoding="utf-8").read()
    assert "APP_VERSION = __version__" in gui_src
    # no other hard-coded version numbers in the code
    for dirpath, _, files in os.walk(root):
        if any(p in dirpath for p in ("tests", "__pycache__", ".git")):
            continue
        for fn in files:
            if fn.endswith(".py") and fn != "version.py":
                src = open(os.path.join(dirpath, fn), encoding="utf-8").read()
                assert not re.search(r"""(VERSION|software_version)\s*=\s*['"]\d+\.\d+""", src), fn


def test_aavso_report_software_version(tmp_path):
    from python.time_series import save_aavso_report
    from python.version import __version__
    out = tmp_path / "r.txt"
    save_aavso_report([], str(out), "X Cnc", "V", "XXX")
    assert f"#SOFTWARE=Calibra {__version__}\n" in out.read_text()


def test_requirements_match_pyproject():
    import re
    root = os.path.join(os.path.dirname(__file__), "..")
    req = [l.split("#")[0].strip() for l in open(os.path.join(root, "requirements.txt"))]
    req = sorted(r.lower() for r in req if r)
    toml = open(os.path.join(root, "pyproject.toml"), encoding="utf-8").read()
    block = re.search(r"dependencies = \[(.*?)\]", toml, re.S).group(1)
    deps = sorted(d.lower() for d in re.findall(r'"([^"]+)"', block))
    assert req == deps


def test_fits_fixed_warning_silenced():
    """v5.0.1: old-style headers (RADECSYS, DATE-OBS without MJD-OBS) give no
    FITSFixedWarning anywhere in Calibra (filter set in python/__init__.py)."""
    import subprocess
    code = (
        "import warnings\n"
        "import python\n"
        "from astropy.io import fits\n"
        "from astropy.wcs import WCS\n"
        "h = fits.Header()\n"
        "h['NAXIS'] = 2; h['NAXIS1'] = 100; h['NAXIS2'] = 100\n"
        "h['CTYPE1'] = 'RA---TAN'; h['CTYPE2'] = 'DEC--TAN'\n"
        "h['CRVAL1'] = 10.0; h['CRVAL2'] = 20.0; h['CRPIX1'] = 50; h['CRPIX2'] = 50\n"
        "h['CDELT1'] = -0.0003; h['CDELT2'] = 0.0003\n"
        "h['RADECSYS'] = 'FK5'; h['EQUINOX'] = 2000.0\n"
        "h['DATE-OBS'] = '2026-11-13T21:58:12'\n"
        "with warnings.catch_warnings(record=True) as rec:\n"
        "    w = WCS(h)\n"
        "print(sum('FITSFixed' in type(r.message).__name__ for r in rec))\n"
    )
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    out = subprocess.run([sys.executable, "-c", code], cwd=root,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "0", out.stdout + out.stderr
    assert "FITSFixedWarning" not in out.stderr


def test_parse_coordinates_fast_path():
    """v5.0.1: sexagesimal text converted without astropy (GCVS lists ~25x faster); same
    values as SkyCoord, sign of '-00 ..' declinations kept, other forms still accepted."""
    from python.field_variables import parse_coordinates
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    for ra_t, dec_t in (("21 07 58.19", "-05 17 40.5"), ("23 59 46.49", "-00 16 48.4"), ("00 00 00.0", "+89 59 59"),
                        ("09:36:53.2", "+44:04:00"), ("5 3", "-0 30"), ("12 30 00", "+00 00 01.5")):
        c = SkyCoord(ra_t, dec_t, unit=(u.hourangle, u.deg))
        ra, dec = parse_coordinates(ra_t, dec_t)
        assert abs(ra - c.ra.deg) < 1e-9 and abs(dec - c.dec.deg) < 1e-9, (ra_t, dec_t)
    assert parse_coordinates("23 59 46.49", "-00 16 48.4")[1] < 0
    assert parse_coordinates("9h36m53.2s", "+44d04m00s") == pytest.approx((144.2216667, 44.0666667))
    assert parse_coordinates("144.2", "44.1") == (144.2, 44.1)
    with pytest.raises(Exception):
        parse_coordinates("25 61 00", "+95 00 00")


def test_landolt_cds_tables(tmp_path, monkeypatch):
    """v5.0.1: original Landolt CDS tables (raw fixed-width + ReadMe, '|' downloads) read;
    the same star in 1992 and 2009 kept once (newest), renamed stars (92 311 -> 92 312)
    recognised, tables without V/B-V ignored; a field without Landolt stars -> None
    (local RefCat2 substitute); an old 'unreadable' mark is cleared."""
    monkeypatch.chdir(tmp_path)
    from python import local_catalogs as lc, calibration as cal
    root = tmp_path / "cat"
    d92 = root / "Landolt" / "1992"; d92.mkdir(parents=True)
    readme = "\n".join([
        "II/183A          UBVRI Photometric Standards              (Landolt  1992)",
        "================================================================================",
        "Byte-by-byte Description of file: table2.dat",
        "--------------------------------------------------------------------------------",
        "   Bytes Format Units   Label   Explanations",
        "--------------------------------------------------------------------------------",
        "   1- 11  A11   ---     Star    Star Designation",
        "  13- 14  I2    h       RAh     Right Ascension J2000 (hours)",
        "  16- 17  I2    min     RAm     Right Ascension J2000 (minutes)",
        "  19- 20  I2    s       RAs     Right Ascension J2000 (seconds)",
        "      22  A1    ---     DE-     Declination J2000 (sign)",
        "  23- 24  I2    deg     DEd     Declination J2000 (degrees)",
        "  26- 27  I2    arcmin  DEm     Declination J2000 (minutes)",
        "  29- 30  I2    arcsec  DEs     Declination J2000 (seconds)",
        "  33- 38  F6.3  mag     Vmag    V magnitude",
        "  40- 45  F6.3  mag     B-V     B-V color",
        "--------------------------------------------------------------------------------", ""])
    (d92 / "ReadMe.txt").write_text(readme)
    (d92 / "table2.dat").write_text(
        "TPHE A      00 30 09 -46 31 22  14.651  0.793\n"
        "92 311      00 53 16 +00 48 29  10.595  1.638\n"
        "WOLF 918    21 09 21 -13 18 09  10.868  1.491\n")
    (d92 / "filters.dat").write_text(" 2750   0.00\n 2760   1.12\n")
    d09 = root / "Landolt" / "2009"; d09.mkdir()
    (d09 / "ReadMe.txt").write_text("J/AJ/137/4186    UBVRI standards around celestial equator  (Landolt, 2009)\n")
    head = ("#Table: J/AJ/137/4186/table2.dat (http://cdsarc.cds.unistra.fr)\n"
            "-------------------------------------------------\n"
            "           | R  R          D  D      |      |      \n"
            "Name       |Ah Am    RAs  Ed Em   DEs|  Vmag|   B-V\n"
            "-----------|-------------------------|------|------\n")
    (d09 / "J_AJ_137_4186_table2.dat.txt").write_text(head +
        "TPhe A     |00 30 09.594 -46 31 28.91|14.651|+0.793\n"
        "92 312     |00 53 16.533 +00 48 28.90|10.598|+1.636\n"
        "92 309     |00 53 14.047 +00 46 02.14|13.842|+0.513\n")
    (d09 / "J_AJ_137_4186_table5.dat.txt").write_text(
        "#Table: J/AJ/137/4186/table5.dat (http://cdsarc.cds.unistra.fr)\n----------\n"
        "Name       |Ah Am    RAs  Ed Em   DEs|UCAC2   \n-----------|-------------------------|--------\n"
        "TPhe A     |00 30 09.594 -46 31 28.91|11679110\n")
    stars = lc.landolt_stars(str(root / "Landolt"))
    names = sorted(s['name'] for s in stars)
    assert names == ['92 309', '92 312', 'TPhe A', 'WOLF 918'], names
    tp = next(s for s in stars if s['name'] == 'TPhe A')
    assert tp['year'] == 2009 and abs(tp['dec'] - (-46 - 31 / 60 - 28.91 / 3600)) < 1e-9
    wolf = next(s for s in stars if s['name'] == 'WOLF 918')
    assert wolf['year'] == 1992 and wolf['dec'] < 0 and abs(wolf['ra'] - 15 * (21 + 9 / 60 + 21 / 3600)) < 1e-9
    monkeypatch.setattr(lc, "_STATE", {'root': None, 'catalogs': {}, 'use_local': True, 'allow_online': False,
                                       'apass_auto': False, 'loaded': True})
    lc.set_root(str(root))
    lc._STATE['catalogs']['LANDOLT']['unreadable'] = True            # mark of the first v5.0.1 version
    rows = lc.query("LANDOLT", 13.33, 0.80, 10)
    assert sorted(r['name'] for r in rows) == ['92 309', '92 312']
    assert not lc._STATE['catalogs']['LANDOLT'].get('unreadable')
    st = cal.fetch_online_catalog(13.33, 0.80, 10, "Landolt Standard Star Catalogue", verbose=False)
    s312 = next(s for s in st if s['cat_id'] == '92 312')
    assert st[0]['cat_source'] == 'local copy' and abs(s312['V_mag'] - 10.598) < 1e-6
    assert abs(s312['B_mag'] - (10.598 + 1.636)) < 1e-6
    assert lc.query("LANDOLT", 200.0, 30.0, 10) is None                # no Landolt star -> not covered
    assert any('4 standard stars' in l for l in lc.summary_lines())


def test_aavso_download_files(tmp_path):
    """v5.2: AAVSO International Database downloads (current and classic format): names
    grouped ('V1090 PER' = 'V1090 Per'), band codes, upper limits, duplicates across files,
    selection, JD -> HJD, data sets for Period Analysis, CSV export."""
    from python import aavso_data as ad, period_analysis as pam
    new = tmp_path / "observations_1.csv"
    new.write_text(
        "#,target,auid,jd,mag,uncertainty,fainterthan,band,type,observer,airmass,transformed\n"
        "1,V1090 PER,000-BCX-001,2461000.30000,12.200,0.010,False,Johnson V,CCD,HMB,1.2,False\n"
        "2,V1090 Per,000-BCX-001,2461000.31000,12.300,0.012,False,Johnson V,CCD,HMB,,False\n"
        "3,V1090 PER,000-BCX-001,2461000.32000,12.400,,False,Johnson V,CCD,DFS,,True\n"
        "4,V1090 PER,000-BCX-001,2461001.30000,14.500,,True,Johnson V,CCD,DFS,,False\n"
        "5,V1090 PER,000-BCX-001,2461001.40000,12.100,0.02,False,Unfiltered with V Zeropoint,CCD,XYZ,,False\n"
        "6,NSVS 4156098,000-BKV-473,2455641.29117,12.200,,False,Johnson V,CCD,NFD,,False\n")
    classic = tmp_path / "lcg.csv"
    classic.write_text(
        "JD,Magnitude,Uncertainty,HQuncertainty,Band,Observer Code,Comment Code(s),Comp Star 1,Comp Star 2,Charts,"
        "Comments,Transfomed,Airmass,Validation Flag,Cmag,Kmag,HJD,Star Name,Observer Affiliation,Measurement Method,"
        "Grouping Method,ADS Reference,Digitizer,Credit\n"
        "2461000.30000,12.200,0.010,,V,HMB,,,,,,0,1.2,Z,,,,V1090 Per,,STD,,,,\n"
        "2461002.30000,<15.0,,,V,ABC,,,,,,0,,Z,,,,V1090 Per,,STD,,,,\n")
    assert ad.is_aavso_file(str(new)) and ad.is_aavso_file(str(classic))
    other = tmp_path / "x.csv"; other.write_text("hjd,mag\n1,2\n")
    assert not ad.is_aavso_file(str(other))
    obs, errs = ad.read_files([str(new), str(classic), str(new)])
    assert not errs and len(obs) == 7                 # row 1 of the classic file = row 1 of the new one
    s = ad.summary(obs)
    assert set(s) == {"V1090 PER", "NSVS 4156098"} and s["V1090 PER"]['n'] == 6
    assert s["V1090 PER"]['bands'] == {'V': 5, 'CV': 1} and s["V1090 PER"]['n_upper'] == 2
    up = [r for r in obs if r['upper']]
    assert sorted(r['mag'] for r in up) == [14.5, 15.0]          # 'fainterthan' and '<15.0'
    sel = ad.select(obs, key="V1090 PER", bands={'V'}, observers={'hmb', 'DFS'})
    assert [r['mag'] for r in sel] == [12.2, 12.3, 12.4]
    assert len(ad.select(obs, key="V1090 PER", bands={'V'}, upper=True)) == 5
    assert len(ad.select(obs, key="V1090 PER", jd_min=2461001.0)) == 1
    # JD -> HJD: same as astropy at the geocentre, a few minutes for this position
    h = ad.jd_to_hjd([2461000.3], 53.28, 48.07)[0]
    assert 0 < abs(h - 2461000.3) * 1440 < 8.5
    sets = ad.to_light_curve_sets(sel, 'observer_band', 53.28, 48.07)
    assert [(x['observer'], len(x['rows'])) for x in sets] == [('HMB', 2), ('DFS', 1)]
    assert sets[0]['time_col'] == 'hjd' and sets[0]['value_col'] == 'mag'
    t, y, e = pam.extract_series(sets[0], 'mag', 'auto')
    assert abs(t[0] - h) < 1e-9 and list(y) == [12.2, 12.3] and e is not None
    assert len(ad.to_light_curve_sets(sel, 'none')) == 1 and ad.to_light_curve_sets(sel, 'none')[0]['time_col'] == 'jd'
    out = tmp_path / "sel.csv"
    assert ad.write_csv(sel, str(out), 53.28, 48.07) == 3
    lc = pam.read_light_curve(str(out))
    assert lc['time_col'] == 'hjd' and lc['value_col'] == 'mag' and 'mag_err' in lc['columns']


def test_stetson_standard_fields(tmp_path, monkeypatch):
    """v5.3: Stetson standard fields (.pos + .pho pairs in a 'Stetson' folder of the catalogue
    folder): detected (also added to an existing configuration), U B V R I read, only good values
    (>= 5 nights, sigma <= 0.02), suspected variables (vary? > 0.1) left out, any band order,
    fields added later used, field without standards -> local RefCat2 substitute."""
    monkeypatch.chdir(tmp_path)
    from python import local_catalogs as lc, calibration as cal
    root, ra_, dec_, g_, r_ = _make_local_root(tmp_path)
    d = root / "Stetson"; d.mkdir()
    (d / "NGC7790.pos").write_text(
        "359.60001000563  +61.21666619195  23 58 24.00 +61 13 -0.0        0.00      0.00    6648.0   4703.0  Reference\n"
        "359.70296049118  +61.20958076371  23 58 48.71 +61 12 34.5      178.49    -25.37    7540.5   4576.2  N7790-D15\n"
        "359.68426043193  +61.20573393292  23 58 44.22 +61 12 20.6      146.09    -39.26    7378.4   4506.7  N7790-D16\n"
        "359.67292307218  +61.20151355002  23 58 41.50 +61 12 05.4      126.45    -54.48    7280.2   4430.6  N7790-VAR\n")
    (d / "NGC7790.pho").write_text(
        "                  U    sigma    N    n     B    sigma    N    n     V    sigma    N    n     R    sigma    N    n     I    sigma    N    n   vary?\n"
        " N7790-D15     13.809 0.0020    9    9  13.699 0.0049   29   62  13.194 0.0031   38   75  12.912 0.0026   29   60  12.596 0.0026   33   73  -0.127\n"
        " N7790-D16     99.999 9.9999    0    0  14.818 0.0300   36   79  14.254 0.0015   41   87  13.896 0.0012    3   73  13.519 0.0012   33   87  -0.064\n"
        " N7790-VAR     14.698 0.0022   10   21  14.861 0.0016   39   82  14.410 0.0015   45   91  14.129 0.0016   34   78  13.839 0.0014   37   90   0.250\n")
    monkeypatch.setattr(lc, "_STATE", {'root': None, 'catalogs': {}, 'use_local': True, 'allow_online': False,
                                       'apass_auto': False, 'loaded': True})
    found = lc.set_root(str(root))
    assert found['STETSON']['layout'] == 'stetson'
    st = {s['name']: s for s in lc.stetson_stars(str(d))}
    assert set(st) == {'N7790-D15', 'N7790-D16'}                      # suspected variable left out
    assert st['N7790-D15']['U'] == 13.809 and st['N7790-D15']['I'] == 12.596
    s16 = st['N7790-D16']
    assert np.isnan(s16['U']) and np.isnan(s16['B']) and np.isnan(s16['R']) and s16['V'] == 14.254   # 99.999, sigma, N
    ref = cal.fetch_online_catalog(359.69, 61.21, 10, "Stetson Standard Fields", verbose=False)
    by = {s['cat_id']: s for s in ref}
    assert by['N7790-D15']['cat_source'] == 'local copy' and abs(by['N7790-D15']['U_mag'] - 13.809) < 1e-9
    assert abs(by['N7790-D15']['R_mag'] - 12.912) < 1e-9 and np.isnan(by['N7790-D16']['B_mag'])
    assert any('NGC7790 (2)' in l for l in lc.summary_lines())
    # v5.5.2: the pipeline loads reference stars through get_ref_stars - the name must not be taken for a file
    via_pipeline = cal.get_ref_stars("Stetson Standard Fields", 359.69, 61.21, radius_arcmin=10, verbose=False)
    assert {s['cat_id'] for s in via_pipeline} >= {'N7790-D15', 'N7790-D16'}
    # a second field with another band order (B V R I only), added later
    (d / "FIELD2.pos").write_text("144.5 +44.5 x x x x x x x x x F2-1\n")
    (d / "FIELD2.pho").write_text("   B sigma N n   V sigma N n   R sigma N n   I sigma N n\n"
                                  " F2-1  12.600 0.003 8 9  12.000 0.002 8 9  11.640 0.003 8 9  11.300 0.003 8 9\n")
    assert lc.stetson_fields(str(d)) == {'NGC7790': 2, 'FIELD2': 1}
    rows = lc.query("STETSON", 144.5, 44.5, 5)
    assert rows and rows[0]['name'] == 'F2-1' and 'johnson_u' not in rows[0]
    # no standard star -> local ATLAS-RefCat2 copy
    sub = cal.fetch_online_catalog(144.25, 44.25, 5, "Stetson Standard Fields", verbose=False)
    assert sub and sub[0]['cat_source'].startswith("local ATLAS copy instead of")
    # a Stetson folder added to an existing configuration is found without a rescan
    cfg = dict(lc._STATE); cfg['catalogs'] = {k: v for k, v in cfg['catalogs'].items() if k != 'STETSON'}
    monkeypatch.setattr(lc, "_STATE", dict(cfg, loaded=False))
    import json
    json.dump({'root': str(root), 'catalogs': cfg['catalogs'], 'use_local': True, 'allow_online': False},
              open(paths.LOCAL_CATALOGS_FILE, 'w'))
    assert 'STETSON' in lc.get_config()['catalogs']


def test_multiframe_combination():
    """v5.3 (step B): frames of the same filter combined per star - frame offsets recovered,
    saturated measurements and outliers left out, weighted mean, errors from the scatter,
    stars seen in one frame kept, result usable as a pipeline CSV."""
    from python import multiframe as mfr
    rng = np.random.default_rng(7)
    n = 60
    ra = 10.0 + rng.uniform(0, 0.3, n); dec = 20.0 + rng.uniform(0, 0.3, n)
    true = rng.uniform(-12, -6, n)                       # instrumental magnitudes of the reference frame
    offsets = [0.0, 0.75, 1.95]                          # e.g. 60 s, 30 s, 10 s
    frames = []
    for k, off in enumerate(offsets):
        err = 0.003 + 0.02 * np.exp((true + off + 6) * 0.9)          # fainter -> larger error
        m = true + off + rng.normal(0, err)
        ms = []
        for i in range(n):
            if k == 2 and true[i] > -7:                  # faint stars not detected in the short frame
                continue
            s = {'ra': ra[i] + rng.normal(0, 1e-5), 'dec': dec[i], 'm': m[i], 'e': err[i], 'peak': np.nan, 'bad': False}
            if k == 0 and true[i] < -11.5:               # bright stars saturated in the long frame
                s['bad'] = True
            if k == 1 and i == 5:                        # one outlier (cosmic ray / satellite)
                s['m'] += 0.8
            ms.append(s)
        if k == 2:
            ms.append({'ra': 10.5, 'dec': 20.5, 'm': -9.0, 'e': 0.01, 'peak': np.nan, 'bad': False})   # only here
        frames.append({'meas': ms, 'name': f"f{k}"})
    res = mfr.combine(frames, tol_arcsec=2.0)
    r0 = offsets[res['ref']]                             # reference = frame with the most good stars
    for k in range(3):
        assert abs(res['offsets'][k] - (offsets[k] - r0)) < 0.01, k
    st = res['stars']
    assert len(st) == n + 1
    for i in range(n):
        s = min(st, key=lambda s_: (s_['ra_deg'] - ra[i]) ** 2 + (s_['dec_deg'] - dec[i]) ** 2)
        assert abs(s['mag_inst'] - (true[i] + r0)) < 5 * s['mag_inst_err'] + 0.01, i
        if true[i] < -11.5:
            assert 'f0' not in s['frames_used'].split(';')          # saturated measurement not used
    s5 = min(st, key=lambda s_: (s_['ra_deg'] - ra[5]) ** 2 + (s_['dec_deg'] - dec[5]) ** 2)
    if s5['n_measured'] == 3:
        assert s5['n_rejected'] == 1 and 'f1' not in s5['frames_used']
    only = [s for s in st if abs(s['ra_deg'] - 10.5) < 1e-6]
    assert len(only) == 1 and only[0]['n_frames'] == 1 and abs(only[0]['mag_inst'] - (-9.0 - 1.95 + r0)) < 0.02
    # bright stars measured in 2-3 frames have smaller errors than in a single frame
    multi = [s for s in st if s['n_frames'] >= 2]
    assert multi and np.median([s['mag_inst_err'] for s in multi]) < 0.01
    # grouping by band and pointing (RA 0/360 handled)
    g = mfr.group_frames([{'band_filter': 'V', 'ra': 359.95, 'dec': 61.2}, {'band_filter': 'V', 'ra': 0.05, 'dec': 61.2},
                          {'band_filter': 'B', 'ra': 0.0, 'dec': 61.2}, {'band_filter': 'V', 'ra': 10.0, 'dec': 61.2}],
                         lambda f: f)
    assert sorted(len(x['frames']) for x in g) == [1, 1, 2]


def test_transformation_coefficients(tmp_path):
    """v5.5 (step C): band and colour coefficients recovered from synthetic standards
    (incl. L -> V), not determined with too few stars / too small colour range, stored in
    the instrument setup without losing coefficients of earlier fits."""
    from python import transforms as tr, instruments as inst
    rng = np.random.default_rng(3)
    n = 40
    V = rng.uniform(10, 14, n); BV = rng.uniform(-0.2, 1.6, n); VR = 0.55 * BV + rng.normal(0, 0.02, n)
    U = V + BV + rng.uniform(-1.0, 1.2, n)
    T = {'v': -0.05, 'b': 0.08, 'l': 0.12, 'r': 0.03}
    Z = {'v': 23.0, 'b': 22.5, 'l': 24.0, 'r': 22.8}
    matched = []
    for i in range(n):
        std = {'V_mag': V[i], 'B_mag': V[i] + BV[i], 'R_mag': V[i] - VR[i], 'U_mag': U[i], 'I_mag': np.nan}
        e = 0.005
        meas = {'V': {'m0': V[i] - T['v'] * BV[i] - Z['v'] + rng.normal(0, e), 'e': e},
                'B': {'m0': V[i] + BV[i] - T['b'] * BV[i] - Z['b'] + rng.normal(0, e), 'e': e},
                'L': {'m0': V[i] - T['l'] * BV[i] - Z['l'] + rng.normal(0, e), 'e': e},
                'R': {'m0': V[i] - VR[i] - T['r'] * VR[i] - Z['r'] + rng.normal(0, e), 'e': e}}
        if i < 3:
            meas['U'] = {'m0': U[i] - 21.0, 'e': e}             # too few U stars
        matched.append({'std': std, 'meas': meas})
    c = tr.fit_transforms(matched, cat_error=0.0)
    assert abs(c['Tv_bv']['value'] - T['v']) < 0.01 and abs(c['Tb_bv']['value'] - T['b']) < 0.01
    assert abs(c['Tl_bv']['value'] - T['l']) < 0.01 and abs(c['Tr_vr']['value'] - T['r']) < 0.02
    assert abs(c['Tl_bv']['zp'] - Z['l']) < 0.01
    # colour coefficient: (b-v)0 = (B-V)(1 - Tb + Tv) - const  ->  Tbv = 1/(1 - Tb + Tv)
    assert abs(c['Tbv']['value'] - 1.0 / (1 - T['b'] + T['v'])) < 0.01
    assert not c['Tu_ub']['ok'] and 'only 3' in c['Tu_ub']['why']
    assert 'Ti_vi' not in c                                  # no I list
    ci = tr.fit_transforms(matched, cat_error=0.0, bands=['I'])          # v5.5.4: I supplied, no star measured
    assert not ci['Ti_vi']['ok'] and 'only 0' in ci['Ti_vi']['why']
    narrow = [{'std': dict(m['std'], B_mag=m['std']['V_mag'] + 0.6), 'meas': m['meas']} for m in matched]
    assert not tr.fit_transforms(narrow, cat_error=0.0)['Tv_bv']['ok']      # no colour range
    # stored per instrument setup; a later fit keeps coefficients it did not redetermine
    s = inst.template("MWT test"); inst.save(s)
    res = {'coeffs': c, 'n_standards': n, 'n_matched': n, 'catalog': 'Landolt', 'cat_source': 'local copy',
           'field': {'ra': 13.9, 'dec': 0.8, 'radius': 25}, 'files': {}, 'n_measured': {}, 'k': {}, 'date': '2026-11-28'}
    tr.save_result(res, "MWT test")
    assert tr.setup_coeff("MWT test", "L") == (pytest.approx(c['Tl_bv']['value']), 'B-V')
    assert tr.setup_coeff("MWT test", "R")[1] == 'V-R' and tr.setup_coeff("MWT test", "I")[0] is None
    res2 = dict(res, coeffs={'Ti_vi': dict(c['Tv_bv'], colour='V-I')})
    tr.save_result(res2, "MWT test")
    t = inst.load("MWT test")['transforms']['coeffs']
    assert 'Tv_bv' in t and 'Ti_vi' in t and 'Tl_bv' in t
    assert tr.colour_index({'V_mag': 12.0, 'R_mag': 11.6}, 'R') == pytest.approx(0.4)


def test_apass_blocked_by_browser_check(tmp_path, monkeypatch):
    """v5.5.3: AAVSO archive behind a Cloudflare browser check (403/405) - clear message with the
    download page, field and APASS folder; automatic downloads pause afterwards."""
    import urllib.error
    from python import apass_dr10 as ad
    def blocked(params, timeout):
        raise urllib.error.HTTPError(ad.URL, 405, "Method Not Allowed", {}, None)
    monkeypatch.setattr(ad, "_http_post", blocked)
    monkeypatch.setattr(ad, "_RUNTIME", {'last': 0.0, 'failed_at': 0.0, 'failed_msg': ''})
    with pytest.raises(RuntimeError) as ei:
        ad.download_field(347.2141, 17.2158, 0.514, folder=str(tmp_path), force=True, log=lambda *a: None)
    msg = str(ei.value)
    assert "browser check" in msg and ad.PAGE in msg and str(tmp_path) in msg and "23:08:51" in msg
    assert ad._RUNTIME['failed_at'] > 0
    def challenge(params, timeout):
        return b"<html><title>Just a moment...</title></html>", ""
    monkeypatch.setattr(ad, "_http_post", challenge)
    with pytest.raises(RuntimeError) as ei:
        ad.download_field(10.0, 10.0, 0.3, folder=str(tmp_path), force=True, log=lambda *a: None)
    assert "browser check" in str(ei.value)


def test_combine_normal_points():
    """v5.6: normal (centroided) light-curve points combined without fixed position: groups of 4
    from 10 frames -> 4 + 4 + 2; time = middle of first start .. last end; flux-space weighted
    mean; error from the scatter; outliers left out; relative mode."""
    from python.faint_target import combine_results, groups_consecutive, group_time
    rng = np.random.default_rng(5)
    t0, exp = 2461000.5, 120.0
    res = []
    for k in range(10):
        jd = t0 + k * 150.0 / 86400.0                          # 120 s exposures every 150 s (mid-exposure times)
        m = 12.0 + rng.normal(0, 0.02)
        res.append({'file': f"f{k}.fits", 'jd': jd, 'hjd': jd + 0.001, 'exptime': exp, 'mag': m, 'mag_err': 0.02,
                    'check_mag': 11.5, 'airmass': 1.2, 'zp_avg': 22.0, 'zp_err': 0.01, 'n_ensemble': 4,
                    'ref_mags': {'A': 10.0}, 'flag': 'OK', 'snr': 50.0, 'fwhm': 3.0})
    groups = groups_consecutive(res, 4)
    assert [len(g) for g in groups] == [4, 4, 2]                # remainder combined too
    out = combine_results(res, groups, 'calibrated')
    assert len(out) == 3 and [o['n_frames'] for o in out] == [4, 4, 2]
    # time: middle between start of the first and end of the last exposure
    start = res[0]['jd'] - exp / 172800.0; end = res[3]['jd'] + exp / 172800.0
    assert abs(out[0]['jd'] - 0.5 * (start + end)) < 1e-9 and abs(out[0]['hjd'] - out[0]['jd'] - 0.001) < 1e-9
    assert abs(group_time(res[8:10])[0] - 0.5 * (res[8]['jd'] - exp / 172800 + res[9]['jd'] + exp / 172800)) < 1e-9
    # value and error: mean of 4 measurements of 0.02 -> ~0.01
    mean4 = -2.5 * np.log10(np.mean(10 ** (-0.4 * np.array([r['mag'] for r in res[:4]]))))
    assert abs(out[0]['mag'] - mean4) < 0.002 and 0.009 < out[0]['mag_err'] < 0.03
    assert out[0]['exptime'] == 480 and out[0]['t_span_min'] == pytest.approx((3 * 150 + 120) / 60.0, abs=0.01)
    # an outlier-flagged frame is left out
    res[1] = dict(res[1], mag=13.0, flag='OUTLIER')
    o2 = combine_results(res, groups, 'calibrated')[0]
    assert o2['n_frames'] == 3 and abs(o2['mag'] - 12.0) < 0.05
    # single-frame groups are returned unchanged
    assert combine_results(res, [[5]], 'calibrated')[0]['mag'] == res[5]['mag']
    # relative flux mode
    rel = [dict(r, flag='OK', flux=1.0 + 0.01 * k, flux_err=0.01, flux_unit='ratio', check_flux=0.5, check_flux_err=0.01)
           for k, r in enumerate(res)]
    o3 = combine_results(rel, [[0, 1, 2, 3]], 'relative')[0]
    assert abs(o3['flux'] - 1.015) < 1e-9 and o3['flux_unit'] == 'ratio' and abs(o3['check_flux'] - 0.5) < 1e-9


def test_viewer_zero_point_scales():
    """v5.6.1: the FITS viewer's live inspection names the values its zero point comes from and,
    when opened from Light Curves, gives the magnitude on both scales (catalogue / Light Curves
    values e.g. AAVSO). Numbers: V0536 Peg field (AAVSO sequence ~0.1 mag fainter than RefCat2)."""
    import types
    from python.fits_viewer import FITSViewer
    aavso = [12.082, 12.333, 12.493, 13.321, 13.544, 13.949]
    refcat = [11.964, 12.222, 12.374, 13.222, 13.435, 13.846]
    zp_true = 23.27
    stub = types.SimpleNamespace(ref_catalog="ATLAS refcat2", default_zp=23.4, on_the_spot_refs=[], initial_stars={'refs': []})
    for k, (a, c) in enumerate(zip(aavso, refcat)):
        ra, dec = 339.9 + 0.01 * k, 13.4
        stub.on_the_spot_refs.append({'cat_mag': c, 'inst_mag': a - zp_true, 'ra_deg': ra, 'dec_deg': dec})
        stub.initial_stars['refs'].append({'ra': ra + 0.2 / 3600, 'dec': dec, 'mag': a, 'src': 'AAVSO'})
    for name in ('_lc_mag_of', '_zp_sets', '_cal_lines'):
        setattr(stub, name, types.MethodType(getattr(FITSViewer, name), stub))
    (zc, nc), (zl, nl, src) = stub._zp_sets()
    assert nc == 6 and nl == 6 and src == 'AAVSO'
    assert abs(zl - zp_true) < 1e-9 and abs((zl - zc) - 0.109) < 0.01
    txt = stub._cal_lines(13.046 - zp_true)
    assert "ATLAS refcat2 values of 6 marked ref star(s)" in txt and "Light Curves values [AAVSO]" in txt
    assert "13.046" in txt and "differs by +0.1" in txt
    # opened without Light Curves values: only the catalogue line; nothing marked: default ZP named
    stub.initial_stars = None
    assert "Light Curves" not in stub._cal_lines(-10.0)
    stub.on_the_spot_refs = []
    assert "default ZP 23.400 from Settings" in stub._cal_lines(-10.0)


def test_light_curve_csv_archive_header(tmp_path):
    """v5.6.1: the light-curve CSV carries the comparison/check stars with the values used (e.g.
    AAVSO) and the catalogue's values (e.g. RefCat2) as '#' lines plus the catalogue-scale offset;
    Calibra's readers skip the lines."""
    from python.time_series import catalogue_offset, lc_header_lines
    from python import period_analysis as pam
    recs = []
    for k, (used, cat) in enumerate([(12.082, 11.964), (12.333, 12.222), (13.321, 13.222)]):
        r = {'role': 'ensemble', 'name': f"000-BNN-70{k}", 'ra': 339.9 + k * 0.01, 'dec': 13.4, 'mag_used': used,
             'source': 'AAVSO', 'colour_used': 0.6, 'cat_id': f"ATLAS {k}", 'cat_source': 'local copy', 'sep_arcsec': 0.2,
             'cat_U': np.nan, 'cat_B': cat + 0.6, 'cat_V': cat, 'cat_R': cat - 0.4, 'cat_I': cat - 0.8, 'cat_band': cat}
        recs.append(r)
    recs.append(dict(recs[0], role='check', name='000-BNN-712', mag_used=12.812, cat_band=12.719, cat_V=12.719))
    off, n = catalogue_offset(recs)
    assert n == 3 and abs(off - np.mean([11.964 - 12.082, 12.222 - 12.333, 13.222 - 13.321])) < 1e-12   # check star not used
    lines = lc_header_lines({'version': '5.6.1', 'written': 'now', 'target': 'V0536 Peg', 'filter': 'V',
                             'mode': 'calibrated', 'reference_catalogue': 'ATLAS refcat2'}, recs)
    assert all(l.startswith('#') for l in lines) and any('mag_catalogue = mag + -0.1' in l for l in lines)
    star_lines = [l for l in lines if l.startswith('# star:')]
    assert len(star_lines) == 4 and 'AAVSO' in star_lines[0] and '11.9640' in star_lines[0] and star_lines[-1].startswith('# star: check')
    p = tmp_path / "lc.csv"
    with open(p, 'w') as f:
        f.write("\n".join(lines) + "\n")
        f.write("file,hjd,mag,mag_err,mag_catalogue,flag\n")
        for k in range(10):
            f.write(f"f{k},{2461372.3 + k * 0.001},{13.0 + 0.01 * k},0.01,{12.89 + 0.01 * k},OK\n")
    lc = pam.read_light_curve(str(p))
    assert lc['time_col'] == 'hjd' and len(lc['rows']) == 10 and 'mag_catalogue' in lc['columns']


def _synthetic_grating_frame(k=1.99, ang=-1.5, x0=300.4, y0=420.6, dead_checker=False):
    """Zero order + first order (m=+1) with Balmer dips along the tilt, Gaussian profile."""
    rng = np.random.default_rng(1)
    ny, nx = 2400, 600
    img = rng.normal(1000.0, 8.0, (ny, nx)).astype(np.float32)
    a = np.radians(ang)
    ux, uy, vx, vy = np.sin(a), np.cos(a), np.cos(a), -np.sin(a)
    yy, xx = np.mgrid[0:ny, 0:nx]
    s = (xx - x0) * ux + (yy - y0) * uy
    t = (xx - x0) * vx + (yy - y0) * vy
    img += (30000.0 * np.exp(-(s ** 2 + t ** 2) / (2 * 2.0 ** 2))).astype(np.float32)
    lam = s / k
    cont = np.where((lam > 380) & (lam < 800), 400.0 * np.exp(-((lam - 520) / 150) ** 2), 0.0)
    for c in (656.28, 486.13, 434.05, 410.17):
        cont *= 1 - 0.4 * np.exp(-(lam - c) ** 2 / (2 * 2.5 ** 2))
    img += (cont * np.exp(-t ** 2 / (2 * 2.0 ** 2))).astype(np.float32)
    if dead_checker:
        img[(xx + yy) % 2 == 0] = 1000.0
    return img


def test_grating_spectrum_geometry_and_scale(tmp_path):
    """v5.7: zero order, tilt, Balmer-line scale and line marks of a slitless grating spectrum;
    the frame's dead checkerboard (MWT 2026-11-28) is detected and filled; CSV export."""
    from python import spectra as sp
    assert sp.is_grating('Grating') and sp.is_grating('Star Analyser 200') and sp.is_grating('SA100')
    assert not sp.is_grating('V') and not sp.is_grating('Red') and not sp.is_grating('')
    assert abs(sp.scale_for_binning(1.99, 2) - 0.995) < 1e-12
    for dead in (False, True):
        img = _synthetic_grating_frame(dead_checker=dead)
        res = sp.analyse(img, 303, 418, px_per_nm=1.95, tilt_guess=-0.5)
        assert res['dead_checkerboard'] == dead
        assert abs(res['x0'] - 300.4) < 0.3 and abs(res['y0'] - 420.6) < 0.3
        assert abs(res['angle'] + 1.5) < 0.15, res['angle']
        assert res['orders'][1]['status'] == 'ok' and res['orders'][-1]['status'] != 'ok'
        assert res['k_source'].startswith('Balmer') and abs(res['k'] - 1.99) < 0.01, (res['k'], res['k_source'])
        labels = {l['label'] for l in res['orders'][1]['lines']}
        assert {'Hβ', 'Hγ', 'Hα'} <= labels, labels
    p = tmp_path / "spec.csv"
    sp.write_csv(str(p), res, {'file': 'synthetic', 'star': 'test', 'ra_deg': 310.3, 'dec_deg': 45.1})
    rows = [l for l in open(p, encoding='utf-8') if not l.startswith('#')]
    assert rows[0].strip() == "order,pixel_from_m0,wavelength_nm,signal_adu,normalised,blended"
    first = [r.split(',') for r in rows[1:] if r.startswith('+1,')]
    assert first and abs(float(first[0][1]) / res['k'] - float(first[0][2])) < 0.01
    assert any(r.startswith('projection,') for r in rows)


def _crowded_grating_frame(k=0.8, seed=5):
    """Synthetic plate-solved grating frame (tilt 0: first orders along +y) with a row of bright isolated stars
    and a faint target whose spectrum runs 7 px beside the spectrum of a star 2 mag brighter."""
    from astropy.wcs import WCS
    rng = np.random.default_rng(seed)
    ny, nx = 1500, 1100
    img = 100 + rng.normal(0, 5, (ny, nx))
    yy, xx = np.mgrid[0:ny, 0:nx]
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crval = [150.0, 20.0]; w.wcs.crpix = [nx / 2, ny / 2]
    w.wcs.cdelt = [-1 / 3600, 1 / 3600]
    stars, truth = [], {}

    def add(x, y, m, name):
        a = 10 ** (-0.4 * (m - 10))
        r0 = slice(max(0, int(y) - 12), int(y) + 13), slice(max(0, int(x) - 12), int(x) + 13)
        img[r0] += 6000 * a * np.exp(-((xx[r0] - x) ** 2 + (yy[r0] - y) ** 2) / (2 * 1.5 ** 2))
        s = np.arange(int(k * 330), int(k * 1050))
        lam = s / k
        f = 3000 * a * np.exp(-((lam - 600) / 180) ** 2)            # ADU per column of the first order
        rows = (y + s).astype(int)
        ok = rows < ny
        cols = slice(max(0, int(x) - 15), int(x) + 16)
        prof = np.exp(-(xx[0, cols] - x) ** 2 / (2 * 2.5 ** 2)); prof /= prof.sum()
        img[rows[ok], cols] += f[ok, None] * prof[None, :]
        ra, dec = w.all_pix2world([[x, y]], 0)[0]
        stars.append({'cat_id': name, 'ra_deg': float(ra), 'dec_deg': float(dec), 'raw_G': m, 'V_mag': m + 0.1,
                      'B_mag': m + 0.6})
        truth[name] = (lam, f)

    for c in range(18):                       # bright isolated stars (geometry, profiles, response)
        add(70 + 55 * c + 0.3 * c, 90 + 18 * (c % 3), 9.0 + 0.05 * c, f"iso{c}")
    for c in range(12):                       # faint field stars
        add(95 + 80 * c, 640 + 30 * (c % 4), 14.5, f"faint{c}")
    add(530.0, 300.0, 12.0, 'target')         # faint target ...
    add(537.0, 420.0, 10.0, 'neighbour')      # ... and a brighter star 7 px beside, its spectrum overlapping
    return img, w, stars, truth


def test_crowded_field_deblending():
    """v5.17: field model of a plate-solved grating frame; a click on the zero order or on the spectrum
    selects the catalogued star; the deblended first order of a faint star beside a brighter spectrum is
    recovered where the single-star extraction is contaminated."""
    from python import spectra as sp, spectra_field as sf
    k = 0.8
    img, w, stars, truth = _crowded_grating_frame(k)
    fm = sf.FieldModel(img, w, stars, k, 0.0).build()
    assert fm.ok and fm.side == 1 and fm.n_geo >= 6 and fm.geo_rms < 0.5
    it = next(i for i, s in enumerate(fm.stars) if s['cat_id'] == 'target')
    assert fm.star_at(531, 301) == (it, 'zero order')
    assert fm.star_at(530.5, 300 + k * 600) == (it, 'first order')      # on the target's spectrum, not the neighbour's
    jn = next(i for i, s in enumerate(fm.stars) if s['cat_id'] == 'neighbour')
    assert fm.star_at(537.5, 420 + k * 600) == (jn, 'first order')
    res = fm.analyse_star(it, use_balmer=False)
    o = res['orders'][1]
    assert res['deblended'] and jn in res['neighbours'] and o['status'] == 'ok' and not o['saturated']
    lam_t, f_t = truth['target']
    band = (o['lam'] >= 480) & (o['lam'] <= 680)
    ratio = np.nanmedian(o['flux'][band] / np.interp(o['lam'][band], lam_t, f_t))
    assert abs(ratio - 1) < 0.12, ratio
    assert res['blend_frac'] == 0.0                       # 7 px apart: neighbours, but not blended (< 4 px)
    single = sp.analyse(img, 530, 300, px_per_nm=k, tilt_guess=0.0, auto_tilt=False, use_balmer=False)
    s1 = single['orders'][1]
    ratio1 = np.nanmedian(s1['flux'][(s1['lam'] >= 480) & (s1['lam'] <= 680)] /
                          np.interp(s1['lam'][(s1['lam'] >= 480) & (s1['lam'] <= 680)], lam_t, f_t))
    assert ratio1 > 1.5, ratio1                           # the single-star gate collects the neighbour's light
    s_, t_, im = fm.strip_image(it)
    assert im.shape == (len(t_), len(s_))
    tr, zs = fm.neighbour_traces(it)
    assert any(abs(np.median(tt) - 7) < 1.5 for _, tt, _ in tr)
    assert len(fm.isolated_with_colour()) >= 8


_PICKLES = os.environ.get('CALIBRA_PICKLES', r"C:\Astro\Catalogues\Pickles_1998")


@pytest.mark.skipif(not os.path.isfile(os.path.join(_PICKLES, 'dat_uvi', 'pickles_1.fits')),
                    reason="Pickles library not available locally")
def test_spectral_classification_recovers_template():
    """v5.7: a reddened Pickles template seen through an arbitrary smooth response is classified
    back (type, E(B-V) from the catalogue colour); the response follows from 'field stars'."""
    from python import spectral_class as sc
    tpl = sc.load_templates(_PICKLES)
    G = sc.GRID
    rng = np.random.default_rng(3)
    resp = np.exp(-((G - 540) / 160.0) ** 2)                      # instrument response (unknown to the fit)
    ext = sc.ccm(G)
    by = {t['sp']: t for t in tpl}

    def observe(t, E, snr=80):
        f = t['f'] * 10 ** (-0.4 * E * ext) * resp
        f = f / np.median(f) * 1e4
        return f + rng.normal(0, 1e4 / snr, f.size)
    field = [(G, observe(by[sp], 0.0), by[sp]['bv0']) for sp in ('A0V', 'F5V', 'G2V', 'K2V', 'M0V')]
    lr, n = sc.response(field, tpl)
    assert n == 5
    for sp, E in (('A5V', 0.0), ('G5V', 0.3), ('K4III', 0.1)):
        t = by[sp]
        c = sc.classify(G, observe(t, E), t['bv0'] + E, lr, tpl, snr=80)
        assert abs(c['teff'] - t['teff']) / t['teff'] < 0.08, (sp, c['sp'], c['teff'], t['teff'])
        assert abs(c['ebv'] - E) < 0.08, (sp, c['ebv'])


@pytest.mark.skipif(not os.path.isfile(os.path.join(_PICKLES, 'dat_uvi', 'pickles_1.fits')),
                    reason="Pickles library not available locally")
def test_spectral_classification_field_reddening():
    """v5.17.1: in a reddened field the response stars are dereddened with the field E(B-V) and every
    template gets that reddening; the type follows the spectrum, the catalogue colour is only checked."""
    from python import spectral_class as sc
    from python.spectrum_window import parse_ebv
    tpl = sc.load_templates(_PICKLES)
    G = sc.GRID
    rng = np.random.default_rng(4)
    resp = np.exp(-((G - 560) / 150.0) ** 2) * (1 + 0.3 * np.sin(G / 40.0))
    ext = sc.ccm(G)
    by = {t['sp']: t for t in tpl}
    E = 0.3

    def observe(t, e, snr=100):
        f = t['f'] * 10 ** (-0.4 * e * ext) * resp
        f = f / np.median(f) * 1e4
        return f + rng.normal(0, 1e4 / snr, f.size)
    field = [(G, observe(by[sp], E), by[sp]['bv0'] + E) for sp in ('B8V', 'A2V', 'F5V', 'G2V', 'K2V')]
    lr, n = sc.response(field, tpl, ebv=E)
    assert n == 5
    for sp in ('B8V', 'A0V', 'F2V', 'K0III'):
        t = by[sp]
        c = sc.classify(G, observe(t, E), t['bv0'] + E, lr, tpl, snr=100, ebv=E)
        assert abs(np.log10(c['teff'] / t['teff'])) < 0.05, (sp, c['sp'], c['teff'], t['teff'])
        assert c['ebv'] == E and c['ebv_source'] == 'field value' and 'differs' not in c['quality']
    c = sc.classify(G, observe(by['A0V'], E), 1.2, lr, tpl, snr=100, ebv=E)      # wrong catalogue colour
    assert c['sp'].startswith(('A', 'B9')) and 'differs' in c['quality'], (c['sp'], c['quality'])
    ct = sc.cmd_type(0.315 + 0.0, 0.315, tpl)                # (B-V)0 = 0: A0 V, ~9500 K
    assert ct['sp'] == 'A0V' and abs(ct['bv0']) < 1e-9 and 9000 < ct['teff'] < 10000 and not ct['edge']
    assert sc.cmd_type(1.0 + 0.3, 0.3)['sp'][0] == 'K' and sc.cmd_type(None, 0.3) is None
    assert parse_ebv('') is None and parse_ebv(' 0,315 ') == 0.315
    with pytest.raises(ValueError):
        parse_ebv('-1')



@pytest.mark.skipif(not os.path.isfile(os.path.join(_PICKLES, 'dat_uvi', 'pickles_1.fits')),
                    reason="Pickles library not available locally")
def test_spectral_classification_star_mask():
    """v5.17.2: per-star fit mask - blended wavelengths and no-data gaps (widened by 8 nm) are left out,
    spikes clipped; the deblending artefacts then no longer pull the type off."""
    from python import spectral_class as sc
    tpl = sc.load_templates(_PICKLES)
    G = sc.GRID
    rng = np.random.default_rng(4)
    resp = np.exp(-((G - 560) / 150.0) ** 2) * (1 + 0.3 * np.sin(G / 40.0))
    ext = sc.ccm(G)
    by = {t['sp']: t for t in tpl}
    E = 0.3

    def observe(t, e, snr=100):
        f = t['f'] * 10 ** (-0.4 * e * ext) * resp
        f = f / np.median(f) * 1e4
        return f + rng.normal(0, 1e4 / snr, f.size)
    field = [(G, observe(by[sp], E), by[sp]['bv0'] + E) for sp in ('B8V', 'A2V', 'F5V', 'G2V', 'K2V')]
    lr, _ = sc.response(field, tpl, ebv=E)
    blend = (G > 590) & (G < 700)
    m = sc.star_mask(G, np.where((G >= 500) & (G <= 512), np.nan, 1.0), blend=blend)
    assert not m[(G >= 492) & (G <= 520)].any() and not m[blend].any() and m[(G > 400) & (G < 480)].all()
    for sp in ('B8V', 'A0V', 'F2V'):
        t = by[sp]
        f = observe(t, E) * np.where(blend, 1 + 0.8 * (G - 590) / 110, 1.0)   # neighbour light, flagged
        f[(G >= 500) & (G <= 512)] = np.nan                                   # masked zero order
        f[(G > 494) & (G < 500)] *= 1.4
        f[(G > 512) & (G < 518)] *= 0.7                                       # steps at the gap edges
        f[(G > 440) & (G < 443)] *= 2.0                                       # spike
        old = sc.classify(G, f, None, lr, tpl, snr=100, ebv=E, blend=blend, masks=False)
        new = sc.classify(G, f, None, lr, tpl, snr=100, ebv=E, blend=blend)
        assert abs(np.log10(new['teff'] / t['teff'])) < 0.02, (sp, new['sp'])
        assert np.log10(old['teff'] / t['teff']) < -0.03, (sp, old['sp'])
        assert new['n_clipped'] > 0 and new['fit_frac'] < 0.6 and 'fitted' in new['quality']
    c = sc.classify(G, observe(by['A0V'], E), None, lr, tpl, snr=100, ebv=E)       # clean: nothing left out
    assert c['sp'] == 'A0V' and c['fit_frac'] > 0.95

def test_header_gain_check():
    """v5.7.1: setup gain vs the camera driver's EGAIN - warned once per combination; no warning
    when they agree; 'GAIN' (the camera's gain setting) is not taken as e-/ADU."""
    from python import noise
    noise._GAIN_WARNED.clear()
    msgs = []
    h = {'EGAIN': 0.2467, 'GAIN': 100, 'XBINNING': 1}
    assert noise.check_header_gain(1.27, h, out=msgs.append) is not None
    assert noise.check_header_gain(1.27, h, out=msgs.append) is None          # only once
    assert noise.check_header_gain(0.25, h, out=msgs.append) is None          # agrees within 25 %
    assert noise.check_header_gain(1.27, {'GAIN': 100}, out=msgs.append) is None   # no EGAIN
    m = noise.check_header_gain(1.27, dict(h, XBINNING=2), out=msgs.append)
    assert m and 'bin 2' in m and len(msgs) == 2
    assert noise.check_header_gain(1.0, dict(h, XBINNING=2), out=msgs.append) is None    # v5.21.1: averaging, 4 x EGAIN
    assert noise.check_header_gain(4.0, dict(h, XBINNING=4), out=msgs.append) is None    # 16 x EGAIN
    g, n = noise.effective_gain(0.25, h)                                       # still returns the setup value
    assert g == 0.25 and n == 1


def test_vsp_photometry_table_rc_ic(monkeypatch):
    """v5.7.2: AAVSO VSP photometry table with Rc and Ic columns (format of the AW Cep page,
    2026-11-29): values with errors, '&mdash;' where the chart has no value."""
    import io
    import urllib.request
    from python import calibration as cal
    html = (b"<table><thead><tr><th>AUID</th><th>RA</th><th>Dec</th><th>Label</th><th>B</th><th>V</th>"
            b"<th>B-V</th><th>Rc</th><th>Ic</th><th>Comments</th></tr></thead><tbody>"
            b"<tr><td>000-BKL-266</td><td>21:11:20.90 [317.83709717&deg;]</td><td>73:33:41.7 [73.56158447&deg;]</td>"
            b"<td>99</td><td>10.411 (0.063)29</td><td>9.872 (0.039)29</td><td>0.539 (0.074)</td><td>&mdash;</td>"
            b"<td>&mdash;</td><td></td></tr>"
            b"<tr><td>000-BKL-267</td><td>21:09:53.11 [317.47128296&deg;]</td><td>74:04:32.5 [74.07569122&deg;]</td>"
            b"<td>102</td><td>12.363 (0.036)29</td><td>10.151 (0.021)29</td><td>2.212 (0.042)</td>"
            b"<td>8.756 (0.021)29</td><td>7.468 (0.021)29</td><td></td></tr></tbody></table>")

    class _R(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass
    seen = {}

    def fake(req, timeout=None):
        seen['url'] = req.full_url
        return _R(html)
    monkeypatch.setattr(urllib.request, 'urlopen', fake)
    st = cal.fetch_aavso_chart_stars('AW Cep', 45, verbose=False)
    assert 'Rc=on' in seen['url'] and 'Ic=on' in seen['url']
    a, b = st
    assert a['auid'] == '000-BKL-266' and a['name'] == '000-BKL-266' and a['R_mag'] is None and a['I_mag'] is None and a['V_err'] == 0.039
    assert (b['V_mag'], b['B_mag'], b['R_mag'], b['I_mag'], b['R_err']) == (10.151, 12.363, 8.756, 7.468, 0.021)


def test_two_band_transformation(tmp_path):
    """v5.8: V + R light curves -> target V-R per point and transformed V, R (closed-form solution
    of X = b + T*C); the run's own transformation term is removed first."""
    from python import two_band as tb
    TV, TR = 0.033, -0.173
    comps = [('c1', 11.0, 10.5, 0.6), ('c2', 12.0, 10.7, 1.4)]      # name, V, R, B-V; V-R 0.5 / 1.3
    cbar = np.mean([v - r for _, v, r, _ in comps])

    def write(path, band, times, mags, T_used=0.0, tc=0.0, colour_used=None):
        lines = ["# Calibra 5.8 light curve - X Cep - written now",
                 f"# target=X Cep, target_ra=1:00:00, target_dec=+70:00:00, filter={band}, mode=calibrated, "
                 f"target_colour={tc}, transformation={'YES' if T_used else 'NO'}, coefficient={T_used}, chart=X1, "
                 "reference_catalogue=ATLAS refcat2",
                 "# star_columns: role,name,..."]
        for n, v, r, bv in comps:
            cu = colour_used[n] if colour_used else (v - r if band == 'R' else bv)
            lines.append(f"# star: ensemble,{n},1.0,70.0,{v if band == 'V' else r:.4f},AAVSO,{cu:.4f},id,,,{v},{r},,local,0.1")
        lines.append("file,hjd,mag,mag_err,airmass")
        for i, (t, m) in enumerate(zip(times, mags)):
            lines.append(f"f{i}.fts,{t},{m},0.01,1.3")
        path.write_text("\n".join(lines) + "\n")
        return str(path)

    t = 2461370.4 + np.arange(5)
    C = np.array([3.0, 3.3, 3.6, 3.2, 2.9])
    V = np.array([15.0, 15.4, 15.9, 15.3, 14.8])
    R = V - C
    aV = V - TV * (C - cbar)                                    # untransformed (run without transformation)
    # R run WITH its own transformation (T 0.1, assumed colour 1.0, colours used = V-R)
    aR = R - TR * (C - cbar)
    mR = aR + 0.1 * (1.0 - cbar)
    fV = write(tmp_path / "v.csv", 'V', t, aV)
    fR = write(tmp_path / "r.csv", 'R', t + 0.02, mR, T_used=0.1, tc=1.0)
    res = tb.solve(tb.read_lc(fV), tb.read_lc(fR), T=(TV, TR), window=0.5)
    assert res['pair'] == ('V', 'R')
    rv, rr = res['bands']['V']['rows'], res['bands']['R']['rows']
    assert len(rv) == len(rr) == 5
    assert np.allclose([r['mag'] for r in rv], V, atol=1e-6)
    assert np.allclose([r['mag'] for r in rr], R, atol=1e-6)
    assert np.allclose([r['V-R'] for r in rv], C, atol=1e-6)
    # coefficient derivation from the colour coefficient Tvr = 1/(1 - Tv_vr + Tr_vr)
    t1, t2, note = tb.coefficients({'Tr_vr': TR, 'Tvr': 1.0 / (1 - TV + TR)}, ('V', 'R'))
    assert abs(t1 - TV) < 1e-9 and 'derived' in note
    out = tb.write(res, str(tmp_path), 'X Cep')
    assert set(out) == {'V', 'R'} and all(os.path.exists(p) for p in out.values())
    assert tb.read_lc(out['R'])['band'] == 'R'
    # v5.9: the pair is part of the file names (V from B+V and from V+R must not overwrite each other)
    assert all('_2band_VR_' in os.path.basename(p) for p in out.values())
    reps = tb.aavso_reports(res, str(tmp_path), 'X Cep', 'TEST', '5.9')
    assert set(reps) == {'V', 'R'} and all('_2band_VR_' in p for p in reps.values())
    txt = open(reps['R']).read()
    assert '#TRANS=YES' in txt and ',R,YES,STD,' in txt
    png = tb.save_plot(res, 'X Cep', str(tmp_path))
    assert os.path.exists(png) and tb.colour_quality(res) < 1.0
    # v5.9: one submission file with both bands, GROUP = night
    sub, n, used = tb.submission_report({'V': res, 'R': res}, str(tmp_path), 'X Cep', 'TEST', '5.9')
    lines = [l for l in open(sub).read().splitlines() if not l.startswith('#')]
    assert n == 10 and len(lines) == 10 and used == {'V': ('V', 'R'), 'R': ('V', 'R')}
    f = [l.split(',') for l in lines]
    assert {x[4] for x in f} == {'V', 'R'} and all(x[5] == 'YES' for x in f)
    groups = {x[12] for x in f}
    assert len(groups) == 5 and all(len(g) == 5 for g in groups)          # 5 nights -> 5 groups
    for x in f:                                                          # V and R of a night share the group
        assert sum(1 for y in f if y[12] == x[12]) == 2
    assert abs(float(f[0][2]) - (V[0] if f[0][4] == 'V' else R[0])) < 1e-3
    # a point without a partner within the window is left out
    fV2 = write(tmp_path / "v2.csv", 'V', np.append(t, t[-1] + 10), np.append(aV, 15.0))
    res2 = tb.solve(tb.read_lc(fV2), tb.read_lc(fR), T=(TV, TR))
    assert res2['bands']['V']['n_out'] == 1


def test_fits_viewer_catalogue_value_of_image_band():
    """v5.8: the live measurement shows the catalogue value of the image's band first."""
    from python.fits_viewer import FITSViewer as FitsViewer

    class _V:
        def __init__(self, b):
            self.b = b

        def _band(self):
            return self.b
    star = {'V_mag': 12.0, 'B_mag': 12.8, 'R_mag': 11.5, 'I_mag': None}
    txt = FitsViewer._cat_mag_lines(_V('R'), star, extra=('V',))
    assert txt.splitlines() == ['Catalog R: 11.500', 'Catalog V: 12.000']
    assert FitsViewer._cat_mag_lines(_V('V'), star, extra=('V', 'B')).splitlines() == ['Catalog V: 12.000', 'Catalog B: 12.800']
    assert FitsViewer._cat_mag_lines(_V('I'), star).splitlines()[0] == 'Catalog I: N/A'


def test_two_band_upper_limits(tmp_path):
    """v5.9.2: upper limits of a band are kept, transformed as limits (never used as colour partners)
    and written as '<mag' to the submission file."""
    from python import two_band as tb

    def write(path, band, rows):
        lines = ["# test", f"# target=X, target_ra=0, target_dec=0, filter={band}, mode=calibrated, target_colour=0, "
                 "transformation=NO, coefficient=0.0, chart=na, reference_catalogue=x",
                 "# star: ensemble,c1,1.0,70.0,11.0,AAVSO,0.6,id,,11.6,11.0,10.5,,x,0.1",
                 "# star: ensemble,c2,1.0,70.1,12.0,AAVSO,1.4,id,,13.4,12.0,10.7,,x,0.1",
                 "file,hjd,mag,mag_err,upper_limit,mag_limit,airmass"]
        lines += [f"f{i},{t},{m},{e},{ul},{lim},1.2" for i, (t, m, e, ul, lim) in enumerate(rows)]
        path.write_text("\n".join(lines) + "\n")
        return str(path)
    fB = write(tmp_path / "b.csv", 'B', [(2461372.30, 18.5, 0.3, False, 'nan'), (2461373.40, 'nan', 'nan', True, 18.08)])
    fV = write(tmp_path / "v.csv", 'V', [(2461372.31, 16.4, 0.05, False, 'nan'), (2461373.41, 16.4, 0.05, False, 'nan')])
    B, V = tb.read_lc(fB), tb.read_lc(fV)
    assert [r['upper_limit'] for r in B['rows']] == [False, True]
    res = tb.solve(B, V, T=(0.09, 0.018))
    rb = res['bands']['B']['rows']
    assert len(rb) == 2 and rb[1]['upper_limit'] and np.isnan(rb[1]['mag_err'])
    # a fainter instrumental limit gives a fainter transformed limit
    assert rb[1]['mag_limit'] > 18.08
    assert len(res['bands']['V']['rows']) == 1          # the limit is no colour partner for V
    sub, n, _ = tb.submission_report({'B': res, 'V': res}, str(tmp_path), 'X', 'TEST', 'x')
    body = [l for l in open(sub).read().splitlines() if not l.startswith('#')]
    assert any(',<' in l and ',B,' in l and ',na,' in l for l in body) and n == 3


def test_aavso_report_no_commas_in_fields(tmp_path):
    """v5.9.3: AAVSO rejected a submission file because a note contained a comma (16 columns instead
    of 15). Every text field is cleaned; every data line has exactly 15 fields."""
    from python.time_series import save_aavso_report
    rows = [{'hjd': 2461372.3, 'mag': 12.3, 'mag_err': 0.02, 'airmass': 1.2, 'notes': 'two-band B-V, target colour',
             'cname': 'A,B', 'group': '61372'},
            {'hjd': 2461373.4, 'mag': np.nan, 'mag_err': np.nan, 'upper_limit': True, 'mag_limit': 18.1, 'n_frames': '2'}]
    p = str(tmp_path / 'r.txt')
    save_aavso_report(rows, p, 'X, Cep', 'B', 'TEST', notes='a, b', chart='X1,2', trans='YES')
    data = [l for l in open(p).read().splitlines() if not l.startswith('#')]
    assert len(data) == 2 and all(l.count(',') == 14 for l in data)
    assert data[0].startswith('X; Cep,') and 'target colour' in data[0] and ',<18.100,na,' in data[1]


def test_cluster_cmd_combine_saturation_and_exposures():
    """v5.10: series with different exposure times - saturated measurements are dropped per frame,
    stars found only in some frames are added, a star saturated everywhere is left out."""
    from python import cluster_cmd as cc

    def star(ra, m, sat=False, near=False, snr=200.0):
        return {'ra': ra, 'dec': 10.0, 'x': 1.0, 'y': 1.0, 'r': 0.5, 'm': m, 'e': 1.0857 / snr, 'snr': snr,
                'sat': sat, 'near_sat': near, 'blend': False, 'edge': False}
    d = 1.0 / 3600.0
    good = [star(10 + k * 10 * d, -7.0 + 0.1 * k) for k in range(6)]
    long_ = {'file': 'long.fts', 'exptime': 60.0, 'stars': good + [
        star(10 + 100 * d, -10.0, sat=True),            # A: saturated in the long frame
        star(10 + 110 * d, -10.5, sat=True),            # B: saturated in both
        star(10 + 120 * d, -4.0, snr=8.0),              # C: faint, only in the long frame
        star(10 + 130 * d, -6.0)]}                      # extra stars -> long frame is the reference
    short = {'file': 'short.fts', 'exptime': 10.0, 'stars': [dict(s, m=s['m'] + 0.05) for s in good] + [
        star(10 + 100 * d, -9.95),                      # A measured fine (offset +0.05)
        star(10 + 110 * d, -10.45, sat=True),
        star(10 + 140 * d, -11.0)]}                     # D: only in the short frame (not detected in long)
    out = cc.combine_band([short, long_], log=lambda *a: None)
    by = {round((s['ra'] - 10) / d): s for s in out}
    assert abs(by[100]['m'] - (-10.0)) < 1e-6 and by[100]['n'] == 1 and not by[100]['sat']
    assert by[110]['sat'] and not np.isfinite(by[110]['m'])
    assert by[120]['n'] == 1 and abs(by[120]['m'] + 4.0) < 1e-9
    assert 140 in by and abs(by[140]['m'] - (-11.05)) < 1e-6           # short frame shifted to the reference
    assert all(by[k * 10]['n'] == 2 for k in range(6))
    pairs = cc.pair_bands(out, out)
    assert all(np.isfinite(p['b1']) for p in pairs) and len(pairs) == len(out) - 1


def test_cluster_cmd_calibration_members_and_cuts(tmp_path):
    """v5.10: zero points and colour coefficients (setup and fitted) are recovered from synthetic
    catalogue stars; member list file, member marking and the cuts."""
    from python import cluster_cmd as cc
    rng = np.random.default_rng(1)
    T1, T2, Z1, Z2 = 0.09, 0.02, 18.9, 19.3
    stars = []
    for k in range(60):
        V = 11 + 5 * rng.random(); C = -0.1 + 1.8 * rng.random(); B = V + C
        b1, b2 = B - Z1 - T1 * C, V - Z2 - T2 * C
        stars.append({'ra': 100 + k * 1e-3, 'dec': 20.0, 'r': k * 0.1, 'x': 0, 'y': 0, 'b1': b1, 'b2': b2,
                      'e1': 0.005, 'e2': 0.005, 'n1': 1, 'n2': 1, 'sat': k == 3, 'blend': False, 'edge': False,
                      'cat1': B if k % 2 == 0 else np.nan, 'cat2': V if k % 2 == 0 else np.nan, 'true': (B, V)})
    stars[10]['cat1'] += 0.5                                           # a variable / wrong catalogue value
    info = cc.calibrate(stars, 'B', 'V', mode='setup', coeffs=(T1, T2), log=lambda *a: None)
    assert abs(info['Z1'] - Z1) < 1e-3 and abs(info['Z2'] - Z2) < 1e-3 and info['n'] == 29   # 30 with catalogue values - outlier
    assert all(abs(s['X1'] - s['true'][0]) < 1e-3 and abs(s['X2'] - s['true'][1]) < 1e-3 for s in stars)
    info = cc.calibrate(stars, 'B', 'V', mode='field', log=lambda *a: None)
    assert info['mode'] == 'field' and abs(info['T1'] - T1) < 0.01 and abs(info['T2'] - T2) < 0.01
    assert cc.setup_pair_coeffs({'Tv_vr': 0.03, 'Tvr': 1.25}, 'V', 'R')[1] == pytest.approx(0.03 - 1 + 0.8)
    info = cc.calibrate(stars[:4], 'B', 'V', mode='setup', coeffs=(T1, T2), log=lambda *a: None)
    assert info['mode'] == 'instrumental'
    # member list (semicolon separated, sexagesimal not needed) -> marking -> cuts
    p = tmp_path / 'm.csv'
    p.write_text("# members\nCluster;RA_ICRS;DE_ICRS;proba\n" +
                 "".join(f"NGC_1;{100 + k * 1e-3:.6f};20.0;{0.3 if k == 2 else 0.9}\n" for k in range(0, 20)) +
                 "OTHER;100.0500;20.0;1.0\n")
    mem = cc.read_member_file(str(p))
    assert len(mem) == 21 and cc.cluster_names(mem)[0] == ('NGC_1', 20)
    assert cc.mark_members(stars, mem, 'NGC 1') == 20
    cc.calibrate(stars, 'B', 'V', mode='setup', coeffs=(T1, T2), log=lambda *a: None)
    m = cc.select(stars, {'members_only': True, 'prob_min': 0.5, 'no_sat': True})
    assert m.sum() == 18                                                # 20 - low probability - saturated
    m = cc.select(stars, {'mag_max': 13.0, 'col_min': 0.5, 'r_max': 3.0})
    assert all(stars[i]['X2'] <= 13 and stars[i]['C'] >= 0.5 and stars[i]['r'] <= 3 for i in np.where(m)[0])
    out = tmp_path / 'cmd.csv'
    cc.write_csv(str(out), stars, m, dict(info, band1='B', band2='V'))
    rows = list(csv.DictReader(l for l in open(out) if not l.startswith('#')))
    assert len(rows) == 60 and 'B-V' in rows[0] and sum(r['selected'] == '1' for r in rows) == m.sum()


def test_cluster_cmd_main_sequence_fit(tmp_path):
    """v5.11: a synthetic cluster on the built-in main sequence (E(B-V) = 0.45, (m-M)0 = 11.0) plus
    evolved stars is fitted back; absolute magnitudes, spectral classes and the CSV."""
    from python import cluster_cmd as cc
    rng = np.random.default_rng(3)
    seq = cc.read_sequence()
    E, DM0 = 0.45, 11.0
    stars = []
    for k in range(80):
        c0 = -0.2 + 1.1 * rng.random()
        mv = float(np.interp(c0, seq['bv'], seq['mv']))
        stars.append({'ra': 10 + k * 1e-3, 'dec': 5.0, 'r': 1.0, 'C': c0 + E + rng.normal(0, 0.01),
                      'X2': mv + DM0 + 3.315 * E + rng.normal(0, 0.03), 'eX2': 0.02, 'eC': 0.02,
                      'X1': np.nan, 'eX1': 0.02, 'member': True, 'prob': 1.0, 'plx': 1000 / 1584.9 - 0.017})
    for k in range(6):                                                   # giants / evolved: far above
        stars.append({'ra': 11 + k * 1e-3, 'dec': 5.0, 'r': 1.0, 'C': 1.6, 'X2': 12.0, 'eX2': 0.02, 'eC': 0.02,
                      'X1': np.nan, 'eX1': 0.02, 'member': True, 'prob': 1.0, 'plx': np.nan})
    mask = np.ones(len(stars), bool)
    fit = cc.fit_main_sequence(stars, mask, 'B', 'V', 'V', nboot=30)
    assert abs(fit['E_BV'] - E) < 0.03 and abs(fit['dm0'] - DM0) < 0.08
    assert abs(fit['dist_pc'] / 1584.9 - 1) < 0.05 and abs(fit['dist_ly'] / fit['dist_pc'] - 3.26156) < 1e-6
    assert fit['n_used'] >= 75 and not any(s['fit_used'] for s in stars[80:])
    s0 = min(stars[:80], key=lambda s: abs(s['C'] - E))                 # dereddened colour ~0 -> A0V-ish
    assert s0['spt'][0] in 'AB' and abs(s0['M_abs'] - np.interp(s0['C0'], seq['bv'], seq['mv'])) < 0.15
    fixed = cc.fit_main_sequence(stars, mask, 'B', 'V', 'V', E_fixed=0.45, nboot=10)
    assert fixed['E_fixed'] and abs(fixed['dm0'] - DM0) < 0.05
    plx = cc.parallax_distance(stars, mask)
    assert plx[2] == 80 and abs(plx[3] - 1584.9) < 1
    txt = "\n".join(cc.fit_lines(fit, stars, mask, plx, 'Test'))
    assert 'light years' in txt and 'Gaia check' in txt
    p = tmp_path / 'fit.csv'
    n = cc.write_fit_csv(str(p), stars, mask, fit, {'band1': 'B', 'band2': 'V', 'catalogue': 'x'}, 'Test')
    rows = list(csv.DictReader(l for l in open(p) if not l.startswith('#')))
    assert n == len(rows) == 86 and {'M_V', 'spectral_class', '(B-V)0', 'ra_hms', 'used_in_fit'} <= set(rows[0])
    q = tmp_path / 'seq.csv'                                             # own sequence file
    q.write_text("spt,bv,mv\nB5,-0.17,-1.2\nA0,0.0,1.1\nF0,0.30,2.6\nG0,0.59,4.4\n")
    assert len(cc.read_sequence(str(q))['bv']) == 4


def test_cluster_cmd_close_pairs_and_small_aperture(tmp_path):
    """v5.12: close companions are detected (photutils >= 3.0 drops stars within 2.5 FWHM of a brighter
    one by default) and flagged as close pairs; the small aperture with aperture correction gives the
    same magnitudes as the normal aperture for isolated stars."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from python import cluster_cmd as cc
    rng = np.random.default_rng(5)
    n = 260
    yy, xx = np.mgrid[0:n, 0:n]
    img = rng.normal(1000.0, 10.0, (n, n))
    sig = 1.0                                                            # FWHM 2.35 px

    def add(x, y, flux):
        img[:] += flux / (2 * np.pi * sig ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig ** 2))
    iso = []
    for gx in range(25, 240, 30):
        for gy in range(25, 240, 30):
            if (gx, gy) not in ((115, 115), (145, 145)):
                f = 10 ** rng.uniform(3.7, 4.7)
                add(gx + 0.3, gy + 0.2, f); iso.append((gx + 0.3, gy + 0.2))
    add(115.0, 115.0, 40000); add(121.0, 115.0, 30000)                   # close pair, 6 px = 2.6 FWHM
    add(145.0, 145.0, 40000); add(150.0, 145.0, 200)                     # faint (5.6 mag) neighbour: no close pair
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crval = [10.0, 20.0]; w.wcs.crpix = [n / 2, n / 2]
    w.wcs.cdelt = [-1 / 3600, 1 / 3600]
    h = w.to_header(); h['EXPTIME'] = 10.0; h['FILTER'] = 'V'
    p = tmp_path / 'f.fits'
    fits.PrimaryHDU(img.astype(np.float32), header=h).writeto(p)
    ra0, dec0 = w.all_pix2world(n / 2, n / 2, 0)
    big = cc.measure_frame(str(p), float(ra0), float(dec0), 3.0, detect_fwhm=3.5, fwhm_factor=2.5, gain=1.0,
                           saturation=1e9, log=lambda *a: None)
    small = cc.measure_frame(str(p), float(ra0), float(dec0), 3.0, detect_fwhm=3.5, fwhm_factor=2.5, gain=1.0,
                             saturation=1e9, small_aperture=1.2, log=lambda *a: None)

    def at(fr, x, y):
        return min(fr['stars'], key=lambda s: np.hypot(s['x'] - 1 - x, s['y'] - 1 - y))
    a, b = at(big, 115, 115), at(big, 121, 115)
    assert np.hypot(a['x'] - b['x'], a['y'] - b['y']) > 5 and a['blend'] and b['blend']     # both found, flagged
    assert not at(big, 145, 145)['blend']
    assert sum(s['blend'] for s in big['stars']) == 2
    assert small['n_apcorr'] >= 5 and small['apcorr'] < 0
    d = [at(small, x, y)['m'] - at(big, x, y)['m'] for x, y in iso]
    assert abs(np.median(d)) < 0.005 and np.std(d) < 0.02


def test_cluster_cmd_psf_photometry(tmp_path):
    """v5.13: PSF photometry (method='psf') - isolated stars agree with the true fluxes, a close pair
    (1.3 FWHM) is measured correctly where the aperture is far off, a star hidden next to a brighter one
    is found in the residual image, and a crowded clump does not make it slow."""
    import time
    from astropy.io import fits
    from astropy.wcs import WCS
    from python import cluster_cmd as cc
    rng = np.random.default_rng(7)
    n = 300
    yy, xx = np.mgrid[0:n, 0:n]
    img = np.full((n, n), 1000.0)
    sig = 1.0                                                            # FWHM 2.35 px
    truth = []

    def add(x, y, flux):
        img[:] += flux / (2 * np.pi * sig ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig ** 2))
        truth.append((x, y, flux))
    iso = []
    for gx in range(25, 290, 30):
        for gy in range(25, 290, 30):
            if 100 < gx < 200 and 100 < gy < 200:
                continue
            add(gx + rng.uniform(-.5, .5), gy + rng.uniform(-.5, .5), 10 ** rng.uniform(3.8, 4.8)); iso.append(len(truth) - 1)
    add(130.0, 130.0, 40000); add(133.0, 130.3, 20000)                   # close pair, 3 px = 1.3 FWHM
    add(170.0, 130.0, 40000); add(172.0, 131.5, 4000)                    # hidden: 2.5 px, 2.5 mag fainter
    for _ in range(60):                                                   # clump
        add(150 + rng.normal(0, 8), 175 + rng.normal(0, 8), 10 ** rng.uniform(3.0, 4.3))
    img = rng.poisson(img).astype(float)
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crval = [10.0, 20.0]; w.wcs.crpix = [n / 2, n / 2]
    w.wcs.cdelt = [-1 / 3600, 1 / 3600]
    h = w.to_header(); h['EXPTIME'] = 10.0; h['FILTER'] = 'V'
    p = tmp_path / 'f.fits'
    fits.PrimaryHDU(img.astype(np.float32), header=h).writeto(p)
    ra0, dec0 = w.all_pix2world(n / 2, n / 2, 0)
    kw = dict(detect_fwhm=3.5, fwhm_factor=2.5, gain=1.0, saturation=1e9, log=lambda *a: None)
    ap = cc.measure_frame(str(p), float(ra0), float(dec0), 3.0, **kw)
    t0 = time.time()
    ps = cc.measure_frame(str(p), float(ra0), float(dec0), 3.0, method='psf', **kw)
    assert time.time() - t0 < 60
    assert ps['method'] == 'psf' and ps['n_apcorr'] >= 5

    def at(fr, k):
        x, y, _ = truth[k]
        s = min(fr['stars'], key=lambda s: np.hypot(s['x'] - 1 - x, s['y'] - 1 - y))
        return s if np.hypot(s['x'] - 1 - x, s['y'] - 1 - y) < 1.0 else None

    def mtrue(k):
        return -2.5 * np.log10(truth[k][2] / 10.0)
    d = [at(ps, k)['m'] - mtrue(k) for k in iso]
    assert abs(np.median(d)) < 0.01 and np.std(d) < 0.02
    kp = [i for i, t in enumerate(truth) if t[:2] in ((130.0, 130.0), (133.0, 130.3))]
    for k in kp:
        assert abs(at(ps, k)['m'] - mtrue(k)) < 0.05
    assert max(abs(at(ap, k)['m'] - mtrue(k)) for k in kp if at(ap, k)) > 0.15
    kh = [i for i, t in enumerate(truth) if t[:2] == (172.0, 131.5)][0]
    s = at(ps, kh)
    assert s is not None and abs(s['m'] - mtrue(kh)) < 0.15


def test_cluster_cmd_robust_fit_field_stars_and_csv(tmp_path):
    """v5.13: a nearby cluster (E(B-V) = 0.04, (m-M)0 = 5.65) in a large field: many background stars
    below the sequence pull the clipped median (distance too long); the robust fit (peak of the
    distribution) recovers the distance and E; a spectral-type range works with a fixed E; the main CSV
    carries the spectral classes."""
    from python import cluster_cmd as cc
    rng = np.random.default_rng(11)
    seq = cc.read_sequence()
    E, DM0 = 0.04, 5.65
    stars = []

    def add(c, v, member):
        stars.append({'ra': 56 + len(stars) * 1e-4, 'dec': 24.0, 'r': 1.0, 'x': 1.0, 'y': 1.0, 'C': c, 'X2': v,
                      'X1': v + c, 'eX1': 0.02, 'eX2': 0.02, 'eC': 0.02, 'b1': -5.0, 'b2': -5.0, 'n1': 1, 'n2': 1,
                      'sat': False, 'blend': False, 'member': member, 'prob': 1.0 if member else np.nan})
    for _ in range(90):
        c0 = -0.15 + 1.3 * rng.random()
        add(c0 + E + rng.normal(0, 0.015), float(np.interp(c0, seq['bv'], seq['mv'])) + DM0 + 3.315 * E
            + rng.normal(0, 0.05), True)
    for _ in range(250):                                                  # field: 1.5 - 4 mag below
        c0 = 0.3 + 0.9 * rng.random()
        add(c0 + 0.1 * rng.random(), float(np.interp(c0, seq['bv'], seq['mv'])) + DM0 + 1.5 + 2.5 * rng.random(),
            False)
    mask = np.ones(len(stars), bool)
    med = cc.fit_main_sequence(stars, mask, 'B', 'V', 'V', E_fixed=E, nboot=10)
    rob = cc.fit_main_sequence(stars, mask, 'B', 'V', 'V', estimator='mode', nboot=20)
    assert med['dm0'] - DM0 > 0.5                                         # median pulled down by the field
    assert abs(rob['dm0'] - DM0) < 0.15 and abs(rob['E_BV'] - E) < 0.06
    af = cc.fit_main_sequence(stars, mask, 'B', 'V', 'V', E_fixed=E, estimator='mode', spt_range=('A0', 'F9'),
                              nboot=10)
    assert abs(af['dm0'] - DM0) < 0.15 and af['spt_range'][0].startswith('A') and af['spt_range'][1][0] in 'FG'
    assert 'spectral types A' in "\n".join(cc.fit_lines(af, stars, mask))
    assert cc.spt_number('A0') == 20 and cc.spt_number('g2.5') == 42.5 and cc.spt_number('x') is None
    p = tmp_path / 'cmd.csv'
    cc.write_csv(str(p), stars, mask, {'band1': 'B', 'band2': 'V'}, fit=rob)
    rows = list(csv.DictReader(l for l in open(p) if not l.startswith('#')))
    assert {'spectral_class', 'M_V', '(B-V)0', 'used_in_fit'} <= set(rows[0])
    assert sum(1 for r in rows[:90] if r['spectral_class']) >= 80
    cc.write_csv(str(p), stars, mask, {'band1': 'B', 'band2': 'V'})         # without a fit: no such columns
    assert 'spectral_class' not in open(p).read()


def test_cluster_cmd_member_cache_and_fit_speed(tmp_path, monkeypatch):
    """v5.13.1: a cached member list of a larger circle is reused (no online query) and filtered to the
    smaller circle; the robust main-sequence fit of several hundred stars takes seconds, not a minute."""
    import time
    from python import cluster_cmd as cc
    monkeypatch.setattr(cc, '_cache_dir', lambda: str(tmp_path))
    f = tmp_path / 'members_HR23_10.000_+20.000_10.0.csv'
    rows = ["cluster,ra,dec,prob,gmag,bp_rp,plx,id"] + [f"X,{10 + dx:.5f},20.0,1.0,12,0.5,1.0,{i}"
                                                         for i, dx in enumerate((0.0, 0.05, 0.1, 0.15))]
    f.write_text("\n".join(rows) + "\n")

    def no_query(*a, **k):
        raise AssertionError("online query although the cache covers the circle")
    monkeypatch.setattr(cc, '_vizier_query', no_query)
    mem, p = cc.fetch_members(10.0, 20.0, 5.0, 'HR23', log=lambda *a: None)
    assert p == str(f) and len(mem) == 2                 # 0 and 3' from the centre; 6' and 8.5' outside
    rng = np.random.default_rng(2)
    seq = cc.read_sequence()
    stars = []
    for k in range(600):
        c0 = -0.1 + 1.3 * rng.random()
        off = 0.0 if k < 200 else 1.0 + 3 * rng.random()
        stars.append({'C': c0 + 0.1, 'X2': float(np.interp(c0, seq['bv'], seq['mv'])) + 8.0 + 0.33 + off,
                      'X1': np.nan, 'eX2': 0.02, 'eX1': 0.02, 'eC': 0.02})
    t0 = time.time()
    fit = cc.fit_main_sequence(stars, np.ones(600, bool), 'B', 'V', 'V', estimator='mode')
    assert time.time() - t0 < 10 and abs(fit['dm0'] - 8.0) < 0.15


def test_cluster_cmd_zams_sequence():
    """v5.14: built-in ZAMS (PARSEC) - monotonic, fainter than the mean dwarfs for B-F stars; a young
    cluster on the ZAMS is recovered with it, while the mean dwarf sequence puts it too far."""
    from python import cluster_cmd as cc
    z, m = cc.read_sequence('ZAMS'), cc.read_sequence()
    assert 'PARSEC' in z['source'] and np.all(np.diff(z['bv']) > 0) and np.all(np.diff(z['mv']) > 0)
    assert z['spt'][0].startswith('B') and z['spt'][-1].startswith('K')
    assert 0.3 < np.interp(0.1, z['bv'], z['mv']) - np.interp(0.1, m['bv'], m['mv']) < 0.7
    assert abs(np.interp(1.0, z['bv'], z['mv']) - np.interp(1.0, m['bv'], m['mv'])) < 0.15
    rng = np.random.default_rng(4)
    E, DM0 = 0.04, 5.65
    stars = []
    for _ in range(80):
        c0 = -0.1 + 0.7 * rng.random()                                     # B8 - G0
        stars.append({'C': c0 + E + rng.normal(0, 0.01), 'X1': np.nan, 'eX1': 0.02, 'eX2': 0.02, 'eC': 0.02,
                      'X2': float(np.interp(c0, z['bv'], z['mv'])) + DM0 + 3.315 * E + rng.normal(0, 0.04)})
    mask = np.ones(len(stars), bool)
    fz = cc.fit_main_sequence(stars, mask, 'B', 'V', 'V', E_fixed=E, seq=z, estimator='mode', nboot=10)
    fm = cc.fit_main_sequence(stars, mask, 'B', 'V', 'V', E_fixed=E, seq=m, estimator='mode', nboot=10)
    assert abs(fz['dm0'] - DM0) < 0.06 and fm['dm0'] - DM0 > 0.2
    assert 'ZAMS: valid for unevolved stars' in "\n".join(cc.fit_lines(fz, stars, mask))


def test_cluster_cmd_equal_exposure_series(tmp_path):
    """v5.15: frames of the same exposure time are stacked for the detection and their signal is summed -
    stars below the single-frame limit are found and measured without bias, a frame with lower
    transparency is scaled, and the combined frame counts all frames."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from python import cluster_cmd as cc
    rng = np.random.default_rng(11)
    n = 260
    yy, xx = np.mgrid[0:n, 0:n]
    sig = 1.2
    stars = []
    for gx in range(20, 250, 22):
        for gy in range(20, 250, 22):
            k = len(stars)
            flux = 10 ** rng.uniform(4.0, 4.8) if k % 3 == 0 else 10 ** rng.uniform(2.85, 3.0)
            stars.append((gx + rng.uniform(-.4, .4), gy + rng.uniform(-.4, .4), flux))
    shifts = [(0, 0), (3, -2), (-2, 4), (5, 1)]
    trans = [1.0, 0.97, 1.0, 0.85]
    paths = []
    for i, ((dx, dy), tr) in enumerate(zip(shifts, trans)):
        img = np.full((n, n), 500.0)
        for x, y, f in stars:
            img += tr * f / (2 * np.pi * sig ** 2) * np.exp(-((xx - x - dx) ** 2 + (yy - y - dy) ** 2) / (2 * sig ** 2))
        img = rng.poisson(img).astype(np.float32)
        w = WCS(naxis=2)
        w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crval = [10.0, 20.0]
        w.wcs.crpix = [n / 2 + dx, n / 2 + dy]; w.wcs.cdelt = [-1 / 3600, 1 / 3600]
        h = w.to_header(); h['EXPTIME'] = 10.0; h['FILTER'] = 'V'
        p = tmp_path / f's{i}.fits'
        fits.PrimaryHDU(img, header=h).writeto(p)
        paths.append(str(p))
    assert cc.frame_exptime(paths[0]) == 10.0
    w0 = WCS(fits.getheader(paths[0]))
    ra0, dec0 = (float(v) for v in w0.all_pix2world(n / 2, n / 2, 0))
    log = lambda *a: None
    kw = dict(detect_fwhm=3.0, fwhm_factor=2.0, gain=1.0, saturation=1e9, log=log)
    R = 1.9
    single = cc.measure_frame(paths[0], ra0, dec0, R, **kw)
    det = cc.stack_detect(paths, ra0, dec0, R, detect_sigma=5.0, detect_fwhm=3.0, log=log)
    assert det is not None and det[2]['n_frames'] == 4
    ms = [cc.measure_frame(p, ra0, dec0, R, positions=(det[0], det[1]), **kw) for p in paths]
    comb = cc.combine_equal(ms, log=log)
    assert comb['n_frames'] == 4 and comb['n_apcorr'] == 0
    sc = comb['scales']
    assert abs(sc[3] / sc[0] - 1 / 0.85) < 0.03

    def find(fr, x, y):
        best = min(fr['stars'], key=lambda s: np.hypot(s['x'] - 1 - x, s['y'] - 1 - y))
        return best if np.hypot(best['x'] - 1 - x, best['y'] - 1 - y) < 1.5 else None
    inside = [(x, y, f) for x, y, f in stars if np.hypot(x - n / 2, y - n / 2) < R * 60 - 8]
    faint = [s for s in inside if s[2] < 1500]
    bright = [s for s in inside if s[2] > 5000]
    n1 = sum(find(single, x, y) is not None for x, y, _ in faint)
    nc = sum(find(comb, x, y) is not None for x, y, _ in faint)
    assert nc >= n1 + 5 and nc >= 0.8 * len(faint)
    zb = np.median([find(comb, x, y)['m'] + 2.5 * np.log10(f / 10.0) for x, y, f in bright])
    df = [find(comb, x, y)['m'] + 2.5 * np.log10(f / 10.0) - zb for x, y, f in faint if find(comb, x, y)]
    assert abs(np.median(df)) < 0.05
    eb = np.median([find(comb, x, y)['e'] for x, y, _ in bright])
    e1 = np.median([find(single, x, y)['e'] for x, y, _ in bright])
    assert eb < 0.8 * e1



def test_cluster_cmd_core_calibration_and_metal_poor_isochrones():
    """v5.18: catalogue stars in a crowded core (measured too bright) pull the zero points; they are detected
    against the distance from the centre and left out with r_min; built-in metal-poor PARSEC isochrones."""
    from python import cluster_cmd as cc
    rng = np.random.default_rng(3)
    T1, T2, Z1, Z2 = 0.09, 0.02, 21.1, 21.5
    stars = []
    for k in range(600):
        r = 10 * np.sqrt(rng.random()) if k >= 200 else 2.0 * rng.random()        # a third in the core
        V = 12 + 5 * rng.random(); C = 0.3 + 1.0 * rng.random(); B = V + C
        bias = -0.5 * (1 - r / 2.0) if r < 2.0 else 0.0                           # core: blended, too bright
        b1, b2 = B - Z1 - T1 * C + bias, V - Z2 - T2 * C + bias
        stars.append({'ra': 0, 'dec': 0, 'r': r, 'x': 0, 'y': 0, 'b1': b1 + rng.normal(0, 0.01),
                      'b2': b2 + rng.normal(0, 0.01), 'e1': 0.01, 'e2': 0.01, 'n1': 1, 'n2': 1, 'sat': False,
                      'blend': False, 'edge': False, 'cat1': B, 'cat2': V})
    log = lambda *a: None
    info = cc.calibrate(stars, 'B', 'V', mode='setup', coeffs=(T1, T2), log=log)
    assert info['radial']['offset'] > 0.1 and 1.5 < info['radial']['r_ok'] < 3.0
    assert any('centre' in n and 'Distance from' in n for n in info['notes'])
    assert info['Z2'] > Z2 - 0.06                       # pulled, but not by all of the core bias
    info = cc.calibrate(stars, 'B', 'V', mode='setup', coeffs=(T1, T2), r_min=2.5, log=log)
    assert abs(info['Z1'] - Z1) < 0.01 and abs(info['Z2'] - Z2) < 0.01 and info['r_min'] == 2.5
    assert any("only beyond 2.5'" in n for n in info['notes'])
    m = cc.select(stars, {'r_min': '2.5'})
    assert m.sum() == sum(1 for s_ in stars if s_['r'] >= 2.5)
    out = [dict(s_, r=5 + s_['r']) for s_ in stars[200:]]       # an open cluster: no core, no note
    info = cc.calibrate(out, 'B', 'V', mode='setup', coeffs=(T1, T2), log=log)
    assert info['radial']['offset'] < 0.02 and not any('centre' in n for n in info['notes'])
    mhs = cc.builtin_metallicities()
    assert mhs[0] == 0.0 and -2.2 in mhs and -0.4 in mhs and len(mhs) == 11
    assert cc.parse_mh('\u22121,4') == -1.4 and cc.parse_mh('0.0 (solar)') == 0.0 and cc.parse_mh('') is None
    iso = cc.read_isochrones(mh=-1.4)
    assert '[M/H] -1.4' in iso['source'] and abs(iso['ages'].max() - 10.1) < 1e-6 and iso['ages'].min() <= 9.0
    assert cc.read_isochrones(mh=0.0)['source'] == cc.ISO_SOURCE
    rgb = {}
    for mh in (-2.2, -0.4):                              # metal-poor giant branch is bluer
        c0, mv, lab, mass = cc.isochrone_curve(cc.read_isochrones(mh=mh), 10.1, 'B', 'V', 'V')[:4]
        g = lab == 3
        rgb[mh] = float(np.interp(0.0, mv[g][::-1], c0[g][::-1]) if mv[g][0] > mv[g][-1] else np.interp(0.0, mv[g], c0[g]))
    assert rgb[-0.4] - rgb[-2.2] > 0.25, rgb
    with pytest.raises(ValueError):
        cc.read_isochrones(mh=-3.0)

def test_cluster_cmd_messier_names(tmp_path, monkeypatch):
    """v5.16: Messier and common names are translated to the Hunt & Reffert names (M 37 -> NGC 2099)."""
    from python import cluster_cmd as cc
    assert cc.cluster_aliases('M 37')[0] == 'NGC 2099'
    assert cc.cluster_aliases('m37')[0] == 'NGC 2099' and cc.cluster_aliases('Messier 45')[0] == 'Melotte 22'
    assert cc.cluster_aliases('Pleiades')[0] == 'Melotte 22' and cc.cluster_aliases('h Per')[0] == 'NGC 869'
    assert cc.cluster_aliases('NGC 7790') == ['NGC 7790'] and cc.cluster_aliases('M 31') == ['M 31']
    monkeypatch.setattr(cc, '_cache_dir', lambda: str(tmp_path))
    (tmp_path / 'clusters_HR23.csv').write_text(
        "name,all_names,ra,dec,r50,rt,n,plx,dist_pc\nNGC_2099,NGC_2099;OCL_?,88.07,32.54,6.9,30.4,1,0.7,1402\n",
        encoding='utf-8')
    info = cc.cluster_info('M 37', log=lambda *a: None)
    assert info and info['name'] == 'NGC_2099' and abs(info['r50'] - 6.9) < 1e-6


def test_cluster_cmd_isochrone_age(tmp_path):
    """v5.16: built-in PARSEC isochrones; the age of a synthetic cluster drawn from a 500 Myr isochrone
    (with field stars and errors) is recovered with the reddening/distance of the main-sequence fit;
    a CMD 3.x isochrone file is read; the age appears in the text and the plot."""
    from python import cluster_cmd as cc
    isos = cc.read_isochrones()
    assert len(isos['ages']) > 60 and isos['ages'][0] < 6.7 and isos['ages'][-1] > 10.0 and 'PARSEC' in isos['source']
    to5, to1 = (cc.isochrone_turnoff(isos, np.log10(a * 1e6), 'B', 'V', 'V') for a in (500, 1000))
    assert -0.7 < to5['M'] < -0.3 and to1['M'] > to5['M'] and 2.5 < to5['mass'] < 3.0
    rng = np.random.default_rng(5)
    E, DM0 = 0.30, 10.5
    c, m, lab, mass, la = cc.isochrone_curve(isos, np.log10(500e6), 'B', 'V', 'V')
    stars = []
    for _ in range(260):                                           # members along the isochrone, M_V < 4
        j = rng.integers(0, len(c))
        if m[j] > 4.0:
            continue
        stars.append({'C': c[j] + E + rng.normal(0, 0.02), 'X2': m[j] + DM0 + 3.315 * E + rng.normal(0, 0.03)})
    for _ in range(25):                                            # unrelated stars
        stars.append({'C': rng.uniform(0.2, 1.5), 'X2': rng.uniform(11, 15)})
    for s in stars:
        s.update(X1=s['C'] + s['X2'], eX1=0.02, eX2=0.02, eC=0.03)
    mask = np.ones(len(stars), bool)
    fit = cc.fit_main_sequence(stars, mask, 'B', 'V', 'V', E_fixed=E, estimator='mode', nboot=5)
    fit = dict(fit, dm0=DM0, dm_app=DM0 + 3.315 * E)              # test the age part with the true distance
    res = cc.fit_age(stars, mask, fit, isos, nboot=10)
    assert abs(res['logage'] - np.log10(500e6)) < 0.08, res['logage']
    txt = "\n".join(cc.age_lines(res, fit))
    assert 'AGE (isochrone fit' in txt and 'Turn-off of this isochrone' in txt
    fx = cc.fit_age(stars, mask, fit, isos, age_fixed=1000)
    assert fx['fixed'] and abs(fx['age_myr'] - 1000) < 60
    # CMD 3.x file format (whitespace, '#' header with the column names, label 0 and 8 left out)
    p = tmp_path / 'iso.dat'
    lines = ["# File generated by CMD 3.9", "# Zini MH logAge Mini int_IMF Mass logL logTe logg label Umag Bmag Vmag Rmag Imag"]
    for age in (8.0, 9.0):
        for k in range(8):
            lab_ = 0 if k == 0 else (8 if k == 7 else 1)
            lines.append(f"0.0060 -0.4 {age} {0.5 + k * 0.3} 1 1 0 3.8 4 {lab_} {9 - k} {8.5 - k} {8 - k} {7.6 - k} {7.2 - k}")
    p.write_text("\n".join(lines) + "\n", encoding='utf-8')
    f2 = cc.read_isochrones(str(p))
    assert list(f2['ages']) == [8.0, 9.0] and len(f2['iso'][8.0]['V']) == 6 and 'Z = 0.0060' in f2['source']
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    fig = Figure(figsize=(11, 11))
    cc.plot(fig, stars, mask, {'band1': 'B', 'band2': 'V', 'mag_band': 2}, fit=dict(fit, iso=res))
    labels = [t.get_text() for ax in fig.axes if ax.get_legend() for t in ax.get_legend().get_texts()]
    assert any(l.startswith('isochrone') for l in labels) and any(l.startswith('turn-off') for l in labels)


def test_psf_core_background_refinement_and_negative_flux_model():
    """v5.19: a star cluster core with steep unresolved light: the coarse background map leaves the stars
    near the centre too bright; the background refined from the residual image recovers them, stars outside
    the core are unchanged. Blank forced positions next to stars (negative fits) no longer make the
    neighbours run away with more passes (model bookkeeping)."""
    from python import psf_phot
    rng = np.random.default_rng(5)
    n = 420
    yy, xx = np.mgrid[0:n, 0:n]
    sig = 2.0                                                              # FWHM 4.7 px
    core = 600.0 * np.exp(-((xx - 210) ** 2 + (yy - 210) ** 2) / (2 * 25.0 ** 2))
    img = np.full((n, n), 1000.0) + core
    truth = []
    for gx in range(20, 410, 30):
        for gy in range(20, 410, 30):
            x, y = gx + rng.uniform(-2, 2), gy + rng.uniform(-2, 2)
            f = 10 ** rng.uniform(4.3, 5.1)
            img += f / (2 * np.pi * sig ** 2) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sig ** 2))
            truth.append((x, y, f))
    img = rng.poisson(img).astype(float)
    T = np.array(truth)
    xs, ys = T[:, 0], T[:, 1]
    pk = img[np.round(ys).astype(int), np.round(xs).astype(int)]
    rr = np.hypot(xs - 210, ys - 210)
    inner, outer = rr < 30, rr > 120
    res = {}
    for ref in (False, True):
        p = psf_phot.psf_photometry(img, xs, ys, pk, 2.355 * sig, iterate=False, refine_bkg=ref,
                                    phot_radius=1.2 * 2.355 * sig, log=lambda *a: None)
        res[ref] = p['flux'] / T[:, 2]
    assert np.median(res[False][inner]) > 1.10                 # coarse map: core stars too bright
    assert abs(np.median(res[True][inner]) - 1) < 0.04         # refined
    assert abs(np.median(res[True][outer]) - np.median(res[False][outer])) < 0.005
    # blank forced positions 2 FWHM from real stars: fluxes stay sane with many passes
    bx = xs[outer][:20] + 9.0; by = ys[outer][:20]
    X = np.concatenate((xs, bx)); Y = np.concatenate((ys, by))
    P = np.concatenate((pk, img[np.round(by).astype(int), np.round(bx).astype(int)]))
    p7 = psf_phot.psf_photometry(img, X, Y, P, 2.355 * sig, iterate=False, passes=7, phot_radius=1.2 * 2.355 * sig,
                                 log=lambda *a: None)
    r7 = p7['flux'][:len(xs)] / T[:, 2]
    assert np.all(np.abs(r7[outer] - 1) < 0.15) and abs(np.median(r7[outer]) - 1) < 0.03
    assert np.all(np.abs(p7['flux'][len(xs):]) < 0.1 * np.median(T[:, 2]))


def test_combine_equal_frame_weights():
    """v5.19: a star whose flux drops in one frame (light taken by a close neighbour; low flux = small
    error) no longer pulls the combined flux low - weights per frame, not per star and frame."""
    from python import cluster_cmd as cc

    def frame(fl):
        stars = []
        for i, (f, e) in enumerate(fl):
            stars.append({'idx': i, 'flux': f, 'flux_err': e, 'snr': f / e, 'sat': False, 'near_sat': False,
                          'blend': False, 'edge': False, 'ra': 10.0, 'dec': 20.0 + i / 3600, 'x': 1.0, 'y': 1.0 + i,
                          'r': 1.0, 'peak': 100.0, 'qfit': np.nan})
        return {'exptime': 60.0, 'apcorr': 0.0, 'stars': stars, 'band': 'V', 'file': 'f', 'airmass': 1.2, 'fwhm': 4.0}
    base = [(20000.0, 150.0)] * 5 + [(1000.0 + 50 * k, 50.0) for k in range(15)]
    frames = []
    for j in range(4):
        fl = list(base)
        fl.append((1000.0, 50.0) if j != 1 else (100.0, 15.0))         # star 20: one frame with stolen light
        frames.append(frame(fl))
    c = cc.combine_equal(frames, log=lambda *a: None)
    s = {q['idx']: q for q in c['stars']}
    assert abs(60 * s[20]['flux'] - 775.0) < 30             # ~ mean of 1000, 100, 1000, 1000 (old: ~420); per second
    assert abs(60 * s[7]['flux'] - 1100.0) < 1 and abs(60 * s[7]['flux_err'] - 25.0) < 1


def test_joint_positions():
    """v5.19: one star list for both bands: union of the stack detections; fainter detections only if both
    bands show them and they are not next to a listed star."""
    from python import cluster_cmd as cc
    ra0, dec0 = 100.0, -20.0
    a = 1 / 3600 / np.cos(np.radians(dec0))
    V = (np.array([ra0, ra0 + 20 * a, ra0 + 40 * a]), np.array([dec0, dec0, dec0]))
    B = (np.array([ra0 + 0.5 * a, ra0 + 60 * a]), np.array([dec0, dec0]))              # 1st same as V's 1st
    lo_B = (np.array([ra0 + 100 * a, ra0 + 120 * a, ra0 + 23 * a]), np.array([dec0, dec0, dec0]))
    lo_V = (np.array([ra0 + 100.4 * a, ra0 + 140 * a, ra0 + 23 * a]), np.array([dec0, dec0, dec0]))
    ra, de, info = cc.joint_positions([V, B], ra0, dec0, confirm=[lo_B, lo_V], sep_arcsec=6.0)
    assert info['n_union'] == 4 and info['n_confirmed'] == 1           # 100": both bands; 23": next to 20"
    assert len(ra) == 5


def _synthetic_gc(feh=-1.8, E=0.08, dm0=15.0, n_rgb=300, n_hb=60, to=False, seed=4):
    from python import cluster_cmd as cc, globular_fit as gf
    rng = np.random.default_rng(seed)
    isos = cc.read_isochrones(None, mh=feh + gf.ALPHA_MH)
    c, m, lab, _, _ = cc.isochrone_curve(isos, 10.1, 'B', 'V', 'V')
    dmV = dm0 + cc.EXTINCTION['V'] * E
    stars = []

    def add(c0, M, e=0.02):
        V_ = M + dmV + rng.normal(0, e); C_ = c0 + E + rng.normal(0, e)
        stars.append({'X2': V_, 'X1': V_ + C_, 'C': C_, 'eC': e * 1.4, 'eX2': e, 'eX1': e, 'r': 5.0,
                      'ra': 0.0, 'dec': 0.0, 'sat': False, 'blend': False})
    g = np.where(lab == 3)[0]
    g = g[(m[g] < 2.5) & (m[g] > -2.8)]
    for k in rng.choice(g, n_rgb):
        add(c[k], m[k])
    for _ in range(n_hb):
        add(rng.uniform(-0.05, 0.4), gf.mv_hb(feh) + rng.normal(0, 0.04))
    if to:
        g = np.where(np.isin(lab, [1, 2]))[0]
        g = g[m[g] < 6.0]
        for k in rng.choice(g, 900):
            add(c[k], m[k], 0.015)
    for _ in range(60):                                          # field stars
        add(rng.uniform(0.3, 1.4), rng.uniform(-1, 4))
    return stars, dmV


def test_globular_cluster_fit(tmp_path):
    """v5.19: synthetic globular cluster from the PARSEC [M/H] -1.6 isochrone (12.6 Gyr) with a blue HB
    at M_V(HB) = 0.16 [Fe/H] + 0.84: HB level, [Fe/H] with E(B-V) fixed, E(B-V) with [Fe/H] fixed, the
    distance; no turn-off -> expected turn-off and exposure factor; with turn-off stars -> age."""
    from python import globular_fit as gf
    stars, dmV = _synthetic_gc()
    mask = np.ones(len(stars), bool)
    g = gf.fit_globular(stars, mask, E_fixed=0.08)
    assert g['kind'] == 'gc' and abs(g['V_HB'] - (gf.mv_hb(-1.8) + dmV)) < 0.04
    assert abs(g['feh'] + 1.8) < 0.15
    assert abs(g['dist_pc'] / 10000.0 - 1) < 0.04
    g2 = gf.fit_globular(stars, mask, feh_fixed=-1.8)
    assert abs(g2['E_BV'] - 0.08) < 0.015
    a = g['age']
    assert not a['reached'] and abs(a['V_TO_expected'] - (dmV + 3.5)) < 0.6 and a['factor'] > 1
    txt = "\n".join(gf.gc_lines(g, 'test'))
    assert 'DISTANCE' in txt and 'turn-off is expected' in txt
    from python import cluster_cmd as cc                    # CSV: hb_star column, globular-cluster header
    for s_ in stars:
        s_.update(x=0.0, y=0.0, b1=0.0, b2=0.0, n1=1, n2=1)
    cc.write_csv(str(tmp_path / 'all.csv'), stars, mask, {'band1': 'B', 'band2': 'V'}, fit=g)
    t = (tmp_path / 'all.csv').read_text(encoding='utf-8')
    assert '# globular-cluster fit' in t and ',hb_star' in t
    assert cc.write_fit_csv(str(tmp_path / 'fit.csv'), stars, mask, g, {'band1': 'B', 'band2': 'V'}) == len(stars)
    t = (tmp_path / 'fit.csv').read_text(encoding='utf-8')
    rows = [l for l in t.splitlines() if not l.startswith('#')]
    assert rows[0].endswith('hb_star') and sum(r.endswith(',1') for r in rows[1:]) == sum(bool(s_.get('hb')) for s_ in stars)
    g3 = gf.fit_globular(stars, mask)                       # both free: runs, with the degeneracy note
    assert any('degenerate' in n for n in g3['notes'])
    stars, dmV = _synthetic_gc(to=True, seed=6)
    g4 = gf.fit_globular(stars, np.ones(len(stars), bool), E_fixed=0.08)
    assert g4['age']['reached'] and 9.5 < g4['age']['age_gyr'] < 16.5
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    gf.plot_gc(Figure().add_subplot(111), stars, np.ones(len(stars), bool), g4, {})
    try:
        gf.fit_globular(stars, np.ones(len(stars), bool), band1='V', band2='R', mag_band='R')
        assert False
    except ValueError:
        pass


def test_lc_autofill_target_and_last_submission(tmp_path):
    """v5.20: variable name from OBJECT / file name; the newest AAVSO submission of the variable gives
    the ensemble AUIDs and the check star (GCVS zero padding ignored, other stars' files ignored)."""
    import os, time
    from python import lc_autofill as la
    assert la.name_from_object('AW Cep B', 'B') == 'AW Cep' and la.name_from_object('', 'B') == ''
    assert la.name_from_filename('RAW-V0530 Cep-1402-20261127@195911-030S-B4-B.fts') == 'V0530 Cep'
    assert la.name_from_filename('2026-04-13_22-03-17_Bmag_-10.00_120.00s_0006.fits') == ''
    files = [{'path': 'x/V0530 Cep-1402-20261213@1-030S-B4-B.fts', 'object': ' B', 'filter': 'B'},
             {'path': 'x/a.fts', 'object': 'V530 Cep V', 'filter': 'V'},
             {'path': 'x/V0530 Cep-1402-20261213@2-030S-B4-I.fts', 'object': 'V0530 Cep I', 'filter': 'I'}]
    assert la.var_key(la.target_from_files(files)) == la.var_key('V530 Cep') == 'v530cep'
    head = "#TYPE=Extended\n#OBSCODE=X\n#DELIM=,\n#NAME,DATE,MAG,MERR,FILT,TRANS,MTYPE,CNAME,CMAG,KNAME,KMAG,AMASS,GROUP,CHART,NOTES\n"
    def row(name, filt, notes, cname='ENSEMBLE', kname='000-AAA-009'):
        return f"{name},2461388.3,12.0,0.01,{filt},YES,STD,{cname},na,{kname},11.0,1.3,1,na,{notes}\n"
    old = tmp_path / 'aavso_V0530_Cep_2026-11-27.txt'
    old.write_text(head + row('V0530 Cep', 'V', 'Ensemble of 2- 000-AAA-001 000-AAA-002'))
    sub = tmp_path / 'sub' / 'aavso_V0530_Cep_multiband_submission_2026-12-13.txt'
    sub.parent.mkdir()
    sub.write_text(head + row('V0530 Cep', 'B', 'Ensemble of 3- 000-AAA-001 000-AAA-003 000-AAA-004 | two-band B-V')
                   + row('V0530 Cep', 'V', 'Ensemble of 3- 000-AAA-001 000-AAA-003 000-AAA-004 | x'))
    other = tmp_path / 'aavso_V0530_Cas_2026-12-14.txt'                 # another star, newer
    other.write_text(head + row('V0530 Cas', 'V', 'Ensemble of 1- 000-ZZZ-001'))
    t = time.time()
    os.utime(old, (t - 1000, t - 1000)); os.utime(sub, (t - 10, t - 10)); os.utime(other, (t, t))
    d = la.find_last_submission('V530 Cep', [str(tmp_path)])
    assert d and d['path'] == str(sub) and d['name'] == 'V0530 Cep'
    ens, chk = la.comparison_stars(d, 'V')
    assert ens == ['000-AAA-001', '000-AAA-003', '000-AAA-004'] and chk == '000-AAA-009'
    single = tmp_path / 'aavso_RY_Cep_2026-12-01.txt'                    # one comparison star (CNAME)
    single.write_text(head + row('RY Cep', 'V', 'na', cname='000-BBB-001', kname='000-BBB-002'))
    assert la.comparison_stars(la.find_last_submission('RY Cep', [str(tmp_path)]), 'V') == (['000-BBB-001'], '000-BBB-002')
    assert la.find_last_submission('HU Aqr', [str(tmp_path)]) is None


def test_lc_autofill_own_record(tmp_path):
    """v5.20.1: Calibra's own record of the stars used, independent of where the reports are moved."""
    from python import lc_autofill as la
    h = str(tmp_path / 'cache' / 'lc_star_history.json')
    assert la.last_use(h, 'CM Cas') is None
    la.record_use(h, 'CM Cas', 'B', ['000-BLB-143', '000-BLB-144', '000-BLB-150'], '000-BLB-150', 'x.txt', when=100)
    la.record_use(h, 'CM Cas', 'V', ['000-BLB-143'], '', 'y.txt', when=200)
    r = la.last_use(h, 'cm cas')
    assert r['mtime'] == 200 and r['path'] == 'y.txt' and r['name'] == 'CM Cas'
    ens, chk = la.comparison_stars(r, 'B')
    assert ens == ['000-BLB-143', '000-BLB-144'] and chk == '000-BLB-150'
    assert la.comparison_stars(r, 'V') == (['000-BLB-143'], '')
    assert la.last_use(h, 'V0530 Cep') is None


def test_neighbour_correction_catalogue_and_psf():
    """v5.21: light of a neighbour at 1.2 FWHM removed from the target (catalogue subtraction, PSF photometry)."""
    import numpy as np
    from astropy.wcs import WCS
    from python import neighbours as nb
    rng = np.random.default_rng(1)
    ny = nx = 300
    fwhm, sky = 3.0, 100.0
    s = fwhm / 2.3548
    yy, xx = np.mgrid[0:ny, 0:nx]

    def star(x, y, f):
        return f / (2 * np.pi * s * s) * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * s * s))
    zp = 25.0                                        # m = zp - 2.5 log10(total flux)
    img = np.full((ny, nx), sky)
    refs = [(40 + 55 * i, 40 + 55 * j) for i in range(5) for j in range(5) if not (i == 2 and j == 2)]
    for (x, y) in refs:
        img += star(x, y, 10 ** (-0.4 * (13.0 - zp)))
    xt, yt, xn, yn = 150.0, 150.0, 150.0 + 1.2 * fwhm, 150.0
    img += star(xt, yt, 10 ** (-0.4 * (16.0 - zp))) + star(xn, yn, 10 ** (-0.4 * (16.5 - zp)))
    img = rng.normal(img, np.sqrt(img))
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crpix = [151, 151]; w.wcs.crval = [100.0, 50.0]
    w.wcs.cdelt = [-1 / 3600, 1 / 3600]
    ra_n, dec_n = w.pixel_to_world_values(xn, yn)
    ra_t, dec_t = w.pixel_to_world_values(xt, yt)
    field = [{'ra': float(ra_n), 'dec': float(dec_n), 'mag': 16.5}, {'ra': float(ra_t), 'dec': float(dec_t), 'mag': 16.0}]
    r_ap = 1.5 * fwhm
    from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry

    def ap(x, y):
        a = CircularAperture((x, y), r_ap); an = CircularAnnulus((x, y), r_ap + 6, r_ap + 11)
        bk = np.median(an.to_mask(method='center').get_values(img))
        return float(aperture_photometry(img, a)['aperture_sum'][0] - bk * a.area)
    items = [{'x': x, 'y': y, 'flux': ap(x, y), 'err': 10.0, 'mag_std': 13.0, 'fixed': False} for (x, y) in refs]
    items.append({'x': xt, 'y': yt, 'flux': ap(xt, yt), 'err': 10.0, 'fixed': True})
    zp_ap = nb.frame_zero_point(items[:-1])
    m_ap = zp_ap - 2.5 * np.log10(items[-1]['flux'])
    assert m_ap < 15.7                               # the neighbour makes the target ~0.4 mag too bright
    out, info = nb.adjust('catalogue', img, w, items, list(range(len(refs))), field, r_ap, fwhm)
    m_cat = zp_ap - 2.5 * np.log10(out[-1]['flux'])
    assert abs(m_cat - 16.0) < 0.12, m_cat           # Moffat model on purely Gaussian stars: ~0.08 too bright
    assert out[0]['flux'] == items[0]['flux']        # isolated comparison star unchanged
    out, info = nb.adjust('psf', img, w, items, list(range(len(refs))), field, r_ap, fwhm, gain=1.0,
                          saturation=1e9, key=None)
    zp_psf = nb.frame_zero_point([dict(items[k], flux=out[k]['flux']) for k in range(len(refs))])
    m_psf = zp_psf - 2.5 * np.log10(out[-1]['flux'])
    assert abs(m_psf - 16.0) < 0.05, m_psf
    assert 0.0 <= nb.enclosed_fraction(1.2 * fwhm, r_ap, fwhm) < nb.enclosed_fraction(0.0, r_ap, fwhm) <= 1.0


def test_aavso_notes_per_row(tmp_path):
    """v5.21.1: a combined normal run writes the forced-photometry note only on its fixed-position
    points (per-row 'notes'); averaged points keep the general note."""
    from python.time_series import save_aavso_report
    base = {'jd': 2461349.3, 'hjd': 2461349.3, 'mag': 14.3, 'mag_err': 0.02, 'flag': 'OK', 'n_frames': 4,
            'airmass': 1.1, 'check_mag': 13.97}
    rows = [dict(base, combined='average'),
            dict(base, jd=2461349.31, hjd=2461349.31, combined='fixed position',
                 notes="Ensemble | forced photometry at fixed position")]
    out = tmp_path / "a.txt"
    save_aavso_report(rows, str(out), "X", "V", "OBS", notes="Ensemble")
    lines = [l for l in out.read_text().splitlines() if l.startswith("X,")]
    assert len(lines) == 2
    assert "forced photometry" not in lines[0] and lines[0].endswith("Ensemble | 4 frames combined")
    assert lines[1].endswith("Ensemble | forced photometry at fixed position | 4 frames combined")


def test_instrument_match_binning():
    """v5.21.1: binning counts in match_score - 1x1 and 2x2 setups of one camera no longer tie."""
    from python import instruments as I
    h = {'TELESCOP': 'ED102', 'INSTRUME': 'ZWO ASI2600MM Pro', 'FOCALLEN': 571.0, 'XBINNING': 2,
         'XPIXSZ': 7.52, 'NAXIS': 2, 'NAXIS1': 3120, 'NAXIS2': 2088}
    def setup(b):
        s = I.template(f"ED102 {b}x{b}")
        s['instrument'].update(telescope='ED102', camera='ZWO ASI2600MM Pro', focal_length_mm=571.0,
                               pixel_um=3.76, sensor_x=6240, sensor_y=4176, binning=b)
        return s
    s1, s2 = I.match_score(setup(1), h), I.match_score(setup(2), h)
    assert s2 >= s1 + 2.0 - 1e-9 and s2 >= 2.0


def test_instrument_mismatches_gain_focal():
    """v5.21.2: camera gain setting in the match; mismatches() lists focal length, binning and gain
    differences against a setup (warning before a light curve even when no other setup fits)."""
    from python import instruments as I
    s = I.template("ED102 1x1")
    s['instrument'].update(telescope='ED102', camera='ZWO ASI2600MM Pro', focal_length_mm=571.0,
                           pixel_um=3.76, sensor_x=6248, sensor_y=4176, binning=1, gain=100)
    h = {'TELESCOP': 'ED102', 'INSTRUME': 'ZWO ASI2600MM Pro', 'FOCALLEN': 571.0, 'XBINNING': 1,
         'XPIXSZ': 3.76, 'GAIN': 100, 'NAXIS': 2, 'NAXIS1': 6248, 'NAXIS2': 4176}
    assert I.mismatches(s, h) == []
    assert I.mismatches(s, dict(h, GAIN=101)) == []                       # 100 / 101 the same
    m = I.mismatches(s, dict(h, GAIN=0, FOCALLEN=714.0))
    assert len(m) == 2 and m[0].startswith('focal length 714') and 'gain setting 0' in m[1]
    assert I.match_score(s, dict(h, GAIN=0)) < I.match_score(s, h) - 1.5
    m = I.mismatches(s, dict(h, XBINNING=2, NAXIS1=3120, NAXIS2=2088, XPIXSZ=7.52))
    assert m == ['binning 2x2 (setup 1x1)']                               # 3120 x 2 = 6240: within 1 %


def test_master_library_nearest_date(tmp_path, monkeypatch):
    """v5.22: masters get DATE-OBS; build copies them into the library; of several matching flats the one
    nearest in time is chosen; describe() reports far flats and frames without masters."""
    monkeypatch.chdir(tmp_path)
    from python import master_frames as mf
    from astropy.io import fits
    folder, lp, bias, flat_true, star, hot = _cal_set(tmp_path)
    for dp, _, fn in os.walk(folder):                                 # dates: calibration 5 Nov evening, light same night
        for f_ in fn:
            if f_.endswith('.fits'):
                fits.setval(os.path.join(dp, f_), 'DATE-OBS', value='2026-11-05T17:00:00')
    fits.setval(lp, 'DATE-OBS', value='2026-11-05T22:00:00')
    lib = str(tmp_path / "library")
    res = mf.build_masters(folder, log=lambda *a: None, library=lib)
    assert all(r.get('library') and os.path.exists(r['library']) for r in res)
    fl = [r for r in res if 'flat_L' in os.path.basename(r['path'])][0]
    h = fits.getheader(fl['path'])
    assert 'DATE-OBS' in h
    d0 = h['DATE-OBS'][:10]
    assert os.path.join('bin1_g100', 'flats', d0) in fl['library']
    # a second, older L flat in the library (date only in the path)
    old = os.path.join(lib, 'bin1_g100', 'flats', '2020-01-01', 'master_flat_L_80x64_bin1_g100_o50.fits')
    os.makedirs(os.path.dirname(old))
    data = fits.getdata(fl['path']); hh = fits.getheader(fl['path']); del hh['DATE-OBS']
    fits.PrimaryHDU(data=data, header=hh).writeto(old)
    monkeypatch.setattr(mf, "_STATE", dict(mf._STATE, loaded=True))
    mf.configure(save=False, on_the_fly=True, folder='', bias_folder='', flat_folder='', dark_folder='',
                 mode='auto', use_darks=False, library=lib)
    light = mf.frame_info(lp)
    b, dk, f, notes = mf._CAL.choose(light)
    assert f and '2020-01-01' not in f and b                        # the nearer flat, from the library
    lh = fits.getheader(lp)
    d = mf.describe([lp])
    assert d['on'] and d['n_missing'] == 0 and d['n_far'] == 0 and ',' not in d['short']
    # light 400 days later: the nearest flat is far -> reported
    lp2 = str(tmp_path / "light_late.fits")
    lh2 = lh.copy(); lh2['DATE-OBS'] = '2031-06-01T22:00:00'
    fits.PrimaryHDU(data=fits.getdata(lp), header=lh2).writeto(lp2)
    d2 = mf.describe([lp2])
    assert d2['n_far'] == 1 and ' d before' in d2['text']
    # R frame: no flat -> not calibrated, reported
    lp3 = str(tmp_path / "light_R.fits")
    lh3 = lh.copy(); lh3['FILTER'] = 'R'
    fits.PrimaryHDU(data=fits.getdata(lp), header=lh3).writeto(lp3)
    d3 = mf.describe([lp3])
    assert d3['n_missing'] == 1 and 'NOT calibrated' in d3['text']
    # library copy is idempotent (no second copy)
    mf.build_masters(folder, log=lambda *a: None, library=lib)
    n_files = sum(len(fn) for _, _, fn in os.walk(lib))
    assert n_files == len(res) + 1


def test_flat_groups_by_filter_name(tmp_path, monkeypatch):
    """v5.22.1: flats 'B' (RGB) and 'Bmag' (Johnson) of one binning give two masters; an old master named by band
    (master_flat_V_ for Vmag frames, before v5.22.1) with the same inputs is reused, not built a second time."""
    monkeypatch.chdir(tmp_path)
    from python import master_frames as mf
    from astropy.io import fits
    folder, lp, bias, flat_true, star, hot = _cal_set(tmp_path)
    fd = os.path.join(folder, 'Flats_L')
    for k, f_ in enumerate(sorted(x for x in os.listdir(fd) if not x.startswith('master'))):
        p_ = os.path.join(fd, f_)
        fits.setval(p_, 'FILTER', value='B' if k % 2 else 'Bmag')
    res = mf.build_masters(folder, log=lambda *a: None, min_frames=2)
    names = sorted(os.path.basename(r['path']) for r in res if r['type'] == 'FLAT')
    assert 'master_flat_B_80x64_bin1_g100_o50.fits' in names and 'master_flat_Bmag_80x64_bin1_g100_o50.fits' in names
    # legacy name: rename the Vmag master to the old band name -> reused under that name
    vd = [r for r in res if 'flat_Vmag' in os.path.basename(r['path'])][0]['path']
    legacy = vd.replace('master_flat_Vmag_', 'master_flat_V_')
    os.replace(vd, legacy)
    res2 = mf.build_masters(folder, log=lambda *a: None, min_frames=2)
    st = {os.path.basename(r['path']): r['status'] for r in res2}
    assert st.get('master_flat_V_80x64_bin1_g100_o50.fits') == 'reused' and not os.path.exists(vd)


def test_filter_mag_names_any_keywords():
    """v5.22.1: 'Vmag'/'Bmag' (NINA, ED102) are V/B also when the active setup has the keywords V/B (MWT) -
    before, Light Curves offered 'VMAG' as an unknown filter."""
    from python.filters import classify_band, classify_filter
    for keys in (('Vmag', 'Bmag', 'L', 'U', 'R', 'I'), ('V', 'B', 'L', 'U', 'R', 'I')):
        assert [classify_band(f, *keys) for f in ('Vmag', 'VMAG', 'Bmag', 'B_mag', 'Rmag', 'Imag', 'L')] == \
            ['V', 'V', 'B', 'B', 'R', 'I', 'L']
        assert [classify_band(f, *keys) for f in ('Red', 'Ha', 'SII', "r'")] == [None, None, None, None]
    assert classify_filter('Vmag', 'V', 'B') == 'V' and classify_filter('Bmag', 'V', 'B') == 'B'


# ---------------------------------------------------------------- v5.23: code review fixes
def test_v523_reference_csv_missing_colour(tmp_path):
    """An empty B-V gives no B (was B = V); a dash in B-V keeps the row's V (row was dropped)."""
    from python.calibration import read_reference_catalog
    p = tmp_path / 'ref.csv'
    p.write_text("AUID,RA,Dec,V,B-V\n"
                 "A1,10.0,20.0,12.000 (0.02),\n"
                 "A2,10.1,20.1,13.000 (0.03),\u2014\n"
                 "A3,10.2,20.2,11.000,0.500 (0.01)\n", encoding='utf-8')
    st = {s['id']: s for s in read_reference_catalog(str(p))}
    assert set(st) == {'A1', 'A2', 'A3'}
    assert st['A1']['V_mag'] == 12.0 and np.isnan(st['A1']['B_mag'])
    assert st['A2']['V_mag'] == 13.0 and np.isnan(st['A2']['B_mag'])
    assert st['A3']['B_mag'] == pytest.approx(11.5)


def test_v523_stored_sequence_fill_ins():
    from python.aavso_sequences import _fix_missing_mags
    s = _fix_missing_mags({'V_mag': 12.3, 'B_mag': 12.3, 'B_err': None})
    assert np.isnan(s['B_mag'])
    s = _fix_missing_mags({'V_mag': 0.0, 'B_mag': 0.0})
    assert np.isnan(s['V_mag']) and np.isnan(s['B_mag'])
    s = _fix_missing_mags({'V_mag': 12.3, 'B_mag': 12.9, 'B_err': 0.02})
    assert s['B_mag'] == 12.9


def test_v523_ra_wrap_and_one_to_one():
    from python.calibration import _dra
    assert _dra(0.1, 359.7) == pytest.approx(0.4)
    assert _dra(359.7, 0.1) == pytest.approx(-0.4)


def test_v523_state_tag_and_bad_flat(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from python import master_frames as mf
    mf.configure(save=False, on_the_fly=True, use_darks=False)
    t1 = mf.state_tag()
    mf.configure(save=False, use_darks=True)
    assert mf.state_tag() != t1                       # 'Use darks' changes the cache key
    mf.configure(save=False, on_the_fly=False, use_darks=False)
    from astropy.io import fits
    ps = []
    for k in range(5):
        d = np.full((40, 30), 0.0 if k == 4 else 20000.0 + 100 * k, np.float32)
        p = str(tmp_path / f"f{k}.fits")
        fits.writeto(p, d)
        ps.append(p)
    out = mf.combine_frames(ps, normalize=True)
    assert np.isfinite(out).all() and np.allclose(out, 1.0)       # the empty frame is left out


def test_v523_filter_from_name_and_tz_date():
    from python.master_frames import _filter_from_name, frame_jd
    assert _filter_from_name('V1405Cas_Light_001.fits') == ''
    assert _filter_from_name('flat_V_001.fits') == 'V'
    assert _filter_from_name('FLAT_Bmag_-10.00_1.2s_0003.fits') == 'B'
    assert _filter_from_name('Flat-Lum-003.fit') == 'L'
    j1, _ = frame_jd({'DATE-OBS': '2026-04-19T21:48:12+00:00'})
    j2, _ = frame_jd({'DATE-OBS': '2026-04-19T23:48:12+02:00'})
    assert j1 == pytest.approx(j2) and j1 > 2461000


def test_v523_frame_time_and_airmass():
    from python.time_series import frame_start_time, _header_airmass, get_hjd
    t = frame_start_time({'DATE-OBS': '2024-03-01 22:00:00'})
    assert t is not None and t.isot.startswith('2024-03-01T22:00')
    assert frame_start_time({'DATE-OBS': '2024-03-01'}) is None                       # no time of day
    t2 = frame_start_time({'DATE-OBS': '2024-03-01', 'TIME-OBS': '22:00:00'})
    assert abs(t2.jd - t.jd) < 1e-8
    assert abs(frame_start_time({'MJD-OBS': 60370.9166667}).jd - t.jd) < 1e-6
    assert np.isnan(_header_airmass({})) and _header_airmass({'AIRMASS': 1.5}) == 1.5
    h = get_hjd(None, 150.0, 20.0, {'DATE-OBS': '2024-03-01 22:00:00', 'EXPTIME': 0.0}, 59.0, 17.0)
    assert h is not None and abs(h - t.jd) < 0.01                                     # HJD, not None


def test_v523_ensemble_zero_point():
    from python.noise import ensemble_zero_point
    zp, err, keep = ensemble_zero_point([20.0], [0.05])
    assert zp == 20.0 and err == pytest.approx(np.hypot(0.05, 0.01))                # was fixed 0.01
    zp, err, keep = ensemble_zero_point([20.0, 20.01, 19.99, 20.0, 21.0], [0.01] * 5)
    assert not keep[4] and keep[:4].all() and zp == pytest.approx(20.0, abs=0.005)  # outlier clipped
    zp, _, _ = ensemble_zero_point([20.0, 20.1], [0.01, 0.1])
    assert zp < 20.02                                                                # weighted


def test_v523_aavso_kmag_na_and_jd_fallback(tmp_path):
    from python.time_series import save_aavso_report
    rows = [{'jd': 2461372.3, 'hjd': 2461372.30312, 'mag': 12.3, 'mag_err': 0.02, 'airmass': np.nan,
             'check_mag': np.nan, 'kmag_ref': 11.111}]
    p = str(tmp_path / 'r.txt')
    save_aavso_report(rows, p, 'X Cep', 'V', 'TEST', check_name='K1', check_mag=11.111)
    txt = open(p).read()
    line = [l for l in txt.splitlines() if not l.startswith('#')][0].split(',')
    assert line[10] == 'na' and line[11] == 'na' and '#DATE=HJD' in txt   # KMAG, AMASS
    rows[0]['hjd'] = rows[0]['jd']                                        # HJD failed -> JD
    save_aavso_report(rows, p, 'X Cep', 'V', 'TEST')
    txt = open(p).read()
    assert '#DATE=JD' in txt and ',2461372.30000,' in txt


def test_v523_neighbour_subtraction_total_light():
    """The neighbour light in the aperture is its TOTAL flux x enclosed fraction (was aperture flux x fraction)."""
    from python import neighbours as nb
    zp, fwhm, r_ap = 25.0, 3.0, 4.5
    m_nb = 15.0
    star = {'x': 50.0, 'y': 50.0, 'flux': 10 ** (-0.4 * (14.0 - zp)), 'err': 1.0}
    d_nb = 6.0
    out = nb.subtract_catalogue([star], (np.array([50.0, 50.0 + d_nb]), np.array([50.0, 50.0]), np.array([14.0, m_nb])),
                                r_ap, fwhm, zp)[0]
    assert out['n_nb'] == 1
    expect = 10 ** (-0.4 * (m_nb - zp)) * nb.enclosed_fraction(d_nb, r_ap, fwhm) / nb.enclosed_fraction(0.0, r_ap, fwhm)
    assert out['sub'] == pytest.approx(expect, rel=1e-6)


def test_v523_debayer_all_patterns():
    from python.osc_splitter import simple_bilinear_debayer
    img = np.full((8, 8), 100.0)
    for p in ('RGGB', 'BGGR', 'GRBG', 'GBRG'):
        r, g, b = simple_bilinear_debayer(img, p)
        assert (r[1:-1, 1:-1] == 100).all() and (b[1:-1, 1:-1] == 100).all(), p


def test_v523_planner_dst_night():
    """Night of the DST change (Europe/Stockholm, 2026-10-24/25): even steps in real time."""
    from zoneinfo import ZoneInfo
    from python import planner as P
    times, jd = P.time_grid('2026-10-24', '18:00', '06:00', ZoneInfo('Europe/Stockholm'), step_min=60)
    d = np.diff(jd) * 24
    assert np.allclose(d, d[0], atol=1e-6) and abs(d[0] - 1.0) < 0.1
    assert abs((jd[-1] - jd[0]) * 24 - 13.0) < 1e-6                   # 18:00 CEST -> 06:00 CET = 13 h


def test_v523_instrument_rename_case_only(tmp_path):
    from python import instruments as ins
    s = ins.template('mwt test')
    ins.save(s)
    r = ins.rename('mwt test', 'MWT test')
    assert r is not None and ins.load('MWT test') is not None
    assert [n for n in ins.list_names() if n.lower() == 'mwt test'] == ['MWT test']


def test_v523_globular_hb_threshold():
    from python.globular_fit import _kde_peaks
    x = np.array([15.0, 15.02, 15.04])
    g = np.arange(14.5, 15.5, 0.02)
    d, pk = _kde_peaks(x, g, 0.08)
    assert d.max() > 2.5 and d.max() < 3.5           # about 'number of stars', so the limit is 3


def test_v524_stetson_dec_with_space_after_sign(tmp_path):
    """Stetson .pos files near the equator write '+ 0.665...' (space after the sign); those
    stars were dropped, so L92, L104 and NGC7089 had no standards."""
    from python import local_catalogs as lc
    (tmp_path / 'L92.pos').write_text(
        "013.87937538624  +00.79486110475  00 55 31.05 +00 47 41.5   0.00  0.00  9090.5  8762.5  Reference\n"
        "013.56729350885  + 0.66515940030  00 54 16.15 +00 39 54.6  -1123.42 -466.89 4596.8 6895.0  L92-245\n"
        "013.62827139695  - 0.67136997859  00 54 30.79 -00 40 16.9  -903.91 -444.54 5474.8 6984.3  L92-248\n")
    (tmp_path / 'L92.pho').write_text(
        "   U    sigma    N    n     B    sigma    N    n     V    sigma    N    n   vary?\n"
        " L92-245  16.418 0.0034  682   92  15.263 0.0019  680  171  13.821 0.0014  686  212   0.012\n"
        " L92-248  17.644 0.0045  689   88  16.491 0.0020  694  194  15.359 0.0013  692  253  -0.036\n")
    stars = {s['name']: s for s in lc._read_stetson_field(str(tmp_path / 'L92.pos'), str(tmp_path / 'L92.pho'))}
    assert set(stars) == {'L92-245', 'L92-248'}
    assert abs(stars['L92-245']['dec'] - 0.66515940030) < 1e-9
    assert abs(stars['L92-248']['dec'] + 0.67136997859) < 1e-9
    assert stars['L92-245']['V'] == 13.821


def test_v524_sexagesimal_strings_as_astropy():
    """Star detection formats RA/Dec itself (no SkyCoord per star) - same strings as astropy."""
    from astropy.coordinates import Angle
    import astropy.units as u
    from python.star_detection import format_hms, format_dms
    rng = np.random.default_rng(3)
    for v in rng.uniform(0, 360, 3000):
        assert format_hms(v) == Angle(v * u.deg).to_string(unit=u.hourangle, sep='hms', precision=2, pad=True)
    for v in list(rng.uniform(-90, 90, 3000)) + [-0.00001, 0.0, -12.5]:
        assert format_dms(v) == Angle(v * u.deg).to_string(unit=u.degree, sep='dms', precision=1, pad=True,
                                                             alwayssign=True)


def test_v524_wcs_cards_merged_header_only(tmp_path):
    """ASTAP .wcs parsed with astropy's card parser (T/F, 1E-04, '/' in strings), merged into the
    header in place; the data stay untouched and structural keywords are not overwritten."""
    from astropy.io import fits
    from python.plate_solve import read_wcs_cards, merge_wcs_cards
    data = (np.arange(64, dtype=np.uint16) * 1000).reshape(8, 8)
    p = tmp_path / 'f.fits'
    fits.PrimaryHDU(data).writeto(p)
    cards = ["SIMPLE  =                    T / file does conform to FITS standard",
             "NAXIS1  =                  999 / wrong on purpose",
             "CTYPE1  = 'RA---TAN'           / first parameter RA",
             "CRVAL1  =    2.104759105804E+02 / RA of reference pixel",
             "CD1_1   =      -1.618386742E-04 / CD matrix",
             "PLTSOLVD=                    T / Astrometric solved by ASTAP",
             "COMMENT  cmdline: astap -f a/b.fits",
             "WARNING = 'path a/b / c'       / string with slashes",
             "END"]
    w = tmp_path / 'f.wcs'
    w.write_text("\n".join(c.ljust(80) for c in cards) + "\n")
    got = read_wcs_cards(str(w))
    with fits.open(p, mode='update') as hd:
        merge_wcs_cards(hd[0].header, got)
    h = fits.getheader(p)
    assert h['CTYPE1'] == 'RA---TAN' and abs(h['CRVAL1'] - 210.4759105804) < 1e-9
    assert abs(h['CD1_1'] + 1.618386742e-4) < 1e-15 and h['PLTSOLVD'] is True
    assert h['WARNING'] == 'path a/b / c' and h['NAXIS1'] == 8
    assert np.array_equal(fits.getdata(p), data) and fits.getdata(p).dtype == data.dtype
    # also a .wcs without line ends (2880-byte FITS header block)
    w.write_text("".join(c.ljust(80) for c in cards))
    assert [c.keyword for c in read_wcs_cards(str(w))] == [c.keyword for c in got]


def test_v524_pdm_vectorised_same_theta():
    from python.period_analysis import pdm
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 20, 300)); y = np.sin(2 * np.pi * t / 0.37) + rng.normal(0, .3, t.size)
    f = np.linspace(0.05, 10, 3000)
    th = pdm(t, y, f)
    var = np.var(y, ddof=1)
    for i in (0, 777, 2999):
        b = (((t - t.min()) * f[i]) % 1.0 * 10).astype(int)
        cnt = np.bincount(b, minlength=10); s1 = np.bincount(b, weights=y, minlength=10)
        s2 = np.bincount(b, weights=y * y, minlength=10); ok = cnt > 1
        ref = ((s2[ok] - s1[ok] ** 2 / cnt[ok]).sum() / (cnt[ok].sum() - ok.sum())) / var
        assert abs(th[i] - ref) < 1e-12
    assert abs(1 / f[np.argmin(th)] - 0.37) < 0.002


def test_v524_tile_names_exact_range():
    from python.local_catalogs import _tile_names
    assert _tile_names(132.85, 11.8, 0.25) == {'132+11', '132+12', '133+11', '133+12'}
    assert _tile_names(0.2, 10.0, 0.5) == {'000+09', '000+10', '359+09', '359+10'}
    assert _tile_names(180.5, 0.5, 0.2) == {'180+00'}


def test_v524_table_index_memo_sees_new_file(tmp_path, monkeypatch):
    """The in-memory catalogue index notices a file added to the folder (e.g. an APASS download)."""
    from python import local_catalogs as lc
    monkeypatch.setattr(lc.paths, 'CATALOG_CACHE_DIR', str(tmp_path / 'cache'))
    cat = tmp_path / 'APASS'; cat.mkdir()
    (cat / 'a.csv').write_text("radeg,decdeg,Johnson_V\n10.0,20.0,12.0\n")
    info = {'path': str(cat), 'layout': 'table'}
    lc._TABLE_INDEX_MEMO.clear()
    assert len(lc._table_index('APASS', info)) == 1
    import time as _t
    _t.sleep(0.05)
    (cat / 'b.csv').write_text("radeg,decdeg,Johnson_V\n50.0,20.0,12.0\n")
    os.utime(cat, None)
    assert len(lc._table_index('APASS', info)) == 2


def test_v5241_diff_photometry_plot_later(tmp_path, monkeypatch):
    """Differential Photometry can compute without drawing (worker thread) and hand back the
    drawing for the main thread; the result is the same as with drawing at once."""
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    from python import diff_photometry as dp
    monkeypatch.setattr(dp.paths, 'OUTPUT_DIR', str(tmp_path))
    monkeypatch.setattr(dp.paths, 'PLOTS_DIR', str(tmp_path / 'plots'))
    monkeypatch.setattr(dp, 'get_vsx_stars', lambda *a, **k: [])
    rng = np.random.default_rng(5)
    n = 25
    ra = 150.0 + rng.uniform(-0.1, 0.1, n); dec = 20.0 + rng.uniform(-0.1, 0.1, n)
    V = rng.uniform(10, 14, n); BV = rng.uniform(0.0, 1.2, n)
    ref = tmp_path / 'ref.csv'
    with open(ref, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['AUID', 'RA', 'Dec', 'V', 'B-V'])
        for i in range(n):
            w.writerow([f'000-AAA-{i:03d}', f"{ra[i]:.6f}", f"{dec[i]:.6f}", f"{V[i]:.3f}", f"{BV[i]:.3f}"])
    cols = ['id', 'ra_deg', 'dec_deg', 'ra_hms', 'dec_dms', 'mag_inst', 'mag_inst_err', 'snr', 'peak_adu',
            'airmass', 'blended', 'saturated']
    for band, mags in (('b', V + BV), ('v', V)):
        with open(tmp_path / f'{band}.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
            for i in range(n):
                w.writerow({'id': i, 'ra_deg': ra[i], 'dec_deg': dec[i], 'ra_hms': '00h00m00.00s',
                            'dec_dms': '+00d00m00.0s', 'mag_inst': mags[i] - 23.0 + rng.normal(0, 0.005),
                            'mag_inst_err': 0.005, 'snr': 200, 'peak_adu': 10000, 'airmass': 1.2,
                            'blended': 'No', 'saturated': 'No'})
    kw = dict(csv_b=str(tmp_path / 'b.csv'), csv_v=str(tmp_path / 'v.csv'), ref_catalog=str(ref),
              k_b=0.0, k_v=0.0, Tbv=1.0, Tb_bv=0.0, Tv_bv=0.0, radius_arcmin=15.0, min_snr=10.0)
    fig1 = Figure(); ax1 = fig1.subplots(2, 3)
    res1 = dp.run_differential_photometry(axes=ax1, **kw)
    later = []
    fig2 = Figure(); ax2 = fig2.subplots(2, 3)
    res2 = dp.run_differential_photometry(axes=ax2, plot_later=later, **kw)
    assert 'Success' in res1 and res2 == res1
    assert len(later) == 1 and not ax2[0, 0].collections        # nothing drawn yet
    later[0]()
    assert len(ax2[0, 0].collections) == len(ax1[0, 0].collections) > 0


# ---------------------------------------------------------------- v5.26 speed (identical results)
def test_v526_gaussian_fit_equals_astropy():
    """The direct leastsq fit gives the same parameters as astropy's LevMarLSQFitter."""
    import warnings
    from astropy.modeling import models, fitting
    from python.psf_fitting import _fit_gaussian2d
    rng = np.random.default_rng(4)
    yy, xx = np.mgrid[:15, :15]
    for k in range(5):
        g = models.Gaussian2D(800 + 300 * k, 7.2 + 0.1 * k, 6.8, 1.6 + 0.1 * k, 1.9, 0.3)
        z = g(xx, yy) + rng.normal(0, 8, xx.shape)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            ref = fitting.LevMarLSQFitter()(models.Gaussian2D(z.max(), 7, 7, 2.0, 2.0), xx, yy, z)
        new = _fit_gaussian2d(xx, yy, z, z.max(), 7, 7)
        assert np.allclose(new.p, ref.parameters, rtol=1e-12, atol=1e-12)


def test_v526_spectral_window_fast_equals_exact():
    from python import period_analysis as pam
    rng = np.random.default_rng(5)
    t = np.sort(2460000 + rng.uniform(0, 60, 6000)); t = t[(t % 1) < 0.35]
    T = t.max() - t.min()
    f = np.arange(-5, 5, 1 / (10 * T))
    assert t.size * f.size > 2e6                                 # the fast branch is used
    w = pam.spectral_window(t, f)
    tc = t - t.mean()
    sel = np.arange(0, f.size, 97)
    ph = 2 * np.pi * np.outer(f[sel], tc)
    ref = np.hypot(np.cos(ph).sum(1), np.sin(ph).sum(1)) / t.size
    assert np.max(np.abs(w[sel] - ref)) < 1e-9


def test_v526_hjd_array_equals_scalar():
    from astropy.io import fits
    from python.time_series import get_hjd
    h = fits.Header(); h['DATE-OBS'] = '2026-11-01T21:36:33'; h['EXPTIME'] = 30.0
    ras, decs = [316.9, 120.0, 10.5], [-5.2, 45.0, -60.0]
    many = get_hjd(None, ras, decs, h)
    one = [get_hjd(None, r, d, h) for r, d in zip(ras, decs)]
    assert np.allclose(many, one, rtol=0, atol=1e-10)


# ---------------------------------------------------------------- v5.28 (second code review)
def test_v528_faint_jd_from_frame_start_time():
    from astropy.io import fits
    from python.faint_target import _jd_mid
    h = fits.Header({'DATE-OBS': '2026-11-01', 'TIME-OBS': '21:36:33', 'EXPTIME': 60.0})
    jd, ex = _jd_mid(h)
    assert abs(jd - (2461346.400382 + 30 / 86400)) < 1e-4 and ex == 60.0       # not midnight
    jd2, _ = _jd_mid(fits.Header({'MJD-OBS': 61345.9, 'EXPTIME': 0.0}))
    assert abs(jd2 - 2461346.4) < 1e-6                                         # MJD-OBS alone (was NaN)
    assert np.isnan(_jd_mid(fits.Header({'DATE-OBS': '2026-11-01'}))[0])       # no time of day -> skipped


def _ft_frame(t, ft, refs, sat=()):
    return {'file': f"f{t}", 'jd': 2461000.0 + t, 'hjd': 2461000.0 + t, 'exptime': 60.0, 'airmass': np.nan,
            'fwhm': 3.0, 'dx': 0.0, 'dy': 0.0, 'n_off_refs': 2, 'check': None,
            'target': {'flux': ft, 'err': 1.0},
            'refs': {n: dict({'flux': f, 'err': 1.0}, **({'saturated': True} if n in sat else {}))
                     for n, f in refs.items()}}


def test_v528_faint_relative_missing_and_saturated_reference():
    from python.faint_target import combine
    ens = [{'name': 'A', 'ra': 0, 'dec': 0, 'mag_std': 10.0}, {'name': 'B', 'ra': 0, 'dec': 0, 'mag_std': 10.0}]
    fr = [_ft_frame(0, 1000.0, {'A': 5000.0, 'B': 5000.0}),
          _ft_frame(1, 1000.0, {'A': 5000.0}),                                   # B off the image
          _ft_frame(2, 1000.0, {'A': 5000.0, 'B': 4000.0}, sat=('B',))]          # B saturated
    out = combine(fr, [[0], [1], [2]], 'relative', ens)
    y = [r['flux'] for r in out]
    assert np.allclose(y, 0.1, rtol=1e-6)                                      # no jump (was 0.2 / 0.111)
    assert out[0]['ens_complete'] and not out[1]['ens_complete']


def test_v528_saturation_level_summed_stack():
    from python.time_series import saturation_adu
    h = {'STACKCNT': 4}
    assert abs(saturation_adu(h, 'sum') / saturation_adu(h, 'average') - 4.0) < 1e-9
    assert saturation_adu({'SATURATE': 50000, 'STACKCNT': 4}, 'sum') == 0.95 * 50000


def test_v528_multi_target_keeps_caller_dicts(tmp_path):
    from python.time_series import run_multi_target_photometry
    ens = [{'name': 'A', 'ra': 10.0, 'dec': 20.0, 'mag_std': 10.0, 'bv_std': 0.5}]
    chk = {'name': 'K', 'ra': 10.1, 'dec': 20.1, 'mag_std': 11.0}
    run_multi_target_photometry([], [{'name': 'T', 'ra': 10.05, 'dec': 20.05, 'ensemble': ens, 'check': chk}])
    assert 'locked' not in ens[0] and 'locked' not in chk and ens[0]['ra'] == 10.0


def test_v528_merge_wcs_cards_removes_old_solution():
    from astropy.io import fits
    from python.plate_solve import merge_wcs_cards
    h = fits.Header({'NAXIS': 2, 'CTYPE1': 'RA---TAN-SIP', 'CRVAL1': 1.0, 'PC1_1': 1.0, 'CDELT1': -0.0003,
                     'A_ORDER': 2, 'A_1_1': 1e-6, 'OBJECT': 'X'})
    new = [fits.Card('CTYPE1', 'RA---TAN'), fits.Card('CRVAL1', 2.0), fits.Card('CD1_1', -0.0003)]
    merge_wcs_cards(h, new)
    assert h['CRVAL1'] == 2.0 and h['CTYPE1'] == 'RA---TAN' and h['OBJECT'] == 'X'
    assert not any(k in h for k in ('PC1_1', 'CDELT1', 'A_ORDER', 'A_1_1'))


def test_v528_number_cells_and_south_auid_regex():
    import re
    from python.calibration import _num_or_nan
    assert _num_or_nan('+0.512 (0.020)') == 0.512 and np.isnan(_num_or_nan('&mdash;'))
    pat = rf'<td>{re.escape("000-ABC-123")}</td>\s*<td>.*?\[([-+]?[\d.]+)&deg;\]</td>\s*<td>.*?\[([-+]?[\d.]+)&deg;\]</td>'
    html = "<td>000-ABC-123</td><td>05:00:00 [75.0&deg;]</td><td>-12:30:00 [-12.5&deg;]</td>"
    m = re.search(pat, html)
    assert m and float(m.group(2)) == -12.5


def test_v528_planner_local_zone_has_dst():
    import datetime as d
    from python import planner as P
    tz = P.get_tz('')
    w = d.datetime(2027, 1, 15, 22, tzinfo=tz)
    s = d.datetime(2027, 7, 15, 22, tzinfo=tz)
    ref_w = d.datetime(2027, 1, 15, 22).astimezone().utcoffset()
    ref_s = d.datetime(2027, 7, 15, 22).astimezone().utcoffset()
    assert w.utcoffset() == ref_w and s.utcoffset() == ref_s                   # each date its own offset


def test_v528_combine_equal_weight_includes_transparency():
    from python.cluster_cmd import combine_equal
    rng = np.random.default_rng(1)

    def frame(scale_flux, noise):
        stars = []
        for i in range(60):
            f = (2000.0 + 400 * i) / scale_flux
            e = noise * np.sqrt(f)
            stars.append({'idx': i, 'flux': f + rng.normal(0, e), 'flux_err': e, 'snr': f / e, 'sat': False,
                          'blend': False, 'ra': 0, 'dec': 0, 'x': 0, 'y': 0, 'r': 3, 'peak': 100.0, 'edge': False})
        return {'exptime': 60.0, 'apcorr': 0.0, 'stars': stars, 'file': 'x', 'band': 'V', 'airmass': None, 'fwhm': 3.0}
    f1, f2 = frame(1.0, 1.0), frame(4.0, 1.0)            # frame 2 through cloud: 4x less light, same noise/sqrt(f)
    out = combine_equal([f1, f2], log=lambda *a: None)
    i = 5
    e1 = f1['stars'][i]['flux_err'] / 60.0                 # combine_equal works in flux per second
    e2_scaled = f2['stars'][i]['flux_err'] / 60.0 * out['scales'][1]
    best = 1 / np.sqrt(1 / e1 ** 2 + 1 / e2_scaled ** 2)
    assert out['stars'][i]['flux_err'] <= e1 * 1.001 and out['stars'][i]['flux_err'] < 1.2 * best


def test_v528_sequence_repair_only_old_files():
    from python import aavso_sequences as aseq
    star = {'auid': '000-AAA-001', 'V_mag': 11.0, 'B_mag': 11.0, 'B_err': None}
    aseq.save('V0001 Tst', [dict(star)], 20.0)
    assert aseq.load('V0001 Tst')['stars'][0]['B_mag'] == 11.0                  # B = V kept (format 2)
    import json
    p = aseq.path_for('V0001 Tst')
    d = json.load(open(p, encoding='utf-8')); d.pop('format')
    json.dump(d, open(p, 'w', encoding='utf-8'))
    assert np.isnan(aseq.load('V0001 Tst')['stars'][0]['B_mag'])               # old file: fill-in removed


def test_v528_aavso_cmag_kmag_single_comp_instrumental(tmp_path):
    from python.time_series import save_aavso_report
    rows = [{'jd': 2461000.5, 'hjd': 2461000.5, 'mag': 12.3456, 'mag_err': 0.01, 'check_mag': 13.111,
             'airmass': 1.2, 'comp_inst': -11.2345, 'check_inst': -9.8761}]
    p1, p2 = tmp_path / "single.txt", tmp_path / "ens.txt"
    save_aavso_report(rows, str(p1), "X Tst", "V", "TST01", comp_name="000-AAA-001", comp_mag=11.5,
                      check_name="000-AAA-002", check_mag=13.0)
    save_aavso_report(rows, str(p2), "X Tst", "V", "TST01", comp_name="ENSEMBLE", comp_mag="na",
                      check_name="000-AAA-002", check_mag=13.0)
    f1 = [l for l in open(p1) if not l.startswith('#')][0].split(',')
    f2 = [l for l in open(p2) if not l.startswith('#')][0].split(',')
    assert f1[7:11] == ['000-AAA-001', '-11.235', '000-AAA-002', '-9.876']     # instrumental (AAVSO definition)
    assert f2[7:11] == ['ENSEMBLE', 'na', '000-AAA-002', '13.111']             # ensemble unchanged
    rows[0]['check_inst'] = float('nan')
    save_aavso_report(rows, str(p1), "X Tst", "V", "TST01", comp_name="000-AAA-001", comp_mag=11.5)
    assert [l for l in open(p1) if not l.startswith('#')][0].split(',')[10] == 'na'
