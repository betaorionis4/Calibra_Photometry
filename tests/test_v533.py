"""v5.33: times of minimum of eclipsing binaries (Kwee & van Woerden 1956)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from python import period_analysis as pam          # noqa: E402


def _eclipse(t, T, depth=0.7, sigma=0.012):
    return 13.5 + depth * np.exp(-0.5 * ((t - T) / sigma) ** 2)


def test_kvw_synthetic_unbiased_and_errors():
    rng = np.random.default_rng(3)
    d, ek = [], []
    for _ in range(60):
        T = 0.5 + rng.uniform(-0.005, 0.005)
        t = np.sort(rng.uniform(0.44, 0.56, 60))
        y = _eclipse(t, T) + rng.normal(0, 0.02, t.size)
        r = pam.kwee_van_woerden(t, y, tc=t[np.argmax(y)], half_width=0.03, n_boot=50)
        assert r is not None
        d.append(r['tmin'] - T); ek.append(r['err'])
    d = np.array(d)
    assert abs(np.mean(d)) < 3 * np.std(d) / np.sqrt(d.size)        # no bias
    assert 0.5 < np.std(d) / np.mean(ek) < 2.0                       # errors realistic


def test_partial_minimum_rejected():
    t = np.linspace(0.40, 0.505, 80)                 # ends just after the minimum at 0.50
    y = _eclipse(t, 0.50)
    mins, rej = pam.times_of_minimum(t, y, half_width=0.03)
    assert mins == []
    assert rej and 'partly observed' in rej[0][1]


def test_minima_with_ephemeris_primary_secondary_and_oc():
    P, T0 = 0.4, 2460000.30
    rng = np.random.default_rng(5)
    t, y = [], []
    for night in range(4):                            # 4 nights of 0.3 d
        tt = np.arange(0, 0.3, 0.002) + 2460000.15 + night * 1.0
        yy = 13.5 + 0.0 * tt
        for k in range(-2, 15):
            yy = yy + 0.7 * np.exp(-0.5 * ((tt - (T0 + k * P + 0.0003)) / 0.012) ** 2)
            yy = yy + 0.3 * np.exp(-0.5 * ((tt - (T0 + (k + 0.5) * P + 0.0003)) / 0.012) ** 2)
        t.append(tt); y.append(yy + rng.normal(0, 0.005, tt.size))
    t, y = np.concatenate(t), np.concatenate(y)
    mins, _ = pam.times_of_minimum(t, y, T0=T0, P=P, half_width=0.03)
    assert len(mins) >= 4
    types = {m['type'] for m in mins}
    assert types == {'I', 'II'}
    for m in mins:
        assert abs(m['tmin'] - (T0 + m['E'] * P) - 0.0003) < 0.0003
        assert (m['type'] == 'I') == float(m['E']).is_integer()
    oc = pam.oc_analysis(mins, T0, P)
    assert abs(np.median(oc['oc']) - 0.0003) < 0.0002


def test_minimum_found_without_ephemeris():
    t = np.linspace(0.40, 0.60, 100)
    y = _eclipse(t, 0.5123) + np.random.default_rng(1).normal(0, 0.01, t.size)
    mins, rej = pam.times_of_minimum(t, y, half_width=0.03)
    assert len(mins) == 1 and abs(mins[0]['tmin'] - 0.5123) < 0.001
    assert mins[0]['type'] == '' and not np.isfinite(mins[0]['E'])


def test_planner_event_kind():
    from python.planner import event_kind
    assert event_kind('EW/KW') == 'min' and event_kind('EA/SD') == 'min' and event_kind('E+XM') == 'min'
    assert event_kind('ELL') is None and event_kind('M') is None and event_kind('SRB') is None
    assert event_kind('RRAB') == 'max' and event_kind('DSCTC') == 'max' and event_kind('SXPHE:') == 'max'


def test_planner_predicted_events_light_time():
    from python.planner import predicted_events, jd_from_hjd, LIGHT_TIME_AU_D
    t = {'type': 'EW', 'period': 0.4, 'epoch': 2460000.0, 'ra': 145.9, 'dec': 55.9}
    ev = predicted_events(t, 2460010.0, 2460011.0)
    labs = [lab for _, lab, _ in ev]
    assert len(ev) == 5                                     # one minimum every P/2 = 0.2 d
    assert all(a != b for a, b in zip(labs, labs[1:]))      # Min I and Min II alternate
    for jd, lab, E in ev:
        hjd = 2460000.0 + E * 0.4
        assert abs(jd - hjd) <= LIGHT_TIME_AU_D + 1e-9          # light time at most 8.3 min
        assert (lab == 'Min I') == float(E).is_integer()
    # reduced epoch (HJD - 2400000) gives the same events
    t2 = dict(t, epoch=60000.0)
    assert np.allclose([e[0] for e in predicted_events(t2, 2460010.0, 2460011.0)], [e[0] for e in ev])
    # pulsators: maxima only; long periods and missing epochs: nothing
    assert all(lab == 'Max' for _, lab, _ in predicted_events(dict(t, type='RRAB'), 2460010.0, 2460011.0))
    assert predicted_events(dict(t, type='M', period=300.0), 2460010.0, 2460400.0) == []
    assert predicted_events(dict(t, epoch=None), 2460010.0, 2460011.0) == []
    # star opposite the Sun: JD earlier than HJD by ~8 min
    assert jd_from_hjd(2460000.0, 0.0, 0.0) != 2460000.0


def test_fit_extremum_methods_and_errors():
    rng = np.random.default_rng(11)
    for meth in ('poly', 'sym', 'kvw'):
        d, er = [], []
        for _ in range(40):
            T = 0.5 + rng.uniform(-0.004, 0.004)
            t = np.sort(rng.uniform(0.46, 0.54, 50))
            y = _eclipse(t, T) + rng.normal(0, 0.02, t.size)
            r = pam.fit_extremum(t, y, 'min', True, meth, 4, e=np.full(t.size, 0.02), n_boot=60)
            assert 'error' not in r and not r['edge']
            d.append(r['t_ext'] - T); er.append(r['err'])
        d = np.array(d)
        assert abs(np.mean(d)) < 4 * np.std(d) / np.sqrt(d.size) + 1e-4, meth
        assert 0.4 < np.std(d) / np.mean(er) < 2.5, meth


def test_fit_extremum_maximum_flux_and_partial():
    t = np.linspace(0.0, 0.2, 80)
    flux = 100 + 20 * np.cos(2 * np.pi * (t - 0.0731) / 0.4)         # maximum (flux) at 0.0731
    r = pam.fit_extremum(t, flux, 'max', False, 'poly', 4)
    assert abs(r['t_ext'] - 0.0731) < 2e-4 and abs(r['value'] - 120) < 0.05
    mag = -2.5 * np.log10(flux)
    r = pam.fit_extremum(t, mag, 'max', True, 'sym', 4)                # maximum light = smallest magnitude
    assert abs(r['t_ext'] - 0.0731) < 5e-4
    # partly covered minimum (data end shortly after it): flagged
    t = np.linspace(0.44, 0.506, 60)
    r = pam.fit_extremum(t, _eclipse(t, 0.5), 'min', True, 'poly', 4)
    assert 'error' not in r and r['edge']
    # no turning point: monotonic data
    r = pam.fit_extremum(t, t * 3.0, 'min', True, 'poly', 2)
    assert 'error' in r
