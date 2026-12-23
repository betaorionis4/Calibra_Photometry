"""v5.31: literature models and given ephemerides (python/literature_model.py)."""
import os

import numpy as np
import pytest

from python import literature_model as lm

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, '..', 'examples', 'literature_models')


def _times():
    # three nights of ~1.5 h, one point every 2 min (single site)
    return np.concatenate([2461142.35 + k + np.arange(0, 0.065, 0.0014) for k in range(3)])


def test_example_models_load():
    h = lm.load_model(os.path.join(MODELS, 'AE_UMa_Hintz1997_Table2.csv'))
    assert h['has_phases'] and h['convention'] == 'sin_minus_rad' and len(h['terms']) == 13
    assert [b for b, _ in h['base']] == ['f1', 'f2'] and h['t0'] == 2450458.8459
    assert len(h['ephemerides']) == 3 and h['ephemerides'][0][1]['Q'] == pytest.approx(-4.941e-12)
    n = lm.load_model(os.path.join(MODELS, 'AE_UMa_Niu2017_Table4_2012.csv'))
    assert not n['has_phases'] and len(n['terms']) == 35
    f, _ = lm.term_frequencies(n)
    i = [t['term'] for t in n['terms']].index('3f0-f1')
    assert f[i] == pytest.approx(3 * 11.62558 - 15.03117)
    assert any('9f0' in a and '1 c/d alias' in a for a in lm.alias_notes(n))


def test_shape_mode_recovers_shifts_and_scale():
    m = lm.load_model(os.path.join(MODELS, 'AE_UMa_Hintz1997_Table2.csv'))
    t = _times()
    sh = np.array([0.3, 0.7])
    N = np.array([x['n'] for x in m['terms']])
    f, _ = lm.term_frequencies(m)
    ph = lm._phases_cycles(m) + N @ sh
    amp = np.array([x['amp'] for x in m['terms']]) * 0.85
    y = 11.3 + np.sum(amp[:, None] * np.sin(2 * np.pi * (f[:, None] * (t - m['t0'])[None, :] + ph[:, None])), axis=0)
    y += np.random.default_rng(1).normal(0, 0.004, t.size)
    r = lm.fit_model(m, t, y, None, 'shape')
    assert r['shifts'][0] == pytest.approx(0.3, abs=0.01) and r['shifts'][1] == pytest.approx(0.7, abs=0.02)
    assert r['scale'] == pytest.approx(0.85, abs=0.02) and r['offset'] == pytest.approx(11.3, abs=0.003)
    assert r['rms'] < 0.006
    assert lm.fit_model(m, t, y, None, 'published')['rms'] > 0.05


def test_free_mode_selects_separable_terms():
    n = lm.load_model(os.path.join(MODELS, 'AE_UMa_Niu2017_Table4_2012.csv'))
    t = _times()
    f, _ = lm.term_frequencies(n)
    amp = np.array([x['amp'] for x in n['terms']])
    y = 11.0 + np.sum(amp[:8, None] * np.sin(2 * np.pi * (f[:8, None] * (t - t[0])[None, :] + 0.1 * np.arange(8)[:, None])), axis=0)
    r = lm.fit_model(n, t, y, None, 'free')
    used = [x for x in r['terms'] if x['used']]
    assert len(used) <= (t.size - 1) // 12 and r['left_out']
    for x in used[:4]:                       # the strongest terms come back with their amplitudes
        assert x['amp'] == pytest.approx(x['amp_table'], rel=0.05)
    with pytest.raises(ValueError):
        lm.fit_model(n, t, y, None, 'shape')     # no published phases


def test_ephemeris_phase_and_maximum():
    T0, P, Q = 2442062.5822, 0.086017060, 5.45e-14
    E = np.arange(221800, 221830)
    tmax = T0 + P * E + Q * E ** 2
    ph, k = lm.ephemeris_phase(tmax + 0.001, T0, P, Q)
    assert np.allclose(ph, 0.001 / P, atol=1e-6) and np.all(k == E)
    t = np.sort(np.concatenate([tmax[0] + np.linspace(-0.04, 0.04, 40) + j * P for j in range(5)]))
    p_ = lm.ephemeris_phase(t, T0, P, Q)[0]
    y = 11.2 - 0.2 * np.cos(2 * np.pi * (p_ - 0.02))           # maximum (smallest mag) at phase +0.02
    pm, _, _ = lm.phase_of_maximum(p_, y, magnitudes=True)
    assert pm == pytest.approx(0.02, abs=0.002)


def test_list_models_and_parse():
    labels = [lab for lab, _ in lm.list_models([MODELS])]
    assert 'AE_UMa_Hintz1997_Table2' in labels and len(labels) == 5
    assert lm.parse_ephemeris("T0=2442062.5818, P=0.086017078") == {'T0': 2442062.5818, 'P': 0.086017078, 'Q': 0.0}
    assert lm.parse_ephemeris("P=0.1") is None
