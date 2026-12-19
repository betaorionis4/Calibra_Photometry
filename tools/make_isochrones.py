"""Build Calibra's built-in metal-poor PARSEC isochrone files (v5.18) from the CMD 3.9 web interface.
Downloads PARSEC v1.2S, UBVRIJHK (YBC, Vega), [M/H] -2.2..-0.4 (step 0.2), logAge 9.00..10.10 (step 0.05; upper limits of the form are exclusive) and writes
one reduced CSV per metallicity (labels 1-7, points thinned to ~0.01 mag along the curve in (B-V, V)) into
python/data/isochrones/. Usage: python make_isochrones.py [raw.dat]  (with a file: no download)."""
import os, re, sys, urllib.parse, urllib.request, numpy as np, datetime
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'python', 'data', 'isochrones')
URL = 'https://stev.oapd.inaf.it/cgi-bin/cmd'
FORM = dict(cmd_version='3.9', track_parsec='parsec_CAF09_v1.2S', track_colibri='parsec_CAF09_v1.2S_S_LMC_08_web',
            track_postagb='no', n_inTPC='10', eta_reimers='0.2', kind_interp='1', kind_postagb='-1',
            photsys_file='YBC_tab_mag_odfnew/tab_mag_ubvrijhk.dat', photsys_version='YBCnewVega',
            dust_sourceM='dpmod60alox40', dust_sourceC='AMCSIC15', kind_mag='2', kind_dust='0', extinction_av='0.0',
            extinction_coeff='constant', extinction_curve='cardelli', kind_LPV='3', imf_file='tab_imf/imf_kroupa_orig.dat',
            isoc_isagelog='1', isoc_lagelow='9.0', isoc_lageupp='10.13', isoc_dlage='0.05',
            isoc_ismetlog='1', isoc_metlow='-2.2', isoc_metupp='-0.3', isoc_dmet='0.2',
            output_kind='0', output_evstage='1', output_gzip='0', lf_maginf='-15', lf_magsup='20', lf_deltamag='0.5',
            sim_mtot='1.0e4', track_omegai='0.00', submit_form='Submit')


def download():
    html = urllib.request.urlopen(urllib.request.Request(URL, data=urllib.parse.urlencode(FORM).encode()), timeout=600).read().decode('latin-1')
    m = re.search(r'href=\.\./tmp/(output\d+\.dat)', html)
    if not m:
        raise RuntimeError('no output file in the CMD answer')
    return urllib.request.urlopen('https://stev.oapd.inaf.it/tmp/' + m.group(1), timeout=600).read().decode('latin-1')


def thin(c, m, step=0.01):
    keep = [0]
    for i in range(1, len(c)):
        if np.hypot(c[i] - c[keep[-1]], m[i] - m[keep[-1]]) >= step:
            keep.append(i)
    if keep[-1] != len(c) - 1:
        keep.append(len(c) - 1)
    return keep


txt = open(sys.argv[1], encoding='latin-1').read() if len(sys.argv) > 1 else download()
lines = txt.splitlines()
cols = next(l for l in lines if l.startswith('# Zini'))[1:].split()
ix = {k: cols.index(k) for k in ('Zini', 'MH', 'logAge', 'Mini', 'label', 'Umag', 'Bmag', 'Vmag', 'Rmag', 'Imag')}
rows = [l.split() for l in lines if l.strip() and not l.startswith('#')]
os.makedirs(OUT, exist_ok=True)
by = {}
for r in rows:
    by.setdefault(round(float(r[ix['MH']]), 1), []).append(r)
for mh, rr in sorted(by.items()):
    z = float(rr[0][ix['Zini']])
    out = [f"# PARSEC v1.2S isochrones, [M/H] = {mh:+.1f} (Z = {z:.5f}), Johnson-Cousins UBVRI (Maiz-Apellaniz 2006 + Bessell 1990),",
           "# YBC bolometric corrections; Bressan et al. 2012, MNRAS 427, 127; Chen et al. 2014, 2015; Marigo et al. 2017.",
           f"# Generated with CMD 3.9 (stev.oapd.inaf.it/cmd) on {datetime.date.today()}; reduced for Calibra v5.18: labels 1-7",
           "# (1 MS, 2 SGB, 3 RGB, 4-6 core He burning, 7 early AGB), points thinned to ~0.01 mag along the curve in (B-V, V).",
           "# Scaled-solar: for alpha-enhanced globular clusters use [M/H] ~ [Fe/H] + 0.2.",
           "logAge,Mini,label,Umag,Bmag,Vmag,Rmag,Imag"]
    n = 0
    for la in sorted({round(float(r[ix['logAge']]), 2) for r in rr}):
        seg = [r for r in rr if round(float(r[ix['logAge']]), 2) == la and 1 <= int(float(r[ix['label']])) <= 7]
        B = np.array([float(r[ix['Bmag']]) for r in seg]); V = np.array([float(r[ix['Vmag']]) for r in seg])
        for i in thin(B - V, V):
            r = seg[i]
            out.append(f"{la:.2f},{float(r[ix['Mini']]):.4f},{int(float(r[ix['label']]))}," +
                       ",".join(f"{float(r[ix[k]]):.3f}" for k in ('Umag', 'Bmag', 'Vmag', 'Rmag', 'Imag')))
            n += 1
    fn = os.path.join(OUT, f"parsec_isochrones_mh{mh:+.1f}.csv")
    open(fn, 'w', encoding='utf-8').write('\n'.join(out) + '\n')
    print(os.path.basename(fn), n, 'points', os.path.getsize(fn) // 1024, 'kB')
