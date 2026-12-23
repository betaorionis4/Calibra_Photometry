"""v5.32: one-shot-colour (Vespera II) support - AAVSO tricolour codes, Bayer pattern from the
header, superpixel split keywords, SIP kept, 12-bit saturation."""
import os
import sys
import warnings

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from python.filters import photometric_band, classify_band          # noqa: E402
from python import osc_splitter as osc                                # noqa: E402
from python import instruments                                         # noqa: E402


def test_tricolour_codes():
    assert photometric_band('TG') == 'V'
    assert photometric_band('tb') == 'B'
    assert photometric_band('TR') == 'R'
    assert photometric_band('V') == 'V'
    assert classify_band('TG') == 'V'


def test_header_pattern():
    h = fits.Header()
    assert osc.header_pattern(h) == ''
    h['BAYERPAT'] = 'GBRG'
    assert osc.header_pattern(h) == 'GBRG'
    h['ROWORDER'] = 'BOTTOM-UP'
    assert osc.header_pattern(h) == 'RGGB'          # the two rows of the 2x2 cell swap


def test_adc_max():
    assert osc.adc_max({'INSTRUME': 'vespera2-2ccf6728a12a'}) == 4095
    assert osc.adc_max({'INSTRUME': 'ZWO ASI2600MM Pro'}) is None


def _vespera_frame(path):
    ny, nx = 40, 60
    data = np.full((ny, nx), 200, dtype=np.uint16)
    data[0::2, 1::2] = 100            # GBRG: (0,1) blue
    data[1::2, 0::2] = 300            # (1,0) red
    h = fits.Header()
    h['EXPOSURE'] = 10.0
    h['FOCAL'] = 250
    h['INSTRUME'] = 'vespera2-test'
    h['BAYERPAT'] = 'GBRG'
    h['GAIN'] = 0
    h['PIXSZ'] = 2.9
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN-SIP', 'DEC--TAN-SIP']
    w.wcs.crpix = [30.5, 20.5]
    w.wcs.crval = [146.0, 55.4]
    w.wcs.cd = [[-0.000663, 0.0], [0.0, 0.000663]]
    from astropy.wcs import Sip
    a = np.zeros((3, 3)); a[2, 0] = 2e-6; a[1, 1] = -1e-6
    b = np.zeros((3, 3)); b[0, 2] = 1.5e-6
    w.sip = Sip(a, b, None, None, w.wcs.crpix)
    h.update(w.to_header(relax=True))
    fits.PrimaryHDU(data, h).writeto(path, overwrite=True)
    return w


def test_split_vespera(tmp_path):
    raw = str(tmp_path / 'v.fits')
    w_full = _vespera_frame(raw)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        out = osc.split_osc_fits(raw, str(tmp_path), pattern='auto')
    names = sorted(os.path.basename(p) for p in out)
    assert names == ['v_SP_TB.fits', 'v_SP_TG.fits', 'v_SP_TR.fits']
    g = [p for p in out if p.endswith('_TG.fits')][0]
    h = fits.getheader(g)
    d = fits.getdata(g)
    assert h['FILTER'] == 'TG' and h['OSCCHAN'] == 'G'
    assert h['EXPTIME'] == 10.0 and h['FOCALLEN'] == 250
    assert abs(h['XPIXSZ'] - 5.8) < 1e-9
    assert h['SATURATE'] == 4095
    assert 'BAYERPAT' not in h
    assert d.shape == (20, 30) and np.allclose(d, 200)
    assert np.allclose(fits.getdata([p for p in out if p.endswith('_TB.fits')][0]), 100)
    assert np.allclose(fits.getdata([p for p in out if p.endswith('_TR.fits')][0]), 300)
    # SIP rescaled, not dropped: same sky position for a superpixel and its full-resolution centre
    assert h['CTYPE1'].endswith('-SIP')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        w_half = WCS(h)
    xh, yh = np.array([1.0, 30.0, 1.0, 30.0]), np.array([1.0, 1.0, 20.0, 20.0])
    a = w_full.pixel_to_world_values(2 * xh - 0.5 - 1, 2 * yh - 0.5 - 1)
    b = w_half.pixel_to_world_values(xh - 1, yh - 1)
    assert np.allclose(a, b, atol=1e-9)


def test_pixsz_in_from_header():
    h = fits.Header()
    h['PIXSZ'] = 2.9
    assert instruments.from_header(h)['instrument']['pixel_um'] == 2.9


def test_computed_airmass():
    from python.time_series import computed_airmass
    from astropy.time import Time
    from astropy.coordinates import EarthLocation, SkyCoord, AltAz
    import astropy.units as u
    jd = 2461135.5                                   # 2026-04-05 00:00 UT
    lat, lon = 52.0, 5.0                             # generic site
    am = computed_airmass(145.9395, 55.9525, jd, fits.Header(), lat, lon)
    alt = SkyCoord(145.9395 * u.deg, 55.9525 * u.deg).transform_to(
        AltAz(obstime=Time(jd, format='jd'), location=EarthLocation(lon=lon * u.deg, lat=lat * u.deg))).alt.deg
    assert abs(am - 1 / np.sin(np.radians(alt))) < 0.01          # Hardie ~ sec z near the zenith
    assert np.isnan(computed_airmass(145.9, 55.9, jd, fits.Header(), 0.0, 0.0))     # unknown site
    h = fits.Header(); h['SITELAT'] = 52.0; h['SITELONG'] = 5.0
    assert abs(computed_airmass(145.9395, 55.9525, jd, h) - am) < 1e-6           # site from the header
