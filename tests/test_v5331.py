"""v5.33.1: SelectableLabel (a read-only tk.Entry) accepts padx/pady like a tk.Label - the FITS viewer
status bar passes padx=10 and failed with 'unknown option "-padx"' after the v5.29 clean-up."""
import pytest


def test_selectable_label_accepts_padding():
    tk = pytest.importorskip('tkinter')
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('no display')
    root.withdraw()
    try:
        from python.gui_utils import SelectableLabel
        w = SelectableLabel(root, text='status', bg='#e1e1e1', font=('Arial', 10), padx=10, pady=2)
        assert w.get() == 'status'
    finally:
        root.destroy()


def test_fits_viewer_opens(tmp_path):
    """The whole viewer is built on a small synthetic frame with a WCS (no GUI drive opened it since 5.29)."""
    tk = pytest.importorskip('tkinter')
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip('no display')
    root.withdraw()
    try:
        w = WCS(naxis=2)
        w.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        w.wcs.crval = [144.2, 44.07]
        w.wcs.crpix = [50, 50]
        w.wcs.cdelt = [-0.0005, 0.0005]
        rng = np.random.default_rng(1)
        p = tmp_path / 'synthetic_wcs.fits'
        fits.PrimaryHDU(rng.normal(1000, 10, (100, 100)).astype('float32'), header=w.to_header()).writeto(p)
        from python.fits_viewer import FITSViewer
        v = FITSViewer(tk.Toplevel(root), str(p), ref_catalog='AAVSO', default_zp=20.0, config={})
        assert v.status_bar.winfo_exists()
    finally:
        root.destroy()
