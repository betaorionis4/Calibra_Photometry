"""Calibra program modules (photometry, calibration, catalogues, light curves,
period analysis, planner, NINA export, user folder). Start the program with
calibra.py in the folder above."""
from .version import __version__, VERSION_DATE  # noqa: F401

# v5.0.1: astropy's FITSFixedWarning only reports header keywords it repaired on
# reading a WCS (e.g. deprecated RADECSYS -> RADESYSa, MJD-OBS set from
# DATE-OBS); the WCS and the times are correct. Silenced once for the whole
# program instead of at each WCS() call (several places were not covered).
import warnings as _warnings
from astropy.wcs import FITSFixedWarning as _FITSFixedWarning
_warnings.simplefilter('ignore', _FITSFixedWarning)

# v5.6: astropy refuses time conversions (HJD, Alt/Az) when its Earth-rotation table (IERS-A)
# is more than 30 days old and no newer one can be downloaded (offline, IERS server down) -
# get_hjd then failed silently and JD was used as HJD. The extrapolated values are good to a
# few milliseconds, far below what HJD or the planner need, so stale tables are accepted.
try:
    from astropy.utils import iers as _iers
    _iers.conf.auto_max_age = None
except Exception:
    pass
