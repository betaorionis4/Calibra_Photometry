"""v5.34: saturation level of a run of frames found from the frames themselves.

Why: frames calibrated by the observatory software (e.g. MWT frames calibrated by MaxIm/ACP) saturate at
(ADC limit - bias - dark) / flat, which changes with the flat of the night: MWT 4x4 2026-11-27/28 at
33 000-37 000 ADU, other nights 64 000-75 000 ADU, with identical headers (GAIN, OFFSET, READOUTM). No
single value per instrument setup can describe that (Calibra_dev/verification/2026-12-23_linearity_MWT).

Method: a saturated star has a flat top. Per frame, every local maximum among the brightest pixels is
tested:
  * n99 = connected pixels >= 99 % of the maximum (above sky) - at least MIN_FLAT (5); a single hot pixel
    or a cosmic-ray hit fails;
  * n50 = connected pixels >= 50 % of the maximum (above sky) - at most N50_PER_N99 (8) x n99 and at least
    n99 + 3. For an unsaturated (Gaussian) profile the ratio of these areas is
    ln 2 / -ln 0.99 ~ 69, so a smooth peak (cluster core, galaxy, defocused star) fails; a sharp-edged
    defect (hot column) has no 50 % ring and fails too. Measured on the MWT TW Cep frames: 2-4;
  * the maximum must lie at least 5 x above the sky (median of the frame);
  * the maximum must not lie on the flank of a brighter star (highest pixel of its 50 % region).
The level of the run is the lowest flat-top maximum of all its frames. The comparison-star limit is
SAFETY (0.95) x that level: the saturation level of a calibrated frame changes over the field and between
filters with the flat (MWT 4x4 2026-11-27/28: 32 900-36 500 ADU).

It is used only when the instrument setup has no measured linearity limit (time_series.saturation_rule).
Tested on all 1476 local MWT frames and 677 ED102 frames (2026-12-23): every flat top found lies at a
saturation level (MWT 4x4 2026-11-27/28: 32 900-36 500 ADU; other nights 63 800-69 700; raw frames
65 535) - none on unsaturated stars, cluster cores or galaxies. See
Calibra_dev/verification/2026-12-23_linearity_MWT (plateau_detector_*.txt)."""
import numpy as np

MIN_FLAT = 5
N50_PER_N99 = 8.0
SAFETY = 0.95
N_TOP = 3000          # brightest pixels examined per frame
HALF = 15             # half size of the cut-out around a candidate (pixels)


def _region(cut, cy, cx, thr):
    """Number of pixels >= thr connected (8-neighbours) to (cy, cx) in the cut-out."""
    from scipy import ndimage
    lab, _ = ndimage.label(cut >= thr, structure=np.ones((3, 3), bool))
    k = lab[cy, cx]
    if not k:
        return 0, np.zeros(cut.shape, bool)
    return int((lab == k).sum()), lab == k


def frame_plateaus(data, max_found=20):
    """Flat-top (saturated) maxima of one frame: list of (level, x, y), lowest level first."""
    a = np.asarray(data, dtype=np.float64)
    if a.ndim != 2 or a.size < 100:
        return []
    sub = a[::7, ::7]
    sub = sub[np.isfinite(sub)]
    if sub.size == 0:
        return []
    sky = float(np.median(sub))
    flat = np.where(np.isfinite(a), a, -np.inf).ravel()
    k = min(N_TOP, flat.size)
    idx = np.argpartition(flat, -k)[-k:]
    idx = idx[np.argsort(flat[idx])[::-1]]
    ny, nx = a.shape
    done = np.zeros(a.shape, bool) if a.size <= 4e7 else None
    seen = []
    out = []
    for i in idx:
        v = flat[i]
        if not np.isfinite(v) or v - sky < 0.8 * v:          # at least 5 x the sky
            break
        y, x = divmod(int(i), nx)
        if done is not None and done[y, x]:
            continue
        if done is None and any(abs(x - sx) <= 3 and abs(y - sy) <= 3 for sx, sy in seen):
            continue
        y0, y1, x0, x1 = max(0, y - HALF), min(ny, y + HALF + 1), max(0, x - HALF), min(nx, x + HALF + 1)
        cut = a[y0:y1, x0:x1]
        n99, m99 = _region(cut, y - y0, x - x0, sky + 0.99 * (v - sky))
        n50, m50 = _region(cut, y - y0, x - x0, sky + 0.50 * (v - sky))
        if done is not None:
            done[y0:y1, x0:x1] |= m50                         # one test per star
        else:
            seen.append((x, y))
        if np.nanmax(cut[m50]) > v:                           # on the flank of a brighter star
            continue
        if n99 >= MIN_FLAT and n99 + 3 <= n50 <= N50_PER_N99 * n99:
            out.append((float(v), x, y))
            if len(out) >= max_found:
                break
    return sorted(out)


def run_level(levels):
    """Saturation level of a run: the lowest flat-top level found in its frames (flat list of floats).
    Returns (level, number of flat tops) or (None, 0)."""
    lv = sorted(float(v) for v in levels if v and np.isfinite(v))
    return (lv[0], len(lv)) if lv else (None, 0)


def auto_limit(flat_tops, rule_levels):
    """Comparison-star limit from the flat tops of a run: (limit, text) when SAFETY x the run level lies
    below the highest limit the frames used so far (rule_levels: limits of saturation_rule per frame),
    else (None, '')."""
    lev, n = run_level(flat_tops)
    if lev is None:
        return None, ''
    lim = SAFETY * lev
    used = [float(v) for v in rule_levels if v and np.isfinite(v)]
    if used and lim >= max(used):
        return None, ''
    return lim, (f"{lim:.0f} ADU = {SAFETY:g} x {lev:.0f} ADU, the lowest flat-topped (saturated) star peak in the "
                 f"frames of this run ({n} flat top(s); no measured linearity limit in the instrument setup, and "
                 f"the frames saturate below the setting)")
